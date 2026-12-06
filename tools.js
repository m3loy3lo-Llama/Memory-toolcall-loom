import fs from 'fs/promises';
import fsSync from 'fs';
import path from 'path';
import { exec } from 'child_process';
import util from 'util';
import { fileURLToPath } from 'url';
import { IDE_TOOL_DEFINITIONS, IDE_TOOL_HANDLERS } from './headless_ide/toolsIntegration.js';

const execPromise = util.promisify(exec);
const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

// Workspace base directory (defaults to project root or WORKSPACE_DIR env var)
export const WORKSPACE_DIR = process.env.WORKSPACE_DIR
  ? path.resolve(process.env.WORKSPACE_DIR)
  : path.resolve(__dirname);

const IGNORED_NAMES = new Set([
  '.git', 'node_modules', '.DS_Store', '__pycache__', '.venv',
  '.idea', '.vscode', 'dist', 'build', 'cache'
]);

/**
 * Resolve a relative path against WORKSPACE_DIR and verify it stays inside or is accessible.
 */
export function resolveWorkspacePath(relPath = '.') {
  const normalized = path.normalize(relPath || '.');
  if (path.isAbsolute(normalized)) {
    return normalized;
  }
  const inWorkspace = path.resolve(WORKSPACE_DIR, normalized);
  if (fsSync.existsSync(inWorkspace)) {
    return inWorkspace;
  }
  const inCurrent = path.resolve(__dirname, normalized);
  if (fsSync.existsSync(inCurrent)) {
    return inCurrent;
  }
  return inWorkspace;
}

/**
 * Recursively list all files in the workspace, excluding ignored directories.
 * @returns {Promise<string[]>} Array of relative file paths.
 */
export async function listAllFiles() {
  const files = [];
  async function walk(dir) {
    const entries = await fs.readdir(dir, { withFileTypes: true });
    for (const entry of entries) {
      const fullPath = path.join(dir, entry.name);
      const relPath = path.relative(WORKSPACE_DIR, fullPath);
      
      if (entry.isDirectory()) {
        if (!IGNORED_NAMES.has(entry.name)) {
          await walk(fullPath);
        }
      } else {
        files.push(relPath);
      }
    }
  }
  
  await walk(WORKSPACE_DIR);
  return files;
}



/**
 * Format bytes to readable size string
 */
function formatSize(bytes) {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

/**
 * Helper to test if a file buffer appears to be binary
 */
function isBinaryBuffer(buffer) {
  const checkLen = Math.min(buffer.length, 1024);
  for (let i = 0; i < checkLen; i++) {
    if (buffer[i] === 0) return true;
  }
  return false;
}

// ---------------------------------------------------------------------------
// Tool Implementations
// ---------------------------------------------------------------------------

/**
 * 1b. tree_summary — Filtered, keyword-based directory navigation for rapid orientation
 */
export async function toolTreeSummary({
  path: relPath = '.',
  keyword = '',
  max_depth = 4,
  include_files = true
} = {}) {
  const targetDir = resolveWorkspacePath(relPath);
  const depthLimit = Math.max(1, Math.min(8, Number(max_depth) || 4));
  const kw = String(keyword || '').trim().toLowerCase();

  let matcher = null;
  if (kw) {
    try {
      matcher = new RegExp(kw, 'i');
    } catch {
      matcher = new RegExp(kw.replace(/[.*+?^${}()|[\]\\]/g, '\\$&'), 'i');
    }
  }

  let matchedFiles = 0;
  let matchedDirs = 0;
  let totalScanned = 0;
  const matches = [];

  async function buildFilteredNode(currentPath, relFromRoot, depth) {
    let stat;
    try {
      stat = await fs.lstat(currentPath);
    } catch {
      return null;
    }

    if (stat.isSymbolicLink()) return null;

    const name = path.basename(currentPath) || relPath;
    totalScanned++;

    if (!stat.isDirectory()) {
      if (!include_files) return null;

      const pathMatches = !matcher || matcher.test(name) || matcher.test(relFromRoot);
      let contentMatches = false;

      // If keyword didn't match filename, check first 4KB of small text files for keyword orientation
      if (!pathMatches && matcher && stat.size > 0 && stat.size <= 128 * 1024) {
        try {
          const buf = await fs.readFile(currentPath);
          if (!isBinaryBuffer(buf)) {
            const headText = buf.slice(0, 4096).toString('utf-8');
            if (matcher.test(headText)) {
              contentMatches = true;
            }
          }
        } catch {
          // Ignore unreadable
        }
      }

      if (!pathMatches && !contentMatches) return null;

      matchedFiles++;
      const entryInfo = {
        name,
        path: relFromRoot,
        type: 'file',
        size: formatSize(stat.size),
        matchType: pathMatches ? 'name' : 'content'
      };
      if (matches.length < 100) matches.push(entryInfo);
      return entryInfo;
    }

    const dirNameMatches = !matcher || matcher.test(name) || (relFromRoot && matcher.test(relFromRoot));

    if (depth >= depthLimit) {
      if (dirNameMatches) {
        matchedDirs++;
        return { name, path: relFromRoot || '.', type: 'directory', truncated: true, children: [] };
      }
      return null;
    }

    let dirents = [];
    try {
      dirents = await fs.readdir(currentPath, { withFileTypes: true });
    } catch {
      return null;
    }

    const children = [];
    for (const d of dirents) {
      if (IGNORED_NAMES.has(d.name) || d.name === 'github-release') continue;
      if (d.isSymbolicLink && d.isSymbolicLink()) continue;

      const childFull = path.join(currentPath, d.name);
      const childRel = relFromRoot ? `${relFromRoot}/${d.name}` : d.name;
      const childNode = await buildFilteredNode(childFull, childRel, depth + 1);
      if (childNode) {
        children.push(childNode);
      }
    }

    // Sort directories first, then alphabetically
    children.sort((a, b) => {
      if (a.type === 'directory' && b.type !== 'directory') return -1;
      if (a.type !== 'directory' && b.type === 'directory') return 1;
      return a.name.localeCompare(b.name);
    });

    if (children.length > 0 || dirNameMatches || depth === 0) {
      if (depth > 0) matchedDirs++;
      return {
        name,
        path: relFromRoot || '.',
        type: 'directory',
        children
      };
    }

    return null;
  }

  function renderTreeLines(node, prefix = '', isLast = true, isRoot = true) {
    if (!node) return [];
    const lines = [];
    if (isRoot) {
      lines.push(`📂 ${node.path === '.' ? path.basename(targetDir) || '.' : node.path}/`);
    } else {
      const connector = isLast ? '└── ' : '├── ';
      if (node.type === 'directory') {
        lines.push(`${prefix}${connector}📁 ${node.name}/${node.truncated ? ' …' : ''}`);
      } else {
        const tag = node.matchType === 'content' ? ' [keyword in content]' : '';
        lines.push(`${prefix}${connector}📄 ${node.name} (${node.size})${tag}`);
      }
    }

    if (node.children && node.children.length > 0) {
      const childPrefix = isRoot ? '' : prefix + (isLast ? '    ' : '│   ');
      const maxChildren = 60;
      const slice = node.children.slice(0, maxChildren);
      slice.forEach((child, idx) => {
        const lastChild = idx === slice.length - 1 && node.children.length <= maxChildren;
        lines.push(...renderTreeLines(child, childPrefix, lastChild, false));
      });
      if (node.children.length > maxChildren) {
        lines.push(`${childPrefix}└── ... (${node.children.length - maxChildren} more items)`);
      }
    }
    return lines;
  }

  try {
    const stats = await fs.stat(targetDir);
    if (!stats.isDirectory()) {
      return { error: `Path "${relPath}" is not a directory.` };
    }

    const rootRel = path.relative(WORKSPACE_DIR, targetDir) || '.';
    const treeNode = await buildFilteredNode(targetDir, rootRel === '.' ? '' : rootRel, 0);
    const treeLines = renderTreeLines(treeNode);

    return {
      success: true,
      root: rootRel,
      keyword: keyword || null,
      maxDepth: depthLimit,
      matchedDirs,
      matchedFiles,
      totalScanned,
      tree: treeLines.join('\n') || '(No matching entries found)',
      matches: matches.slice(0, 50)
    };
  } catch (err) {
    return { error: `Failed to generate tree_summary for "${relPath}": ${err.message}` };
  }
}
export async function toolListDir({ path: relPath = '.' } = {}) {
  const targetDir = resolveWorkspacePath(relPath);
  try {
    const stats = await fs.stat(targetDir);
    if (!stats.isDirectory()) {
      return { error: `Path "${relPath}" is a file, not a directory.` };
    }

    const dirents = await fs.readdir(targetDir, { withFileTypes: true });
    const items = [];

    for (const d of dirents) {
      if (IGNORED_NAMES.has(d.name)) continue;

      const itemPath = path.join(targetDir, d.name);
      try {
        const itemStat = await fs.stat(itemPath);
        items.push({
          name: d.name,
          isDir: d.isDirectory(),
          size: d.isDirectory() ? '-' : formatSize(itemStat.size),
          bytes: d.isDirectory() ? 0 : itemStat.size
        });
      } catch {
        // Skip unreadable files
      }
    }

    // Sort directories first, then alphabetically
    items.sort((a, b) => {
      if (a.isDir && !b.isDir) return -1;
      if (!a.isDir && b.isDir) return 1;
      return a.name.localeCompare(b.name);
    });

    const displayPath = path.relative(WORKSPACE_DIR, targetDir) || '.';
    const lines = items.slice(0, 80).map(item => 
      `${item.isDir ? '📁 [DIR]' : '📄 [FILE]'} ${item.name} (${item.size})`
    );

    if (items.length > 80) {
      lines.push(`... and ${items.length - 80} more items`);
    }

    return {
      success: true,
      directory: displayPath,
      totalCount: items.length,
      listing: lines.join('\n'),
      entries: items
    };
  } catch (err) {
    return { error: `Failed to list directory "${relPath}": ${err.message}` };
  }
}

/**
 * 2. view_file
 */
export async function toolViewFile({ path: relPath, start_line, end_line } = {}) {
  if (!relPath) return { error: 'Parameter "path" is required for view_file.' };

  const filePath = resolveWorkspacePath(relPath);
  try {
    const stats = await fs.stat(filePath);
    if (stats.isDirectory()) {
      return { error: `Path "${relPath}" is a directory. Use list_dir instead.` };
    }

    if (stats.size > 2 * 1024 * 1024) {
      return { error: `File "${relPath}" is too large (${formatSize(stats.size)}). Max supported is 2MB.` };
    }

    const buffer = await fs.readFile(filePath);
    if (isBinaryBuffer(buffer)) {
      return { error: `File "${relPath}" appears to be binary. Cannot view as text.` };
    }

    const content = buffer.toString('utf-8');
    const allLines = content.split('\n');
    const totalLines = allLines.length;

    let start = 1;
    let end = totalLines;

    if (start_line !== undefined && !isNaN(start_line)) {
      start = Math.max(1, Number(start_line));
    }
    if (end_line !== undefined && !isNaN(end_line)) {
      end = Math.min(totalLines, Number(end_line));
    }

    if (start > end) {
      return { error: `Invalid range: start_line (${start}) > end_line (${end}).` };
    }

    const MAX_VIEW_LINES = 250;
    let truncated = false;
    if (end - start + 1 > MAX_VIEW_LINES) {
      end = start + MAX_VIEW_LINES - 1;
      truncated = true;
    }

    const sliced = allLines.slice(start - 1, end);
    const numbered = sliced.map((line, idx) => `${start + idx}: ${line}`).join('\n');

    return {
      success: true,
      path: relPath,
      totalLines,
      shownRange: `${start}-${end}`,
      content: numbered,
      truncated
    };
  } catch (err) {
    return { error: `Failed to view file "${relPath}": ${err.message}` };
  }
}

/**
 * 3. grep_search
 */
export async function toolGrepSearch({ query, path: relPath = '.', is_regex = false, case_sensitive = false } = {}) {
  if (!query) return { error: 'Parameter "query" is required for grep_search.' };

  const startDir = resolveWorkspacePath(relPath);
  let matcher;
  try {
    const flags = case_sensitive ? 'g' : 'gi';
    matcher = is_regex ? new RegExp(query, flags) : new RegExp(query.replace(/[.*+?^${}()|[\]\\]/g, '\\$&'), flags);
  } catch (regErr) {
    return { error: `Invalid regex pattern: ${regErr.message}` };
  }

  const results = [];
  const MAX_RESULTS = 40;

  async function walk(currentDir, depth = 0) {
    if (depth > 6 || results.length >= MAX_RESULTS) return;

    let dirents;
    try {
      dirents = await fs.readdir(currentDir, { withFileTypes: true });
    } catch {
      return;
    }

    for (const d of dirents) {
      if (results.length >= MAX_RESULTS) break;
      if (IGNORED_NAMES.has(d.name)) continue;

      const fullPath = path.join(currentDir, d.name);
      if (d.isDirectory()) {
        await walk(fullPath, depth + 1);
      } else if (d.isFile()) {
        try {
          const stat = await fs.stat(fullPath);
          if (stat.size > 500 * 1024) continue; // Skip files > 500KB for grep speed

          const buf = await fs.readFile(fullPath);
          if (isBinaryBuffer(buf)) continue;

          const text = buf.toString('utf-8');
          const lines = text.split('\n');
          const relFilePath = path.relative(WORKSPACE_DIR, fullPath);

          for (let i = 0; i < lines.length; i++) {
            if (results.length >= MAX_RESULTS) break;
            const line = lines[i];
            matcher.lastIndex = 0;
            if (matcher.test(line)) {
              results.push({
                file: relFilePath,
                line: i + 1,
                content: line.trim()
              });
            }
          }
        } catch {
          // Skip unreadable files
        }
      }
    }
  }

  try {
    await walk(startDir, 0);
    const summary = results.map(r => `${r.file}:${r.line}: ${r.content}`).join('\n');
    return {
      success: true,
      query,
      matchCount: results.length,
      capped: results.length >= MAX_RESULTS,
      results: results.length > 0 ? summary : 'No matches found.'
    };
  } catch (err) {
    return { error: `Grep search failed: ${err.message}` };
  }
}

/**
 * Helper: compute line-level similarity between two strings (0..1)
 */
function computeLineSimilarity(a, b) {
  const s1 = a.trim();
  const s2 = b.trim();
  if (s1 === s2) return 1.0;
  if (!s1 || !s2) return 0.0;

  // Token overlap + character bigram Dice coefficient
  const getBigrams = (str) => {
    const bigrams = new Map();
    for (let i = 0; i < str.length - 1; i++) {
      const bg = str.slice(i, i + 2);
      bigrams.set(bg, (bigrams.get(bg) || 0) + 1);
    }
    return bigrams;
  };

  if (s1.length < 2 || s2.length < 2) return s1 === s2 ? 1.0 : 0.0;
  const bg1 = getBigrams(s1);
  const bg2 = getBigrams(s2);
  let intersection = 0;
  for (const [bg, count1] of bg1.entries()) {
    if (bg2.has(bg)) {
      intersection += Math.min(count1, bg2.get(bg));
    }
  }
  return (2.0 * intersection) / ((s1.length - 1) + (s2.length - 1));
}

/**
 * Helper: Re-indent replacement block to preserve the matched file block's base indentation
 */
function reindentReplacement(targetLines, replacementText, matchedFileLines) {
  const getIndent = (line) => {
    const m = line.match(/^([ \t]*)\S/);
    return m ? m[1] : null;
  };

  let targetBaseIndent = null;
  for (const l of targetLines) {
    const ind = getIndent(l);
    if (ind !== null && (targetBaseIndent === null || ind.length < targetBaseIndent.length)) {
      targetBaseIndent = ind;
    }
  }

  let fileBaseIndent = null;
  for (const l of matchedFileLines) {
    const ind = getIndent(l);
    if (ind !== null && (fileBaseIndent === null || ind.length < fileBaseIndent.length)) {
      fileBaseIndent = ind;
    }
  }

  if (targetBaseIndent === null || fileBaseIndent === null || targetBaseIndent === fileBaseIndent) {
    return replacementText;
  }

  const repLines = replacementText.replace(/\r\n/g, '\n').split('\n');
  return repLines.map(line => {
    if (!line.trim()) return line;
    if (line.startsWith(targetBaseIndent)) {
      return fileBaseIndent + line.slice(targetBaseIndent.length);
    }
    return fileBaseIndent + line.trimStart();
  }).join('\n');
}

/**
 * 4. replace_file_content (Context-Aware Search & Replace)
 * Implements a 4-stage progressive matching pipeline to eliminate brittle exact-string failures:
 *   Stage 1: Exact substring match (with CRLF/LF normalization and optional line-range scoping)
 *   Stage 2: Trailing-whitespace normalized line block match
 *   Stage 3: Indentation-agnostic & blank-line tolerant match with automatic re-indentation
 *   Stage 4: Fuzzy context-anchor sliding window match (high similarity threshold >= 0.85)
 */
export async function toolReplaceFileContent({
  path: relPath,
  target,
  replacement,
  start_line,
  end_line
} = {}) {
  if (!relPath || target === undefined || replacement === undefined) {
    return { error: 'Parameters "path", "target", and "replacement" are all required.' };
  }

  const filePath = resolveWorkspacePath(relPath);
  try {
    const rawContent = await fs.readFile(filePath, 'utf-8');
    const usesCRLF = rawContent.includes('\r\n');
    const content = rawContent.replace(/\r\n/g, '\n');
    const normTarget = String(target).replace(/\r\n/g, '\n');
    const normReplacement = String(replacement).replace(/\r\n/g, '\n');

    const fileLines = content.split('\n');
    const targetLines = normTarget.split('\n');

    // Determine search window in fileLines (0-indexed inclusive)
    const hasLineScope = (start_line !== undefined && !isNaN(start_line)) || (end_line !== undefined && !isNaN(end_line));
    const exactWinStart = (start_line !== undefined && !isNaN(start_line))
      ? Math.max(0, Number(start_line) - 1)
      : 0;
    const exactWinEnd = (end_line !== undefined && !isNaN(end_line))
      ? Math.min(fileLines.length - 1, Number(end_line) - 1)
      : fileLines.length - 1;
    const winStart = hasLineScope ? Math.max(0, exactWinStart - 3) : 0;
    const winEnd = hasLineScope ? Math.min(fileLines.length - 1, exactWinEnd + 3) : fileLines.length - 1;

    const saveUpdatedLines = async (matchStartIdx, matchEndIdx, repStr, strategy) => {
      const matchedSlice = fileLines.slice(matchStartIdx, matchEndIdx + 1);
      const adjustedRep = (strategy === 'indentation_aware' || strategy === 'fuzzy_context_anchor')
        ? reindentReplacement(targetLines, repStr, matchedSlice)
        : repStr;

      const updatedLines = [
        ...fileLines.slice(0, matchStartIdx),
        ...adjustedRep.split('\n'),
        ...fileLines.slice(matchEndIdx + 1)
      ];
      const finalOutput = usesCRLF ? updatedLines.join('\r\n') : updatedLines.join('\n');
      await fs.writeFile(filePath, finalOutput, 'utf-8');

      return {
        success: true,
        path: relPath,
        matchStrategy: strategy,
        matchedLineRange: `${matchStartIdx + 1}-${matchEndIdx + 1}`,
        message: `Successfully replaced content in ${relPath} (lines ${matchStartIdx + 1}-${matchEndIdx + 1}, strategy: ${strategy}).`
      };
    };

    // -------------------------------------------------------------------------
    // STAGE 1: Exact Match (within scoped range first, or whole file)
    // -------------------------------------------------------------------------
    if (hasLineScope) {
      for (const [sIdx, eIdx] of [[exactWinStart, exactWinEnd], [winStart, winEnd]]) {
        const scopedText = fileLines.slice(sIdx, eIdx + 1).join('\n');
        const scopedOccurrences = scopedText.split(normTarget).length - 1;
        if (scopedOccurrences === 1) {
          const updatedScoped = scopedText.replace(normTarget, normReplacement);
          const updatedLines = [
            ...fileLines.slice(0, sIdx),
            ...updatedScoped.split('\n'),
            ...fileLines.slice(eIdx + 1)
          ];
          const finalOutput = usesCRLF ? updatedLines.join('\r\n') : updatedLines.join('\n');
          await fs.writeFile(filePath, finalOutput, 'utf-8');
          return {
            success: true,
            path: relPath,
            matchStrategy: 'exact_scoped',
            matchedLineRange: `${sIdx + 1}-${eIdx + 1}`,
            message: `Successfully replaced content in ${relPath} within scoped lines.`
          };
        }
      }
    }

    const exactOccurrences = content.split(normTarget).length - 1;
    if (exactOccurrences === 1) {
      const beforeTarget = content.slice(0, content.indexOf(normTarget));
      const startLineNum = beforeTarget.split('\n').length;
      const endLineNum = startLineNum + targetLines.length - 1;
      const updated = content.replace(normTarget, normReplacement);
      const finalOutput = usesCRLF ? updated.replace(/\n/g, '\r\n') : updated;
      await fs.writeFile(filePath, finalOutput, 'utf-8');
      return {
        success: true,
        path: relPath,
        matchStrategy: 'exact',
        matchedLineRange: `${startLineNum}-${endLineNum}`,
        message: `Successfully replaced content in ${relPath} (lines ${startLineNum}-${endLineNum}, strategy: exact).`
      };
    }

    if (exactOccurrences > 1) {
      return {
        error: `Target string appears ${exactOccurrences} times in "${relPath}". Provide more surrounding context lines in "target" or specify "start_line" and "end_line" to disambiguate.`
      };
    }

    // -------------------------------------------------------------------------
    // STAGE 2: Trailing-Whitespace Normalized Match
    // -------------------------------------------------------------------------
    const rtrimTarget = targetLines.map(l => l.trimEnd());
    const stage2Matches = [];
    for (let i = winStart; i <= winEnd - targetLines.length + 1; i++) {
      let match = true;
      for (let j = 0; j < targetLines.length; j++) {
        if (fileLines[i + j].trimEnd() !== rtrimTarget[j]) {
          match = false;
          break;
        }
      }
      if (match) stage2Matches.push([i, i + targetLines.length - 1]);
    }

    if (stage2Matches.length === 1) {
      return await saveUpdatedLines(stage2Matches[0][0], stage2Matches[0][1], normReplacement, 'whitespace_normalized');
    }

    // -------------------------------------------------------------------------
    // STAGE 3: Indentation-Agnostic & Blank-Line Tolerant Match
    // -------------------------------------------------------------------------
    const nonEmptyTarget = targetLines.map(l => l.trim()).filter(Boolean);
    if (nonEmptyTarget.length > 0) {
      const stage3Matches = [];

      for (let i = winStart; i <= winEnd; i++) {
        if (fileLines[i].trim() !== nonEmptyTarget[0]) continue;

        let fileIdx = i;
        let targetIdx = 0;
        while (fileIdx <= winEnd && targetIdx < nonEmptyTarget.length) {
          const fTrim = fileLines[fileIdx].trim();
          if (!fTrim) {
            fileIdx++;
            continue;
          }
          if (fTrim === nonEmptyTarget[targetIdx]) {
            targetIdx++;
            if (targetIdx === nonEmptyTarget.length) break;
            fileIdx++;
          } else {
            break;
          }
        }

        if (targetIdx === nonEmptyTarget.length) {
          stage3Matches.push([i, fileIdx]);
        }
      }

      if (stage3Matches.length === 1) {
        return await saveUpdatedLines(stage3Matches[0][0], stage3Matches[0][1], normReplacement, 'indentation_aware');
      }
      if (stage3Matches.length > 1) {
        const lineNums = stage3Matches.map(m => `lines ${m[0] + 1}-${m[1] + 1}`).join(', ');
        return {
          error: `Indentation-aware match found ${stage3Matches.length} candidates in "${relPath}" (${lineNums}). Specify "start_line" and "end_line" or include more surrounding lines.`
        };
      }
    }

    // -------------------------------------------------------------------------
    // STAGE 4: Fuzzy Context-Anchor Sliding Window Match
    // -------------------------------------------------------------------------
    const tLen = targetLines.length;
    let bestScore = 0;
    let secondBestScore = 0;
    let bestWindow = null;

    if (tLen >= 1 && fileLines.length >= 1) {
      const windowLen = Math.min(tLen, winEnd - winStart + 1);
      for (let i = winStart; i <= winEnd - windowLen + 1; i++) {
        let sumSim = 0;
        let nonBlankCount = 0;
        for (let j = 0; j < windowLen; j++) {
          const tLine = targetLines[j];
          const fLine = fileLines[i + j];
          if (!tLine.trim() && !fLine.trim()) continue;
          nonBlankCount++;
          sumSim += computeLineSimilarity(tLine, fLine);
        }
        const avgSim = nonBlankCount > 0 ? sumSim / nonBlankCount : 0;

        // Require anchor similarity on first & last line when multi-line
        const firstAnchorSim = computeLineSimilarity(targetLines[0], fileLines[i]);
        const lastAnchorSim = computeLineSimilarity(targetLines[windowLen - 1], fileLines[i + windowLen - 1]);
        const anchorBonus = (firstAnchorSim >= 0.75 && lastAnchorSim >= 0.75) ? 0.03 : -0.15;
        const effectiveScore = avgSim + anchorBonus;

        if (effectiveScore > bestScore) {
          secondBestScore = bestScore;
          bestScore = effectiveScore;
          bestWindow = [i, i + windowLen - 1, avgSim];
        } else if (effectiveScore > secondBestScore) {
          secondBestScore = effectiveScore;
        }
      }
    }

    // Accept fuzzy context match only if high confidence (>= 0.85 raw similarity) and unambiguous
    if (bestWindow && bestWindow[2] >= 0.85 && (bestScore - secondBestScore >= 0.08)) {
      return await saveUpdatedLines(bestWindow[0], bestWindow[1], normReplacement, 'fuzzy_context_anchor');
    }

    // -------------------------------------------------------------------------
    // Helpful Diagnostic Snippet on Failure
    // -------------------------------------------------------------------------
    let closestHint = '';
    if (bestWindow && bestWindow[2] >= 0.35) {
      const hintStart = Math.max(0, bestWindow[0] - 2);
      const hintEnd = Math.min(fileLines.length - 1, bestWindow[1] + 2);
      const snippet = fileLines
        .slice(hintStart, hintEnd + 1)
        .map((l, idx) => `${hintStart + idx + 1}: ${l}`)
        .join('\n');
      closestHint = `\n\nClosest matching region in "${relPath}" (lines ${hintStart + 1}-${hintEnd + 1}, similarity ${(bestWindow[2] * 100).toFixed(0)}%):\n${snippet}`;
    }

    return {
      error: `Target block was not found in file "${relPath}" (tried exact, whitespace-normalized, indentation-aware, and fuzzy context-anchor matching).${closestHint}`
    };
  } catch (err) {
    return { error: `Failed to replace content in "${relPath}": ${err.message}` };
  }
}

/**
 * 5. write_file
 */
export async function toolWriteFile({ path: relPath, content, overwrite = false } = {}) {
  if (!relPath || content === undefined) {
    return { error: 'Parameters "path" and "content" are required.' };
  }

  const filePath = resolveWorkspacePath(relPath);
  try {
    const exists = fsSync.existsSync(filePath);
    if (exists && !overwrite) {
      return { error: `File "${relPath}" already exists. Set "overwrite": true if you explicitly wish to overwrite it.` };
    }

    await fs.mkdir(path.dirname(filePath), { recursive: true });
    await fs.writeFile(filePath, content, 'utf-8');

    return {
      success: true,
      path: relPath,
      bytesWritten: Buffer.byteLength(content, 'utf-8'),
      action: exists ? 'overwritten' : 'created'
    };
  } catch (err) {
    return { error: `Failed to write file "${relPath}": ${err.message}` };
  }
}

/**
 * 6. run_command
 */
export async function toolRunCommand({ command, timeout_ms = 15000 } = {}) {
  if (!command) return { error: 'Parameter "command" is required.' };

  try {
    const { stdout, stderr } = await execPromise(command, {
      cwd: WORKSPACE_DIR,
      timeout: Math.min(60000, Number(timeout_ms) || 15000),
      maxBuffer: 512 * 1024
    });

    return {
      success: true,
      command,
      stdout: (stdout || '').trim(),
      stderr: (stderr || '').trim()
    };
  } catch (err) {
    return {
      success: false,
      command,
      exitCode: err.code || 1,
      stdout: (err.stdout || '').trim(),
      stderr: (err.stderr || err.message || '').trim()
    };
  }
}

/**
 * Resolves the Python executable to run local diffusion.
 * Checks DIFFUSION_PYTHON_PATH env, local .venv, parent .venv, and fallback to python3.
 */
export function getDiffusionPythonPath() {
  if (process.env.DIFFUSION_PYTHON_PATH) {
    return process.env.DIFFUSION_PYTHON_PATH;
  }
  const localVenv = path.join(__dirname, '.venv', 'bin', 'python');
  if (fsSync.existsSync(localVenv)) {
    return localVenv;
  }
  const parentVenv = path.join(__dirname, '..', '.venv', 'bin', 'python');
  if (fsSync.existsSync(parentVenv)) {
    return parentVenv;
  }
  return 'python3';
}

/**
 * 7. generate_image
 */
export async function toolGenerateImage({ prompt, filename } = {}) {
  if (!prompt) return { error: 'Parameter "prompt" is required for generate_image.' };

  const PYTHON_PATH = getDiffusionPythonPath();
  const SCRIPT_PATH = path.join(__dirname, 'local_diffusion.py');
  const device = process.env.DIFFUSION_DEVICE || 'auto';

  const safeName = filename
    ? filename.replace(/[^a-zA-Z0-9_-]/g, '_')
    : `generated_${Date.now()}`;
  const finalFilename = safeName.endsWith('.png') ? safeName : `${safeName}.png`;

  const outputDir = path.join(__dirname, 'public', 'images');
  await fs.mkdir(outputDir, { recursive: true });
  const outputPath = path.join(outputDir, finalFilename);

  const command = `"${PYTHON_PATH}" "${SCRIPT_PATH}" --prompt "${prompt.replace(/"/g, '\\"')}" --output "${outputPath}" --device ${device}`;

  try {
    await execPromise(command, { timeout: 45000 });
    const relativeUrl = `/images/${finalFilename}`;

    return {
      success: true,
      prompt,
      image_url: relativeUrl,
      savedPath: outputPath,
      message: `Image successfully generated: ${relativeUrl}`
    };
  } catch (err) {
    return {
      error: `Failed to generate image: ${err.message || err.stderr || err.stdout}`
    };
  }
}

import { memoryManager } from './memoryManager.js';
import { compactionManager } from './distillationEngine.js';
import { runSubAgent } from './subAgent.js';

export async function toolRetrieveMemory(args = {}) {
  return memoryManager.retrieveMemory(args);
}

export async function toolCompactContext({ reason, milestone, decision_path, heuristics = [] } = {}) {
  const result = await compactionManager.compactContext({
    reason: reason || 'Task milestone reached',
    milestone: milestone || 'Context compaction requested',
    decisionPath: decision_path || '',
    heuristics: Array.isArray(heuristics) ? heuristics : (heuristics ? [heuristics] : []),
    memoryManager
  });
  return {
    success: true,
    message: `Context compacted, all hot/warm state cleared, and model reloaded with Cold LoRA Adapter embeddings for branch "${result.summary.branch}".`,
    compactionId: result.compactionId,
    clearedAllContext: result.clearedAllContext,
    modelReloaded: result.modelReloaded,
    coldEmbeddingsCount: result.distillation.coldEmbeddingsCount || 0,
    coldAdapterState: result.coldAdapterState,
    milestone: result.summary.milestone,
    heuristicsLearned: result.summary.heuristics,
    distillationSteps: result.distillation.steps,
    handoverBrief: result.handoverBrief,
    checkpoint: result.checkpoint
  };
}

export async function toolDelegateSubagent({ task, instructions = '', target_files = [], max_steps } = {}) {
  if (!task) return { error: 'Task description is required for delegating to sub-agent.' };
  return await runSubAgent({
    task,
    instructions,
    targetFiles: target_files,
    maxSteps: max_steps !== undefined && max_steps !== null ? Number(max_steps) : Infinity
  });
}

export async function toolSwitchMemoryBranch({ branch_name } = {}) {
  if (!branch_name) return { error: 'branch_name is required.' };
  return await compactionManager.switchBranch(branch_name);
}

// ---------------------------------------------------------------------------
// Tool Map and Definitions (Standard OpenAI Format)
// ---------------------------------------------------------------------------

export const TOOL_REGISTRY = {
  list_dir: toolListDir,
  tree_summary: toolTreeSummary,
  view_file: toolViewFile,
  grep_search: toolGrepSearch,
  replace_file_content: toolReplaceFileContent,
  write_file: toolWriteFile,
  run_command: toolRunCommand,
  generate_image: toolGenerateImage,
  retrieve_memory: toolRetrieveMemory,
  compact_context: toolCompactContext,
  delegate_subagent: toolDelegateSubagent,
  switch_memory_branch: toolSwitchMemoryBranch,
  ...IDE_TOOL_HANDLERS
};

export const TOOL_DEFINITIONS = [
  {
    type: 'function',
    function: {
      name: 'list_dir',
      description: 'List files and directories in a given workspace path.',
      parameters: {
        type: 'object',
        properties: {
          path: {
            type: 'string',
            description: 'Relative path to directory. Defaults to "." (root).'
          }
        }
      }
    }
  },
  {
    type: 'function',
    function: {
      name: 'tree_summary',
      description: 'Provide a filtered, keyword-based directory tree summary for rapid workspace orientation. Prunes non-matching branches when a keyword is supplied.',
      parameters: {
        type: 'object',
        properties: {
          path: {
            type: 'string',
            description: 'Relative root directory path. Defaults to ".".'
          },
          keyword: {
            type: 'string',
            description: 'Optional keyword or regex to filter file/directory names and file headers.'
          },
          max_depth: {
            type: 'integer',
            description: 'Maximum traversal depth (default 4).'
          },
          include_files: {
            type: 'boolean',
            description: 'Whether to include files in the tree output (default true).'
          }
        }
      }
    }
  },
  {
    type: 'function',
    function: {
      name: 'view_file',
      description: 'Read the contents of a text file with line numbers. Use start_line and end_line to inspect specific ranges.',
      parameters: {
        type: 'object',
        properties: {
          path: {
            type: 'string',
            description: 'Relative path to the file.'
          },
          start_line: {
            type: 'integer',
            description: 'Optional 1-based start line number.'
          },
          end_line: {
            type: 'integer',
            description: 'Optional 1-based end line number.'
          }
        },
        required: ['path']
      }
    }
  },
  {
    type: 'function',
    function: {
      name: 'grep_search',
      description: 'Search for text or regex pattern across workspace files. Returns line numbers and matching snippets.',
      parameters: {
        type: 'object',
        properties: {
          query: {
            type: 'string',
            description: 'The search string or regex pattern.'
          },
          path: {
            type: 'string',
            description: 'Optional directory path to restrict search within. Defaults to ".".'
          },
          is_regex: {
            type: 'boolean',
            description: 'Whether to interpret query as regular expression. Defaults to false.'
          }
        },
        required: ['query']
      }
    }
  },
  {
    type: 'function',
    function: {
      name: 'replace_file_content',
      description: 'Context-aware Search & Replace in a file. Automatically handles exact matching, trailing whitespace normalization, indentation-aware matching with auto-reindentation, and fuzzy context-anchor matching. Optionally scope to start_line/end_line.',
      parameters: {
        type: 'object',
        properties: {
          path: {
            type: 'string',
            description: 'Relative path to the file.'
          },
          target: {
            type: 'string',
            description: 'Target code/text block to search for and replace.'
          },
          replacement: {
            type: 'string',
            description: 'New replacement text to insert.'
          },
          start_line: {
            type: 'integer',
            description: 'Optional 1-based start line hint to scope the search window.'
          },
          end_line: {
            type: 'integer',
            description: 'Optional 1-based end line hint to scope the search window.'
          }
        },
        required: ['path', 'target', 'replacement']
      }
    }
  },
  {
    type: 'function',
    function: {
      name: 'write_file',
      description: 'Create a new file or overwrite an existing file with content in the workspace.',
      parameters: {
        type: 'object',
        properties: {
          path: {
            type: 'string',
            description: 'Relative path to the target file.'
          },
          content: {
            type: 'string',
            description: 'The full string content to write.'
          },
          overwrite: {
            type: 'boolean',
            description: 'Set to true to allow overwriting an existing file. Defaults to false.'
          }
        },
        required: ['path', 'content']
      }
    }
  },
  {
    type: 'function',
    function: {
      name: 'run_command',
      description: 'Execute a shell command inside the workspace directory.',
      parameters: {
        type: 'object',
        properties: {
          command: {
            type: 'string',
            description: 'The exact command line string to run.'
          }
        },
        required: ['command']
      }
    }
  },
  {
    type: 'function',
    function: {
      name: 'generate_image',
      description: 'Generate a visual image based on a prompt using the local SD-Turbo diffusion model on GPU.',
      parameters: {
        type: 'object',
        properties: {
          prompt: {
            type: 'string',
            description: 'Descriptive visual prompt for the image.'
          },
          filename: {
            type: 'string',
            description: 'Optional output filename without extension.'
          }
        },
        required: ['prompt']
      }
    }
  },
  {
    type: 'function',
    function: {
      name: 'retrieve_memory',
      description: 'Search and retrieve past tool observations, raw search outputs, and live file edit history with 1280-dim trainable latent embeddings.',
      parameters: {
        type: 'object',
        properties: {
          query: {
            type: 'string',
            description: 'Semantic search query to match against past observations or file edits.'
          },
          file: {
            type: 'string',
            description: 'Optional file path to retrieve all edits and observations related to that specific file.'
          },
          memory_id: {
            type: 'string',
            description: 'Optional exact memory ID for full raw output recall.'
          },
          branch: {
            type: 'string',
            description: 'Optional memory branch ("architect" or "subagent_scratchpad") to query.'
          }
        }
      }
    }
  },
  {
    type: 'function',
    function: {
      name: 'compact_context',
      description: 'Compact conversation and working memory when a milestone is reached or context grows. Summarizes architectural reasoning (the why, heuristics, and decision paths), distills learnings into cold LoRA weights, and prepares a handover briefing.',
      parameters: {
        type: 'object',
        properties: {
          reason: {
            type: 'string',
            description: 'Why compaction was triggered (e.g. "Completed refactoring milestone", "Context limit approaching").'
          },
          milestone: {
            type: 'string',
            description: 'Summary of the achieved outcome or current workspace state.'
          },
          decision_path: {
            type: 'string',
            description: 'The reasoning and heuristics that governed decisions made so far.'
          },
          heuristics: {
            type: 'array',
            items: { type: 'string' },
            description: 'Key engineering rules, learned workspace patterns, or invariant constraints to preserve.'
          }
        },
        required: ['milestone']
      }
    }
  },
  {
    type: 'function',
    function: {
      name: 'delegate_subagent',
      description: 'Delegate a concrete development or inspection sub-task to the Senior Developer sub-agent (hierarchical architecture). The sub-agent navigates data, executes atomic tools, and reports back.',
      parameters: {
        type: 'object',
        properties: {
          task: {
            type: 'string',
            description: 'Clear, specific task description for the sub-agent to execute.'
          },
          instructions: {
            type: 'string',
            description: 'Optional constraints or execution guidelines from the Lead Architect.'
          },
          target_files: {
            type: 'array',
            items: { type: 'string' },
            description: 'List of relevant files to inspect or modify.'
          },
          max_steps: {
            type: 'integer',
            description: 'Maximum tool steps for the sub-agent (default 8).'
          }
        },
        required: ['task']
      }
    }
  },
  {
    type: 'function',
    function: {
      name: 'switch_memory_branch',
      description: 'Switch or create a project/task contextual memory branch to isolate task-specific weights while retaining global engineering heuristics.',
      parameters: {
        type: 'object',
        properties: {
          branch_name: {
            type: 'string',
            description: 'Name of the contextual branch (e.g. "auth_system", "c_firmware", "ui_refactor").'
          }
        },
        required: ['branch_name']
      }
    }
  },
  ...IDE_TOOL_DEFINITIONS
];

/**
 * Execute a tool by name with arguments
 */
export async function executeTool(name, args = {}) {
  const fn = TOOL_REGISTRY[name];
  if (!fn) {
    return { error: `Tool "${name}" is not recognized. Available tools: ${Object.keys(TOOL_REGISTRY).join(', ')}` };
  }
  try {
    return await fn(args);
  } catch (err) {
    return { error: `Exception executing tool ${name}: ${err.message}` };
  }
}
