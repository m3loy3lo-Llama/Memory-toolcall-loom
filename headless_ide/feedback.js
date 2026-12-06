import { exec } from 'child_process';
import util from 'util';
import fs from 'fs/promises';
import fsSync from 'fs';
import path from 'path';
import { vfs, WORKSPACE_ROOT } from './vfs.js';

const execPromise = util.promisify(exec);

/**
 * Helper to attach code context window around a diagnostic line for self-correction
 */
async function attachDiagnosticContext(filePath, lineNum, windowSize = 3) {
  try {
    if (!fsSync.existsSync(filePath)) return null;
    const content = await fs.readFile(filePath, 'utf-8');
    const lines = content.split('\n');
    const center = Math.max(1, Math.min(lines.length, Number(lineNum) || 1));
    const start = Math.max(1, center - windowSize);
    const end = Math.min(lines.length, center + windowSize);
    const snippet = [];
    for (let i = start; i <= end; i++) {
      const marker = i === center ? '>> ' : '   ';
      snippet.push(`${marker}${i}: ${lines[i - 1]}`);
    }
    return {
      line: center,
      brokenLineText: lines[center - 1] || '',
      contextSnippet: snippet.join('\n')
    };
  } catch {
    return null;
  }
}

/**
 * Attempt deterministic minor syntax auto-fixes on a source file when requested
 */
async function attemptMinorSyntaxAutoFix(fullPath, ext, errors) {
  const appliedFixes = [];
  try {
    let content = await fs.readFile(fullPath, 'utf-8');
    const original = content;

    // 1. Strip UTF-8 BOM or stray zero-width characters that break compilers
    if (content.charCodeAt(0) === 0xFEFF || /[\u200B-\u200D\uFEFF]/.test(content)) {
      content = content.replace(/[\u200B-\u200D\uFEFF]/g, '');
      appliedFixes.push('Removed invisible zero-width / BOM characters');
    }

    // 2. JSON trailing commas
    if (ext === '.json') {
      const fixedJson = content.replace(/,\s*([}\]])/g, '$1');
      if (fixedJson !== content) {
        content = fixedJson;
        appliedFixes.push('Removed trailing comma(s) in JSON');
      }
    }

    // 3. Leftover git merge conflict markers
    if (/^(<{7}|={7}|>{7})/m.test(content)) {
      // Do not silently delete code, but flag clearly
    }

    // 4. Smart quote normalization in code lines where syntax failed
    if (errors.some(e => /Invalid or unexpected token|non-ASCII|stray/i.test(e.message))) {
      const normalizedQuotes = content
        .replace(/[\u201C\u201D]/g, '"')
        .replace(/[\u2018\u2019]/g, "'");
      if (normalizedQuotes !== content) {
        content = normalizedQuotes;
        appliedFixes.push('Normalized curly typographical quotes to ASCII quotes');
      }
    }

    if (content !== original) {
      await fs.writeFile(fullPath, content, 'utf-8');
    }
  } catch {
    // Non-fatal
  }
  return appliedFixes;
}

/**
 * Lint / Syntax Check for C/C++, JS, and JSON files with Self-Correction Context
 */
export async function lintFileOrProject(relPath = '.', options = {}) {
  const { autoFix = true } = options;
  const fullPath = vfs.resolvePath(relPath);
  if (!fsSync.existsSync(fullPath)) {
    throw new Error(`Path "${relPath}" not found.`);
  }

  const stat = fsSync.statSync(fullPath);
  let errors = [];
  let warnings = [];
  let autoFixesApplied = [];

  const runCheckPass = async () => {
    const passErrors = [];
    const passWarnings = [];

    if (stat.isFile()) {
      const ext = path.extname(relPath).toLowerCase();

      if (['.c', '.cpp', '.h', '.hpp'].includes(ext)) {
        const dir = path.dirname(fullPath);
        const incFlags = `-I"${dir}" -I"${path.join(dir, 'include')}" -I"${path.join(dir, '..', 'include')}"`;
        const cmd = `clang -fsyntax-only ${incFlags} "${fullPath}" 2>&1`;

        try {
          const { stdout, stderr } = await execPromise(cmd, { cwd: WORKSPACE_ROOT });
          const output = (stdout || stderr || '').trim();
          parseClangDiagnostics(output, passErrors, passWarnings);
        } catch (err) {
          const output = (err.stdout || err.stderr || err.message || '').trim();
          parseClangDiagnostics(output, passErrors, passWarnings);
        }
      } else if (['.js', '.mjs'].includes(ext)) {
        try {
          await execPromise(`node -c "${fullPath}"`);
        } catch (err) {
          const rawMsg = (err.stderr || err.message || '').trim();
          const lineMatch = rawMsg.match(/:(\d+)\b/);
          const lineNum = lineMatch ? Number(lineMatch[1]) : 1;
          passErrors.push({
            file: relPath,
            line: lineNum,
            severity: 'error',
            message: rawMsg
          });
        }
      } else if (ext === '.json') {
        try {
          const raw = await fs.readFile(fullPath, 'utf-8');
          JSON.parse(raw);
        } catch (err) {
          passErrors.push({
            file: relPath,
            line: 1,
            severity: 'error',
            message: `JSON Syntax Error: ${err.message}`
          });
        }
      }
    }
    return { passErrors, passWarnings };
  };

  let { passErrors, passWarnings } = await runCheckPass();

  // If errors found and autoFix is enabled, attempt deterministic minor syntax repairs and re-verify
  if (passErrors.length > 0 && autoFix && stat.isFile()) {
    const ext = path.extname(relPath).toLowerCase();
    autoFixesApplied = await attemptMinorSyntaxAutoFix(fullPath, ext, passErrors);
    if (autoFixesApplied.length > 0) {
      const recheck = await runCheckPass();
      passErrors = recheck.passErrors;
      passWarnings = recheck.passWarnings;
    }
  }

  errors = passErrors;
  warnings = passWarnings;

  // Enrich errors with surrounding source context for the Self-Correction Loop
  const selfCorrectionContext = [];
  if (errors.length > 0 && stat.isFile()) {
    for (const errItem of errors.slice(0, 5)) {
      const ctx = await attachDiagnosticContext(fullPath, errItem.line, 3);
      if (ctx) {
        errItem.contextSnippet = ctx.contextSnippet;
        errItem.brokenLineText = ctx.brokenLineText;
        selfCorrectionContext.push({
          file: relPath,
          line: ctx.line,
          error: errItem.message,
          brokenLine: ctx.brokenLineText,
          surroundingCode: ctx.contextSnippet,
          actionRequired: `Use replace_file_content or ide_apply_diff on "${relPath}" around line ${ctx.line} to fix the syntax error, then re-run ide_lint.`
        });
      }
    }
  }

  return {
    success: errors.length === 0,
    clean: errors.length === 0,
    target: relPath,
    errorCount: errors.length,
    warningCount: warnings.length,
    autoFixesApplied,
    errors,
    warnings,
    selfCorrectionRequired: errors.length > 0,
    selfCorrectionContext
  };
}

function parseClangDiagnostics(rawOutput, errors, warnings) {
  const lines = rawOutput.split('\n');
  const diagRegex = /^(.*?):(\d+):(\d+):\s+(error|warning|fatal error):\s+(.*)$/;

  for (const line of lines) {
    const match = line.match(diagRegex);
    if (match) {
      const item = {
        file: path.basename(match[1]),
        line: Number(match[2]),
        column: Number(match[3]),
        severity: match[4] === 'warning' ? 'warning' : 'error',
        message: match[5].trim()
      };
      if (item.severity === 'warning') {
        warnings.push(item);
      } else {
        errors.push(item);
      }
    }
  }
}

/**
 * Trigger Project Build (e.g., make, npm run build) with Self-Correction Diagnostics
 */
export async function buildProject(relDir = '.', command = 'make') {
  const fullDir = vfs.resolvePath(relDir);
  if (!fsSync.existsSync(fullDir)) {
    throw new Error(`Directory "${relDir}" not found.`);
  }

  const startTime = Date.now();
  console.log(`🔨 [Headless IDE] Executing build in "${relDir}": ${command}`);

  try {
    const { stdout, stderr } = await execPromise(command, {
      cwd: fullDir,
      timeout: 120000,
      maxBuffer: 1024 * 1024
    });

    const durationMs = Date.now() - startTime;
    return {
      success: true,
      directory: relDir,
      command,
      exitCode: 0,
      durationMs,
      stdout: (stdout || '').trim(),
      stderr: (stderr || '').trim(),
      selfCorrectionRequired: false,
      diagnostics: []
    };
  } catch (err) {
    const durationMs = Date.now() - startTime;
    const stdoutStr = (err.stdout || '').trim();
    const stderrStr = (err.stderr || err.message || '').trim();
    const combined = `${stdoutStr}\n${stderrStr}`;

    // Parse compiler/syntax errors from build output for self-correction
    const buildErrors = [];
    const buildWarnings = [];
    parseClangDiagnostics(combined, buildErrors, buildWarnings);

    // Also detect Node / JS syntax errors in build output
    const nodeErrMatch = combined.match(/([^\s:]+\.m?js):(\d+)/);
    if (buildErrors.length === 0 && nodeErrMatch) {
      buildErrors.push({
        file: nodeErrMatch[1],
        line: Number(nodeErrMatch[2]),
        severity: 'error',
        message: stderrStr.split('\n').slice(0, 6).join(' | ')
      });
    }

    const selfCorrectionContext = [];
    for (const bErr of buildErrors.slice(0, 5)) {
      const candidatePath = path.resolve(fullDir, bErr.file);
      const ctx = await attachDiagnosticContext(candidatePath, bErr.line, 3);
      selfCorrectionContext.push({
        file: bErr.file,
        line: bErr.line,
        error: bErr.message,
        surroundingCode: ctx ? ctx.contextSnippet : null,
        actionRequired: `Inspect and fix ${bErr.file} at line ${bErr.line}, then re-run ide_build.`
      });
    }

    return {
      success: false,
      directory: relDir,
      command,
      exitCode: err.code || 1,
      durationMs,
      stdout: stdoutStr,
      stderr: stderrStr,
      selfCorrectionRequired: true,
      diagnostics: buildErrors,
      selfCorrectionContext
    };
  }
}

/**
 * Trigger Project Test
 */
export async function testProject(relDir = '.', command = 'npm test') {
  const fullDir = vfs.resolvePath(relDir);
  if (!fsSync.existsSync(fullDir)) {
    throw new Error(`Directory "${relDir}" not found.`);
  }

  const startTime = Date.now();
  try {
    const { stdout, stderr } = await execPromise(command, {
      cwd: fullDir,
      timeout: 60000,
      maxBuffer: 512 * 1024
    });

    return {
      success: true,
      directory: relDir,
      command,
      durationMs: Date.now() - startTime,
      output: (stdout || stderr || '').trim()
    };
  } catch (err) {
    return {
      success: false,
      directory: relDir,
      command,
      exitCode: err.code || 1,
      durationMs: Date.now() - startTime,
      error: (err.stderr || err.stdout || err.message || '').trim()
    };
  }
}
