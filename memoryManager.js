/**
 * Working Memory & Embedding Manager for Local AI Agent
 * 
 * Bridges live tool interactions with:
 * 1. Persistent multi-turn working memory (Live File Mutations & Tool Observations)
 * 2. 1280-dim Trainable Latent Embeddings (aligned with webdistillation B3 pipeline & TinyMysticalModel LoRA)
 * 3. Trainable trajectory export for continual distillation
 * 4. Embedding cache and workspace warm loading
 */

import fs from 'fs/promises';
import fsSync from 'fs';
import path from 'path';
import { fileURLToPath } from 'url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

export const EMBEDDING_DIM = 1280; // Matches GPT-2 Large / B3EmbeddingExtractor / TinyMysticalModel

// Module-level cache for embeddings to ensure fast retrieval across repeated calls
const embeddingCache = new Map();

/**
 * Deterministic dense semantic embedding generator into 1280-dimensional space
 * Aligned with B3EmbeddingExtractor architecture
 */
export function generateEmbedding(text) {
  if (!text || typeof text !== 'string') {
    return new Float32Array(EMBEDDING_DIM);
  }

  // Fast cache lookup
  if (embeddingCache.has(text)) {
    return embeddingCache.get(text);
  }

  const embedding = new Float32Array(EMBEDDING_DIM);
  
  // Fast deterministic multi-pass hash rolling over words using xorshift32
  const words = text.toLowerCase().match(/\b\w+\b/g) || [text];
  
  for (let w = 0; w < words.length; w++) {
    const word = words[w];
    let wordHash = 2166136261;
    for (let i = 0; i < word.length; i++) {
      wordHash ^= word.charCodeAt(i);
      wordHash = Math.imul(wordHash, 16777619);
    }

    const posWeight = 1.0 / (1.0 + Math.log(w + 1));
    let state = (wordHash ^ 0x9e3779b9) | 0;
    if (state === 0) state = 0x12345678;

    for (let dim = 0; dim < EMBEDDING_DIM; dim++) {
      state ^= state << 13;
      state ^= state >>> 17;
      state ^= state << 5;
      const val = state / 2147483648.0; // Range [-1, 1)
      embedding[dim] += val * posWeight;
    }
  }

  // L2 Unit Normalization (so cosine similarity is dot product)
  let norm = 0;
  for (let i = 0; i < EMBEDDING_DIM; i++) {
    norm += embedding[i] * embedding[i];
  }
  norm = Math.sqrt(norm);
  if (norm > 0) {
    for (let i = 0; i < EMBEDDING_DIM; i++) {
      embedding[i] /= norm;
    }
  }

  // Cache normalized vector (limit cache size to 5,000 items)
  if (embeddingCache.size > 5000) {
    const firstKey = embeddingCache.keys().next().value;
    embeddingCache.delete(firstKey);
  }
  embeddingCache.set(text, embedding);

  return embedding;
}

/**
 * Compute cosine similarity between two 1280-dim vectors
 */
export function cosineSimilarity(vecA, vecB) {
  if (!vecA || !vecB || vecA.length !== vecB.length) return 0;
  let dot = 0;
  for (let i = 0; i < vecA.length; i++) {
    dot += vecA[i] * vecB[i];
  }
  return dot;
}

export class MemoryManager {
  constructor(options = {}) {
    this.storageDir = options.storageDir || path.resolve(__dirname, 'trajectories');
    this.observations = []; // Lead Architect high-level observations: { id, tool, query, summary, rawOutput, embedding, timestamp }
    this.mutations = [];    // Lead Architect high-level mutations: { id, file, tool, changeSummary, diff, embedding, timestamp }
    this.trajectories = []; // Trainable pairs: { input, target, metadata }
    this.history = [];      // Unified chronological stream of all high-level events
    this.turnIndex = 0;

    // Isolated Sub-Agent Scratchpad memory branch to prevent intermediate execution state from polluting Lead Architect memory
    this.scratchpad = {
      branch: 'subagent_scratchpad',
      observations: [],
      mutations: [],
      history: [],
      trajectories: []
    };
    this.activeMode = 'architect'; // 'architect' | 'subagent_scratchpad'

    // Hydrated Cold LoRA Adapter embeddings carried across sessions after full compaction reset
    this.coldAdapterEmbeddings = [];
    this.activeColdAdapterRef = null;
    this.activeColdBranch = null;

    // Universal model tracking: memory is shared across model swaps, with optional model-aware formatting
    this.activeModelProfile = {
      name: 'universal',
      family: 'universal',
      hasVision: false
    };
    this.maxInMemoryTrajectories = options.maxInMemoryTrajectories ?? 5000;
    this.totalTrainablePairsCount = 0;

    this._ensureStorage();
  }

  /**
   * Update active model metadata so memory remains universal across model switches
   * while enabling model-aware context budgeting.
   */
  setActiveModel(modelInfo = {}) {
    const name = modelInfo.model || modelInfo.name || 'universal';
    const lower = String(name).toLowerCase();
    let family = 'universal';
    if (lower.includes('gemma')) family = 'gemma';
    else if (lower.includes('ministral') || lower.includes('mistral')) family = 'mistral';
    else if (lower.includes('lfm')) family = 'lfm';
    else if (lower.includes('qwen')) family = 'qwen';
    else if (lower.includes('llama')) family = 'llama';

    this.activeModelProfile = {
      name,
      family,
      hasVision: Boolean(modelInfo.hasVision),
      ctxSize: modelInfo.ctxSize || 'auto'
    };
    return this.activeModelProfile;
  }

  async _ensureStorage() {
    try {
      if (!fsSync.existsSync(this.storageDir)) {
        await fs.mkdir(this.storageDir, { recursive: true });
      }
    } catch {
      // Non-fatal
    }
  }

  /**
   * Reset / clear working memory (e.g. on new session)
   */
  clear() {
    this.observations = [];
    this.mutations = [];
    this.trajectories = [];
    this.history = [];
    this.turnIndex = 0;
    this.clearScratchpad();
    embeddingCache.clear();
  }

  /**
   * Clear all hot/warm working memory and hydrate session state strictly from
   * the Cold LoRA Adapter embeddings.
   */
  resetAndHydrateFromColdAdapter(coldAdapter) {
    this.clear();
    if (coldAdapter) {
      this.activeColdAdapterRef = coldAdapter;
      this.activeColdBranch = coldAdapter.branchName || 'general_heuristics';
      this.coldAdapterEmbeddings = Array.isArray(coldAdapter.coldEmbeddings)
        ? [...coldAdapter.coldEmbeddings]
        : [];
    }
    return {
      clearedHotMemory: true,
      activeColdBranch: this.activeColdBranch,
      hydratedEmbeddingsCount: this.coldAdapterEmbeddings.length
    };
  }

  /**
   * Clear isolated Sub-Agent Scratchpad memory branch
   */
  clearScratchpad() {
    this.scratchpad = {
      branch: 'subagent_scratchpad',
      observations: [],
      mutations: [],
      history: [],
      trajectories: []
    };
  }

  /**
   * Record a tool execution directly into the isolated Sub-Agent Scratchpad branch
   */
  async recordSubAgentScratchpad(toolName, args, result) {
    return this.recordToolResult(toolName, args, result, { branch: 'subagent_scratchpad' });
  }

  /**
   * Distill completed Sub-Agent Scratchpad work into a single high-level entry for the Lead Architect,
   * promoting verified file mutations while keeping noisy intermediate steps isolated in subagent_scratchpad.
   */
  async distillScratchpadToArchitect({ task, summary, promoteMutations = true } = {}) {
    const scratchObsCount = this.scratchpad.observations.length;
    const scratchMutCount = this.scratchpad.mutations.length;

    // Promote final unique file mutations so the Lead Architect knows which files were modified
    const promotedFiles = [];
    if (promoteMutations && scratchMutCount > 0) {
      const seenFiles = new Set();
      for (const mut of this.scratchpad.mutations) {
        if (mut.file && !seenFiles.has(mut.file)) {
          seenFiles.add(mut.file);
          promotedFiles.push(mut.file);
          this.mutations.unshift({
            ...mut,
            promotedFrom: 'subagent_scratchpad'
          });
          if (this.mutations.length > 30) this.mutations.pop();
        }
      }
    }

    // Record a single concise high-level summary observation in the Lead Architect's memory
    const distilledSummary = `[Sub-Agent Distilled Outcome] Task: "${task}" (${scratchObsCount} scratchpad obs, ${scratchMutCount} edits in branch "subagent_scratchpad"). ${String(summary || '').slice(0, 300)}`;
    const archEntry = await this.recordToolResult(
      'delegate_subagent',
      { task, branch: 'subagent_scratchpad', filesModified: promotedFiles },
      { success: true, summary: distilledSummary },
      { branch: 'architect' }
    );

    return {
      distilledObservationId: archEntry.id,
      scratchpadObservationsIsolated: scratchObsCount,
      scratchpadMutationsCount: scratchMutCount,
      promotedFiles
    };
  }

  /**
   * Generates a Markdown summary of the isolated Sub-Agent Scratchpad for the sub-agent prompt
   */
  getScratchpadMarkdown() {
    if (this.scratchpad.mutations.length === 0 && this.scratchpad.observations.length === 0) {
      return '';
    }
    let md = `\n\n### 🧪 Sub-Agent Scratchpad Memory (\`subagent_scratchpad\` branch):\n`;
    if (this.scratchpad.mutations.length > 0) {
      md += `#### Scratchpad Edits:\n`;
      this.scratchpad.mutations.slice(0, 4).forEach(m => {
        md += `- \`${m.file}\` (${m.tool}): ${m.changeSummary}\n`;
      });
    }
    if (this.scratchpad.observations.length > 0) {
      md += `#### Scratchpad Observations:\n`;
      this.scratchpad.observations.slice(0, 5).forEach(o => {
        md += `- \`${o.tool}\`: ${o.summary}\n`;
      });
    }
    return md;
  }

  /**
   * Persist the consciousness profile to the persistent memory store.
   *
   * @param {Object} profile - The updated consciousness profile.
   * @returns {Promise<string>} - The unique ID of the saved profile.
   */
  async saveConsciousnessProfile(profile) {
    const timestamp = Date.now();
    const id = `profile_${timestamp}_${Math.random().toString(36).substr(2, 5)}`;

    const profileData = {
      id,
      timestamp,
      data: profile,
      embedding: Array.from(generateEmbedding(JSON.stringify(profile)))
    };

    const profilePath = path.join(__dirname, 'consciousness_profiles.json');

    try {
      let profiles = [];
      if (fsSync.existsSync(profilePath)) {
        const content = await fs.readFile(profilePath, 'utf8');
        profiles = JSON.parse(content);
      }

      profiles.push(profileData);
      await fs.writeFile(profilePath, JSON.stringify(profiles, null, 2));

      // Also record as a mutation in the architect memory
      await this.recordMutation(profilePath, 'saveConsciousnessProfile', 'Saved consciousness profile');

      return id;
    } catch (error) {
      console.error('Failed to save consciousness profile:', error);
      throw error;
    }
  }

  /**
   * Record a tool execution into working memory and generate trainable embedding.
   * Supports both signatures:
   * 1. recordToolResult(toolName, args, result, options)
   * 2. recordToolResult(tool, result, summary, options)
   */
  async recordToolResult(toolName, paramTwo = {}, paramThree = {}, options = {}) {
    const timestamp = Date.now();
    const isScratchpad = options?.branch
      ? options.branch === 'subagent_scratchpad'
      : this.activeMode === 'subagent_scratchpad';
    const idPrefix = isScratchpad ? 'scratch' : 'mem';
    const id = `${idPrefix}_${timestamp}_${Math.random().toString(36).substr(2, 5)}`;

    // Target store: either isolated Sub-Agent Scratchpad or Lead Architect high-level memory
    const targetMutations = isScratchpad ? this.scratchpad.mutations : this.mutations;
    const targetObservations = isScratchpad ? this.scratchpad.observations : this.observations;
    const targetHistory = isScratchpad ? this.scratchpad.history : this.history;

    // Normalize parameters depending on caller signature
    let args = {};
    let result = {};
    let summaryOverride = null;

    if (typeof paramThree === 'string') {
      // Signature 2: recordToolResult(tool, result, summary)
      result = paramTwo || {};
      summaryOverride = paramThree;
    } else {
      // Signature 1: recordToolResult(toolName, args, result)
      args = paramTwo || {};
      result = paramThree || {};
    }

    // 1. Detect if this is a LIVE FILE MUTATION tool
    const mutationTools = new Set(['replace_file_content', 'write_file', 'ide_apply_diff', 'ide_replace_all']);
    
    if (mutationTools.has(toolName) && result && (result.success || !result.error)) {
      const targetFile = args.path || result.path || 'unknown_file';
      let summary = summaryOverride;
      let diff = '';

      if (!summary) {
        if (toolName === 'ide_apply_diff') {
          summary = `Applied unified diff hunks to "${targetFile}". Live file updated.`;
          diff = typeof args.diff === 'string' ? args.diff.slice(0, 1000) : '';
        } else if (toolName === 'ide_replace_all') {
          summary = `Replaced regex "${args.regex}" with "${args.replacement}" in "${targetFile}" (${result.matchCount || 0} occurrences).`;
          diff = result.diff || '';
        } else if (toolName === 'replace_file_content') {
          summary = `Replaced target block in "${targetFile}" (${result.matchStrategy || 'exact'}). Live file updated.`;
          diff = `Target: ${String(args.target).slice(0, 200)}\nReplacement: ${String(args.replacement).slice(0, 200)}`;
        } else if (toolName === 'write_file') {
          summary = `Wrote content to "${targetFile}" (overwrite: ${!!args.overwrite}).`;
        }
      }

      const embeddingText = `Mutation ${toolName} ${targetFile} ${summary} ${diff.slice(0, 300)}`;
      const embedding = generateEmbedding(embeddingText);

      const mutationEntry = {
        id,
        branch: isScratchpad ? 'subagent_scratchpad' : 'architect',
        model: this.activeModelProfile?.name || 'universal',
        file: targetFile,
        tool: toolName,
        changeSummary: summary,
        diff: diff,
        rawResult: result,
        embedding,
        timestamp
      };

      targetMutations.unshift(mutationEntry);
      targetHistory.unshift(mutationEntry);
      if (targetMutations.length > 30) targetMutations.pop();
      if (targetHistory.length > 60) targetHistory.pop();

      // Record trainable training pair (autoencoder/LoRA target)
      await this._saveTrainablePair(embedding, embeddingText, {
        type: 'mutation',
        branch: isScratchpad ? 'subagent_scratchpad' : 'architect',
        file: targetFile,
        tool: toolName
      });
      return mutationEntry;
    }

    // 2. Otherwise, treat as an OBSERVATION tool
    let observationSummary = summaryOverride;
    const rawString = typeof result === 'object' ? JSON.stringify(result) : String(result);

    if (!observationSummary) {
      if (toolName === 'grep_search') {
        const matchCount = result.matchCount !== undefined ? result.matchCount : (result.results ? result.results.split('\n').length : 0);
        observationSummary = `grep for "${args.query}" returned ${matchCount} match(es). Top snippet: ${String(result.results || '').slice(0, 250)}`;
      } else if (toolName === 'tree_summary') {
        observationSummary = `Tree summary for "${args.path || '.'}" (keyword: "${args.keyword || 'none'}"): ${result.matchedFiles || 0} files, ${result.matchedDirs || 0} dirs matched.`;
      } else if (toolName === 'ide_find_references') {
        observationSummary = `Found ${result.referenceCount || 0} references to symbol "${args.symbol_name}" in ${result.fileCount || 0} files.`;
      } else if (toolName === 'ide_get_symbols') {
        observationSummary = `Parsed ${result.symbolCount || result.totalSymbols || 0} symbols in "${args.path}".`;
      } else if (toolName === 'ide_lint') {
        observationSummary = `Lint diagnostics for "${args.path}": ${result.clean ? 'Clean (0 errors)' : `${result.errorCount} issue(s) detected`}.`;
      } else if (toolName === 'ide_build') {
        observationSummary = `Build execution in "${args.directory}": ${result.success ? 'Success' : 'Failed'}.`;
      } else if (toolName === 'view_file') {
        observationSummary = `Viewed "${args.path}" (lines ${args.start_line || 1}-${args.end_line || 'all'}). Length: ${String(result.content || '').length} chars.`;
      } else if (toolName === 'list_dir') {
        observationSummary = `Listed "${args.path}": ${result.entries ? result.entries.length : 0} items found.`;
      } else {
        observationSummary = `Executed ${toolName} with arguments: ${JSON.stringify(args).slice(0, 150)}. Outcome: ${result.error ? result.error : 'Success'}.`;
      }
    }

    const embeddingText = `Observation ${toolName} ${JSON.stringify(args).slice(0, 150)} ${observationSummary}`;
    const embedding = generateEmbedding(embeddingText);

    const observationEntry = {
      id,
      branch: isScratchpad ? 'subagent_scratchpad' : 'architect',
      model: this.activeModelProfile?.name || 'universal',
      tool: toolName,
      query: args,
      summary: observationSummary,
      rawOutput: rawString.length > 5000 ? rawString.slice(0, 5000) + '... [truncated]' : rawString,
      embedding,
      timestamp
    };

    targetObservations.unshift(observationEntry);
    targetHistory.unshift(observationEntry);
    if (targetObservations.length > 40) targetObservations.pop();
    if (targetHistory.length > 60) targetHistory.pop();

    await this._saveTrainablePair(embedding, embeddingText, {
      type: 'observation',
      branch: isScratchpad ? 'subagent_scratchpad' : 'architect',
      tool: toolName
    });
    return observationEntry;
  }

  /**
   * Explicit mutation recording convenience method
   */
  async recordMutation(file, tool, changeSummary, diff = '') {
    const timestamp = Date.now();
    const id = `mem_${timestamp}_${Math.random().toString(36).substr(2, 5)}`;
    const embeddingText = `Mutation ${tool} ${file} ${changeSummary} ${String(diff).slice(0, 300)}`;
    const embedding = generateEmbedding(embeddingText);

    const mutationEntry = {
      id,
      model: this.activeModelProfile?.name || 'universal',
      file,
      tool,
      changeSummary,
      diff,
      embedding,
      timestamp
    };

    this.mutations.unshift(mutationEntry);
    this.history.unshift(mutationEntry);
    if (this.mutations.length > 30) this.mutations.pop();
    if (this.history.length > 60) this.history.pop();

    await this._saveTrainablePair(embedding, embeddingText, { type: 'mutation', file, tool });
    return mutationEntry;
  }

  /**
   * Save trainable embedding pair to disk using O(1) append-only JSONL
   * so unlimited embeddings can be accumulated without rewriting the whole cache.
   */
  async _saveTrainablePair(embeddingArray, sourceText, metadata = {}) {
    try {
      const vec = embeddingArray instanceof Float32Array ? embeddingArray : new Float32Array(embeddingArray);
      const pair = {
        input: vec,
        target: vec, // Autoencoder/LoRA reconstruction target
        sentence: sourceText.slice(0, 300),
        metadata: {
          ...metadata,
          model: this.activeModelProfile?.name || 'universal'
        },
        timestamp: new Date().toISOString()
      };

      this.trajectories.push(pair);
      this.totalTrainablePairsCount++;
      if (Number.isFinite(this.maxInMemoryTrajectories) && this.trajectories.length > this.maxInMemoryTrajectories) {
        this.trajectories.shift();
      }

      const jsonlPath = path.join(this.storageDir, 'training_cache.jsonl');
      const line = JSON.stringify({
        sentence: pair.sentence,
        metadata: pair.metadata,
        timestamp: pair.timestamp,
        embedding_b64: Buffer.from(vec.buffer, vec.byteOffset, vec.byteLength).toString('base64')
      }) + '\n';

      await fs.appendFile(jsonlPath, line, 'utf-8');
    } catch {
      // Non-fatal
    }
  }

  /**
   * Warm load embedding cache from workspace files
   */
  async warmLoad(workspaceFiles, baseDir = process.cwd()) {
    console.log(`🧠 Warming memory cache with ${workspaceFiles.length} files...`);
    let loaded = 0;
    for (const file of workspaceFiles) {
      try {
        const fullPath = path.isAbsolute(file) ? file : path.resolve(baseDir, file);
        const stat = await fs.stat(fullPath);
        if (stat.size > 200 * 1024) continue; // Skip large files for fast warmup

        const content = await fs.readFile(fullPath, 'utf8');
        const summary = `File content for ${file}: ${content.substring(0, 400)}`;
        generateEmbedding(summary);
        loaded++;
      } catch {
        // Skip unreadable files
      }
    }
    console.log(`✅ Memory cache warmed with ${loaded} files.`);
  }

  /**
   * Semantic retrieval of memory items using cosine similarity of 1280-dim vectors
   * Supports optional branch="subagent_scratchpad" to inspect isolated sub-agent state.
   */
  retrieveMemory({ query, file, memory_id, branch, maxResults = 3 } = {}) {
    const useScratchpad = branch === 'subagent_scratchpad';
    const obsPool = useScratchpad ? this.scratchpad.observations : this.observations;
    const mutPool = useScratchpad ? this.scratchpad.mutations : this.mutations;

    // 1. Direct ID lookup (checks both architect and scratchpad pools)
    if (memory_id) {
      const foundObs = this.observations.find(o => o.id === memory_id) ||
                       this.scratchpad.observations.find(o => o.id === memory_id);
      if (foundObs) {
        return {
          match: foundObs,
          type: 'observation',
          branch: foundObs.branch || 'architect',
          trainable_embedding: foundObs.embedding
        };
      }
      const foundMut = this.mutations.find(m => m.id === memory_id) ||
                       this.scratchpad.mutations.find(m => m.id === memory_id);
      if (foundMut) {
        return {
          match: foundMut,
          type: 'mutation',
          branch: foundMut.branch || 'architect',
          trainable_embedding: foundMut.embedding
        };
      }
      return { error: `Memory with ID "${memory_id}" not found.` };
    }

    // 2. Direct File lookup
    if (file) {
      const relatedMutations = mutPool.filter(m => m.file && m.file.includes(file));
      const relatedObs = obsPool.filter(o => {
        const str = JSON.stringify(o.query) + ' ' + o.summary;
        return str.includes(file);
      });

      return {
        file,
        branch: useScratchpad ? 'subagent_scratchpad' : 'architect',
        mutations: relatedMutations.slice(0, maxResults),
        observations: relatedObs.slice(0, maxResults)
      };
    }

    // 3. Vector Similarity Search (includes Cold LoRA Adapter embeddings!)
    if (!query) {
      return {
        branch: useScratchpad ? 'subagent_scratchpad' : (this.activeColdBranch || 'architect'),
        recentMutations: mutPool.slice(0, 3),
        recentObservations: obsPool.slice(0, 3),
        coldAdapterEmbeddings: this.coldAdapterEmbeddings.slice(0, 5),
        scratchpadStats: {
          observations: this.scratchpad.observations.length,
          mutations: this.scratchpad.mutations.length
        }
      };
    }

    const rawQueryVec = generateEmbedding(query);
    const adaptedQueryVec = (this.activeColdAdapterRef && typeof this.activeColdAdapterRef.adapt === 'function')
      ? this.activeColdAdapterRef.adapt(rawQueryVec)
      : rawQueryVec;

    const scoredObs = obsPool.map(obs => ({
      item: obs,
      type: 'observation',
      score: cosineSimilarity(rawQueryVec, obs.embedding)
    }));

    const scoredMut = mutPool.map(mut => ({
      item: mut,
      type: 'mutation',
      score: cosineSimilarity(rawQueryVec, mut.embedding)
    }));

    const scoredCold = useScratchpad ? [] : this.coldAdapterEmbeddings.map(ce => ({
      item: {
        id: ce.id,
        branch: this.activeColdBranch || 'cold_lora',
        tool: ce.metadata?.type || 'cold_lora_adapter',
        summary: ce.sentence,
        rawOutput: ce.sentence,
        embedding: ce.adaptedEmbedding
      },
      type: 'cold_lora_embedding',
      score: cosineSimilarity(adaptedQueryVec, ce.adaptedEmbedding)
    }));

    const allScored = [...scoredMut, ...scoredObs, ...scoredCold]
      .sort((a, b) => b.score - a.score)
      .slice(0, maxResults);

    return {
      query,
      branch: useScratchpad ? 'subagent_scratchpad' : (this.activeColdBranch || 'architect'),
      results: allScored.map(res => ({
        id: res.item.id,
        branch: res.item.branch || (useScratchpad ? 'subagent_scratchpad' : 'architect'),
        type: res.type,
        tool: res.item.tool,
        summary: res.item.changeSummary || res.item.summary,
        score: Number(res.score.toFixed(4)),
        contentSnippet: res.item.diff || res.item.rawOutput?.slice(0, 400),
        trainable_embedding_dim: res.item.embedding?.length || EMBEDDING_DIM
      }))
    };
  }

  /**
   * Generates a concise Markdown journal for injection into the system prompt.
   * After Smart Compaction clears hot memory, injects strictly the Cold LoRA Adapter embeddings!
   * Adapts verbosity cleanly for any model family (universal by default).
   */
  getJournalMarkdown(options = {}) {
    const isCompactModel = options.compact || this.activeModelProfile?.family === 'mistral' || this.activeModelProfile?.family === 'lfm';
    const maxCold = options.maxColdEmbeddings ?? (isCompactModel ? 4 : 6);
    const maxMut = options.maxMutations ?? (isCompactModel ? 3 : 4);
    const maxObs = options.maxObservations ?? (isCompactModel ? 4 : 5);

    if (this.mutations.length === 0 && this.observations.length === 0) {
      if (this.coldAdapterEmbeddings.length > 0) {
        let coldMd = `\n\n### ❄️ Hydrated Cold LoRA Adapter Embeddings (Branch: \`${this.activeColdBranch || 'general_heuristics'}\`, ${this.coldAdapterEmbeddings.length} latent vectors):\n`;
        this.coldAdapterEmbeddings.slice(0, maxCold).forEach(ce => {
          coldMd += `- **[COLD-LORA-1280D]** \`${ce.id}\`: ${ce.sentence}\n`;
        });
        coldMd += `*(Hot context was cleared and model reloaded. Use retrieve_memory(query) to project queries through the Cold LoRA Adapter embeddings.)*\n`;
        return coldMd;
      }
      return '';
    }

    let md = `\n\n### 🧠 Active Working Memory & Project State (Persistent Across Turns):\n`;

    if (this.mutations.length > 0) {
      md += `#### 📝 Live File Mutations (You previously modified these files):\n`;
      this.mutations.slice(0, maxMut).forEach(m => {
        md += `- **[MODIFIED]** \`${m.file}\` via \`${m.tool}\`: ${m.changeSummary}\n`;
      });
    }

    if (this.observations.length > 0) {
      md += `#### 🔍 Key Tool Findings:\n`;
      this.observations.slice(0, maxObs).forEach(o => {
        md += `- **[SEEN]** \`${o.tool}\`: ${o.summary}\n`;
      });
    }

    md += `*(Tip: Use retrieve_memory(query) if you need the full raw output or trainable latent embeddings from previous steps)*\n`;
    return md;
  }

  /**
   * Alias for getJournalMarkdown for backward compatibility
   */
  getMemorySummary() {
    return this.getJournalMarkdown();
  }
}

export const memoryManager = new MemoryManager();
