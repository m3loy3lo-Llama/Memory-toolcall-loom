import { spawn, exec } from 'child_process';
import fs from 'fs/promises';
import fsSync from 'fs';
import path from 'path';
import util from 'util';
import { fileURLToPath } from 'url';

const execPromise = util.promisify(exec);
const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

export class ModelManager {
  static getSearchDirectories(baseDir = __dirname) {
    const candidates = [
      baseDir,
      path.resolve(baseDir, '../Agent'),
      path.resolve(baseDir, '../../Agent'),
      path.resolve(baseDir, '..'),
      path.resolve(baseDir, '../..')
    ];
    if (process.env.AGENT_MODELS_DIR) {
      candidates.push(path.resolve(process.env.AGENT_MODELS_DIR));
    }
    if (process.env.MODELS_DIR) {
      candidates.push(path.resolve(process.env.MODELS_DIR));
    }

    const unique = [];
    const seen = new Set();
    for (const d of candidates) {
      try {
        if (fsSync.existsSync(d) && fsSync.statSync(d).isDirectory()) {
          const canon = path.resolve(d);
          if (!seen.has(canon)) {
            seen.add(canon);
            unique.push(canon);
          }
        }
      } catch { }
    }
    return unique;
  }

  static resolveModelPath(modelPathOrName, baseDir = __dirname) {
    if (!modelPathOrName) return null;
    const trimmed = String(modelPathOrName).trim();

    // 1. Check direct absolute or relative path
    if (fsSync.existsSync(trimmed)) {
      return path.resolve(trimmed);
    }
    const fromBase = path.resolve(baseDir, trimmed);
    if (fsSync.existsSync(fromBase)) {
      return fromBase;
    }

    // 2. Search all configured model directories
    const searchDirs = ModelManager.getSearchDirectories(baseDir);
    const queryLower = trimmed.toLowerCase();
    const queryWithExt = queryLower.endsWith('.gguf') ? queryLower : `${queryLower}.gguf`;

    for (const dir of searchDirs) {
      try {
        const files = fsSync.readdirSync(dir);
        // Exact filename match (case-insensitive)
        const exact = files.find(f => f.toLowerCase() === queryWithExt);
        if (exact) return path.resolve(dir, exact);

        // Substring / base name match
        const sub = files.find(f => f.toLowerCase().endsWith('.gguf') && !f.toLowerCase().startsWith('mmproj-') && f.toLowerCase().includes(queryLower));
        if (sub) return path.resolve(dir, sub);
      } catch { }
    }

    return null;
  }

  static findDefaultModel(dir) {
    if (process.env.MODEL_PATH && fsSync.existsSync(process.env.MODEL_PATH)) {
      return path.resolve(process.env.MODEL_PATH);
    }
    const searchDirs = ModelManager.getSearchDirectories(dir);
    for (const d of searchDirs) {
      try {
        const files = fsSync.readdirSync(d);
        const gguf = files.find(f => f.endsWith('.gguf') && !f.startsWith('mmproj-'));
        if (gguf) return path.resolve(d, gguf);
      } catch { }
    }
    return path.resolve(dir, 'model.gguf');
  }

  static findMatchingMmproj(modelPath, dir) {
    if (process.env.MMPROJ_PATH && fsSync.existsSync(process.env.MMPROJ_PATH)) {
      return path.resolve(process.env.MMPROJ_PATH);
    }
    if (!modelPath) return null;
    const modelDir = path.dirname(modelPath);
    const modelBase = path.basename(modelPath, '.gguf').toLowerCase();
    const dirsToCheck = ModelManager.getSearchDirectories(dir);
    if (!dirsToCheck.includes(modelDir) && fsSync.existsSync(modelDir)) {
      dirsToCheck.unshift(modelDir);
    }

    for (const d of dirsToCheck) {
      try {
        const files = fsSync.readdirSync(d);
        const mmprojs = files.filter(f => f.startsWith('mmproj-') && f.endsWith('.gguf'));

        for (const m of mmprojs) {
          const mmBase = m.replace(/^mmproj-/i, '').replace(/\.gguf$/i, '').toLowerCase();
          // Direct substring match
          if (modelBase.includes(mmBase) || mmBase.includes(modelBase)) {
            return path.resolve(d, m);
          }
          // Shared distinctive tokens (e.g. ['gemma', '4', '12b'])
          const modelTokens = modelBase.split(/[-_.]/).filter(t => t.length > 2);
          const mmTokens = mmBase.split(/[-_.]/).filter(t => t.length > 2);
          const shared = modelTokens.filter(t => mmTokens.includes(t));
          if (shared.length >= 2) {
            return path.resolve(d, m);
          }
        }
      } catch { }
    }
    return null;
  }

  constructor(options = {}) {
    this.modelPath = options.modelPath || process.env.MODEL_PATH || ModelManager.findDefaultModel(__dirname);
    this.mmprojPath = options.mmprojPath || process.env.MMPROJ_PATH || ModelManager.findMatchingMmproj(this.modelPath, __dirname);
    this.host = options.host || process.env.LLAMA_HOST || '127.0.0.1';
    this.port = options.port || Number(process.env.LLAMA_PORT) || 8080;
    // Context size: omit -c by default so llama-server dynamically fits to available memory and model metadata.
    // Only set if explicitly requested and > 0.
    this.ctxSize = (options.ctxSize && Number(options.ctxSize) > 0)
      ? Number(options.ctxSize)
      : (process.env.CTX_SIZE && Number(process.env.CTX_SIZE) > 0 ? Number(process.env.CTX_SIZE) : null);
    this.gpuLayers = options.gpuLayers !== undefined ? Number(options.gpuLayers) : (Number(process.env.GPU_LAYERS) || 99);

    this.process = null;
    this.isStarting = false;
    this.isReady = false;
    this.apiUrl = `http://${this.host}:${this.port}`;
    this.activeColdAdapter = null;
    this.coldReloadCount = 0;

    this._setupProcessHooks();
  }

  _setupProcessHooks() {
    const cleanup = async () => {
      console.log('\n🛑 Shutting down Model Manager...');
      await this.stop();
      process.exit(0);
    };
    process.once('SIGINT', cleanup);
    process.once('SIGTERM', cleanup);
  }

  async killPort(port) {
    try {
      const { stdout } = await execPromise(`lsof -t -i:${port}`);
      const pid = stdout.trim();
      if (pid) {
        console.log(`⚠️ Port ${port} is currently used by PID ${pid}. Terminating process...`);
        await execPromise(`kill -9 ${pid}`);
        await new Promise(r => setTimeout(r, 1200));
      }
    } catch {
      // Port already free
    }
  }

  async isHealthy() {
    try {
      const res = await fetch(`${this.apiUrl}/health`, { signal: AbortSignal.timeout(3000) });
      if (res.ok) {
        const body = await res.json().catch(() => ({}));
        return body.status === 'ok' || res.status === 200;
      }
      return false;
    } catch {
      return false;
    }
  }

  /**
   * List all discoverable .gguf models across local folder, parent, and adjacent Agent directories
   */
  async listAvailableModels() {
    const searchDirs = ModelManager.getSearchDirectories(__dirname);
    const results = [];
    const seen = new Set();

    for (const dir of searchDirs) {
      try {
        if (!fsSync.existsSync(dir)) continue;
        const entries = await fs.readdir(dir);
        const ggufs = entries.filter(f => f.toLowerCase().endsWith('.gguf') && !f.toLowerCase().startsWith('mmproj-'));
        const mmprojs = entries.filter(f => f.toLowerCase().endsWith('.gguf') && f.toLowerCase().startsWith('mmproj-'));

        for (const file of ggufs) {
          const fullPath = path.resolve(dir, file);
          if (seen.has(fullPath)) continue;
          seen.add(fullPath);

          const stat = await fs.stat(fullPath);
          const baseName = file.replace(/\.gguf$/i, '').toLowerCase();

          // Strict family matching for mmproj - never fall back to an arbitrary projector
          const matchingMmproj = mmprojs.find(m => {
            const mmBase = m.replace(/^mmproj-/i, '').replace(/\.gguf$/i, '').toLowerCase();
            if (baseName.includes(mmBase) || mmBase.includes(baseName)) return true;
            const modelTokens = baseName.split(/[-_.]/).filter(t => t.length > 2);
            const mmTokens = mmBase.split(/[-_.]/).filter(t => t.length > 2);
            const shared = modelTokens.filter(t => mmTokens.includes(t));
            return shared.length >= 2;
          }) || null;

          const isAgentFolder = path.basename(dir) === 'Agent';
          const locationTag = isAgentFolder ? 'Agent' : 'Local';
          const cleanName = file.replace(/\.gguf$/i, '');

          results.push({
            id: `${locationTag.toLowerCase()}:${file}`,
            name: file,
            displayName: `${cleanName} [${locationTag}]`,
            location: locationTag.toLowerCase(),
            path: fullPath,
            directory: dir,
            sizeBytes: stat.size,
            sizeFormatted: (stat.size / (1024 * 1024 * 1024)).toFixed(2) + ' GB',
            hasVision: !!matchingMmproj,
            mmprojPath: matchingMmproj ? path.resolve(dir, matchingMmproj) : null,
            isActive: this.modelPath === fullPath
          });
        }
      } catch (err) {
        console.warn(`⚠️ Error reading model directory ${dir}:`, err.message);
      }
    }
    return results;
  }

  /**
   * Hot-swap active foundation model dynamically at runtime
   */
  async switchModel({ modelPath, mmprojPath = null, ctxSize, gpuLayers } = {}) {
    if (!modelPath) {
      throw new Error('modelPath is required for hot-swapping.');
    }

    const resolvedPath = ModelManager.resolveModelPath(modelPath, __dirname);
    if (!resolvedPath || !fsSync.existsSync(resolvedPath)) {
      const available = (await this.listAvailableModels()).map(m => ` - ${m.name} (${m.path})`).join('\n');
      throw new Error(`Target model file not found for "${modelPath}". Discovered models:\n${available}`);
    }

    let resolvedMmproj = null;
    if (mmprojPath) {
      resolvedMmproj = path.isAbsolute(mmprojPath) ? mmprojPath : path.resolve(__dirname, mmprojPath);
      if (!fsSync.existsSync(resolvedMmproj)) {
        resolvedMmproj = null;
      }
    } else {
      resolvedMmproj = ModelManager.findMatchingMmproj(resolvedPath, __dirname);
    }

    console.log(`🔄 Hot-swapping model to: "${path.basename(resolvedPath)}" (Vision: ${resolvedMmproj ? path.basename(resolvedMmproj) : 'None - pure text'})`);

    // Gracefully stop active llama-server
    await this.stop();

    this.modelPath = resolvedPath;
    this.mmprojPath = resolvedMmproj;
    // Only pass ctxSize if explicitly positive; otherwise keep null for automatic dynamic sizing
    if (ctxSize !== undefined) {
      this.ctxSize = (ctxSize && Number(ctxSize) > 0) ? Number(ctxSize) : null;
    }
    if (gpuLayers !== undefined) {
      this.gpuLayers = Number(gpuLayers);
    }

    // Launch with new model configuration
    await this.start();

    return this.getStatus();
  }

  async start() {
    if (this.isReady && await this.isHealthy()) {
      console.log('✅ llama-server is already running and healthy.');
      return true;
    }

    if (this.isStarting) {
      console.log('⏳ llama-server is currently starting...');
      return false;
    }

    this.isStarting = true;
    this.isReady = false;

    // Check if another llama-server is already on the port and healthy
    if (await this.isHealthy()) {
      console.log('✅ Connected to existing healthy llama-server instance.');
      this.isReady = true;
      this.isStarting = false;
      return true;
    }

    // Free the port
    await this.killPort(this.port);

    if (!fsSync.existsSync(this.modelPath)) {
      this.isStarting = false;
      throw new Error(`Model file not found at: ${this.modelPath}`);
    }

    const args = [
      '-m', this.modelPath,
      '-np', '1',
      '--flash-attn', 'auto',
      '-ngl', String(this.gpuLayers),
      '--port', String(this.port),
      '--host', this.host
    ];

    // Only pass -c if explicitly requested and > 0.
    // By default, omitting -c lets llama-server automatically fit context size
    // to available unified device memory from GGUF metadata without crashing.
    if (this.ctxSize && Number(this.ctxSize) > 0) {
      args.push('-c', String(this.ctxSize));
    }

    const hasMmproj = Boolean(this.mmprojPath && fsSync.existsSync(this.mmprojPath));
    if (hasMmproj) {
      args.push('--mmproj', this.mmprojPath);
      console.log('📷 Multimodal projector enabled:', path.basename(this.mmprojPath));
    } else {
      console.log('📝 Pure text model mode (no multimodal projector attached)');
    }

    console.log(`🚀 Spawning llama-server: llama-server ${args.join(' ')}`);

    let mmprojError = false;
    let processExited = false;
    let exitCode = null;

    this.process = spawn('llama-server', args, {
      stdio: ['ignore', 'pipe', 'pipe'],
      detached: false
    });

    this.process.stdout.on('data', (d) => {
      const line = d.toString().trim();
      if (line && (line.includes('HTTP server listening') || line.includes('ready') || line.includes('error'))) {
        console.log(`[llama-server] ${line}`);
      }
    });

    this.process.stderr.on('data', (d) => {
      const line = d.toString().trim();
      if (line.includes('mismatch between text model') ||
        line.includes('hint: you may be using wrong mmproj') ||
        line.includes('mtmd_init_from_file') ||
        line.includes('failed to load clip model')) {
        mmprojError = true;
      }
      if (line && (line.includes('error') || line.includes('warning') || line.includes('CUDA') || line.includes('Metal'))) {
        console.warn(`[llama-server] ${line}`);
      }
    });

    this.process.on('exit', (code, sig) => {
      processExited = true;
      exitCode = code;
      console.log(`[llama-server] Exited with code ${code}, signal ${sig}`);
      this.isReady = false;
      this.isStarting = false;
    });

    // Poll health endpoint
    const MAX_WAIT_MS = 60000;
    const START_TIME = Date.now();
    console.log(`⏳ Waiting for model "${path.basename(this.modelPath)}" initialization in VRAM...`);

    while (Date.now() - START_TIME < MAX_WAIT_MS) {
      // Automatic Graceful Fallback: If mmproj fails to load or text model mismatch occurs,
      // seamlessly restart llama-server in pure text mode without --mmproj!
      if (hasMmproj && (mmprojError || (processExited && exitCode !== 0))) {
        console.warn(`\n⚠️ Incompatible or invalid mmproj detected for "${path.basename(this.modelPath)}".`);
        console.log('🔄 Gracefully falling back to loading pure text model (omitting --mmproj)...\n');
        this.mmprojPath = null;
        this.isStarting = false;
        await this.stop();
        return await this.start();
      }

      if (processExited && !hasMmproj) {
        this.isStarting = false;
        throw new Error(`llama-server process exited unexpectedly with code ${exitCode}`);
      }

      if (await this.isHealthy()) {
        console.log(`🎉 Model "${path.basename(this.modelPath)}" successfully loaded and ready for inference!`);
        this.isReady = true;
        this.isStarting = false;
        return true;
      }
      await new Promise(r => setTimeout(r, 1000));
    }

    this.isStarting = false;
    throw new Error('llama-server timed out during startup.');
  }

  async stop() {
    if (this.process && !this.process.killed) {
      this.process.kill('SIGTERM');
      await new Promise(r => setTimeout(r, 1000));
      if (!this.process.killed) {
        this.process.kill('SIGKILL');
      }
    }
    await this.killPort(this.port);
    this.isReady = false;
    this.isStarting = false;
  }

  /**
   * Reload model instance with a clean KV cache after Smart Compaction,
   * hydrating session state exclusively from the Cold LoRA Adapter embeddings.
   */
  async reloadWithColdAdapter(coldAdapter, options = {}) {
    this.coldReloadCount++;
    const exported = coldAdapter && typeof coldAdapter.exportColdSessionPayload === 'function'
      ? coldAdapter.exportColdSessionPayload()
      : {
        branchName: coldAdapter?.branchName || 'general_heuristics',
        dim: coldAdapter?.dim || 1280,
        rank: coldAdapter?.rank || 16,
        trainSteps: coldAdapter?.trainSteps || 0,
        heuristicsLearned: coldAdapter?.heuristicsLearned || [],
        coldEmbeddingsCount: coldAdapter?.coldEmbeddings?.length || 0,
        coldEmbeddings: coldAdapter?.coldEmbeddings || []
      };

    const wasRunning = Boolean(this.isReady || (this.process && !this.process.killed));
    let processRestarted = false;

    if (wasRunning || options.forceRestart) {
      console.log(`🔄 [ModelManager] Reloading model "${path.basename(this.modelPath)}" with fresh KV cache & Cold LoRA Adapter ("${exported.branchName}", ${exported.coldEmbeddingsCount} embeddings)...`);
      await this.stop();
      await this.start();
      processRestarted = true;
    } else {
      console.log(`🧊 [ModelManager] Bound Cold LoRA Adapter ("${exported.branchName}", ${exported.coldEmbeddingsCount} embeddings, ${exported.trainSteps} steps) for next model launch.`);
    }

    this.activeColdAdapter = {
      branchName: exported.branchName,
      dim: exported.dim,
      rank: exported.rank,
      trainSteps: exported.trainSteps,
      coldEmbeddingsCount: exported.coldEmbeddingsCount,
      heuristicsLearned: exported.heuristicsLearned,
      reloadedAt: new Date().toISOString(),
      reloadCount: this.coldReloadCount,
      processRestarted
    };

    return this.activeColdAdapter;
  }

  getStatus() {
    return {
      isReady: this.isReady,
      isStarting: this.isStarting,
      model: this.modelPath ? path.basename(this.modelPath) : 'Unknown',
      modelPath: this.modelPath,
      hasVision: Boolean(this.mmprojPath && fsSync.existsSync(this.mmprojPath)),
      port: this.port,
      apiUrl: this.apiUrl,
      ctxSize: this.ctxSize ? this.ctxSize : 'auto',
      gpuLayers: this.gpuLayers,
      coldAdapter: this.activeColdAdapter
    };
  }

  getModelStatus() {
    const status = this.getStatus();
    return {
      name: status.model,
      ...status
    };
  }
}

export const modelManager = new ModelManager();
