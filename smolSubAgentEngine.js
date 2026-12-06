import fsSync from 'fs';
import path from 'path';
import { fileURLToPath } from 'url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

let transformersModule = null;

export class SmolSubAgentEngine {
  constructor(options = {}) {
    this.modelPath = options.modelPath || SmolSubAgentEngine.findModelPath(__dirname);
    this.generator = null;
    this.isInitializing = false;
    this.initPromise = null;
    this.warmLoadedAt = null;
    this.executionCount = 0;
  }

  static findModelPath(baseDir = __dirname) {
    if (process.env.SMOL_MODEL_PATH && fsSync.existsSync(process.env.SMOL_MODEL_PATH)) {
      return path.resolve(process.env.SMOL_MODEL_PATH);
    }
    const candidates = [
      path.resolve(baseDir, 'models/SmolLM2-360M-Instruct'),
      path.resolve(baseDir, '../webdistillation-m3loy3lo-Llama-SmolLM-1/SmolLM2-360M-Instruct'),
      path.resolve(baseDir, '../../webdistillation-m3loy3lo-Llama-SmolLM-1/SmolLM2-360M-Instruct'),
      path.resolve(baseDir, '../models/SmolLM2-360M-Instruct')
    ];
    for (const c of candidates) {
      if (fsSync.existsSync(c)) {
        return c;
      }
    }
    return null;
  }

  isAvailable() {
    return Boolean(this.modelPath && fsSync.existsSync(this.modelPath));
  }

  isWarm() {
    return Boolean(this.generator !== null);
  }

  async initialize() {
    if (this.generator) return true;
    if (this.isInitializing && this.initPromise) {
      return this.initPromise;
    }
    if (!this.isAvailable()) {
      console.warn('⚠️ [SmolSubAgent] Model directory not found. Warm loading deferred.');
      return false;
    }

    this.isInitializing = true;
    this.initPromise = (async () => {
      try {
        console.log(`🤖 [SmolSubAgent] Warm-loading SmolLM2-360M-Instruct in-process from: "${this.modelPath}"...`);
        const startTime = Date.now();

        if (!transformersModule) {
          transformersModule = await import('@huggingface/transformers');
        }
        const { pipeline } = transformersModule;

        this.generator = await pipeline('text-generation', this.modelPath, {
          dtype: 'fp32'
        });

        this.warmLoadedAt = new Date().toISOString();
        const duration = ((Date.now() - startTime) / 1000).toFixed(2);
        console.log(`✨ [SmolSubAgent] SmolLM2-360M-Instruct warm-loaded successfully in ${duration}s (Resident in memory).`);
        return true;
      } catch (err) {
        console.error('❌ [SmolSubAgent] Failed to warm-load SmolLM2:', err.message);
        this.generator = null;
        return false;
      } finally {
        this.isInitializing = false;
      }
    })();

    return this.initPromise;
  }

  /**
   * Format messages for single-blind sub-agent tool calling
   */
  formatMessages(messages, tools = []) {
    const formatted = [];
    const toolList = tools.map(t => {
      const f = t.function || t;
      const paramProps = f.parameters?.properties || {};
      const propNames = Object.keys(paramProps).join(', ');
      return `- ${f.name}(${propNames}): ${f.description || ''}`;
    }).join('\n');

    const singleBlindDirective = `\nYou are a Senior Developer sub-agent operating as an isolated, single-blind tool calling worker.
To execute a tool call, reply ONLY with a valid JSON block:
{"name": "<tool_name>", "arguments": { ... }}

Available Tools:
${toolList}

When you have concluded your task, verify the result and reply with a plain text final summary without JSON.`;

    for (let i = 0; i < messages.length; i++) {
      const m = messages[i];
      if (m.role === 'system') {
        formatted.push({
          role: 'system',
          content: `${m.content}\n${singleBlindDirective}`
        });
      } else {
        formatted.push({
          role: m.role,
          content: typeof m.content === 'string' ? m.content : JSON.stringify(m.content)
        });
      }
    }

    return formatted;
  }

  /**
   * Extract JSON tool call from SmolLM2 output
   */
  extractToolCall(rawContent, tools = []) {
    if (!rawContent || typeof rawContent !== 'string') return null;

    const toolNameSet = new Set(tools.map(t => (t.function ? t.function.name : t.name)));

    // 1. Try markdown code blocks: ```json { ... } ```
    const codeBlockMatch = rawContent.match(/```(?:json)?\s*([\s\S]*?)\s*```/i);
    if (codeBlockMatch) {
      try {
        const parsed = JSON.parse(codeBlockMatch[1]);
        const name = parsed.name || parsed.tool || parsed.action;
        const args = parsed.arguments || parsed.args || parsed.parameters || {};
        if (toolNameSet.size === 0 || toolNameSet.has(name)) {
          return {
            id: `call_${Date.now()}_${Math.random().toString(36).substr(2, 6)}`,
            name,
            arguments: typeof args === 'object' ? args : {}
          };
        }
      } catch { }
    }

    // 2. Direct JSON object search
    const startIdx = rawContent.indexOf('{');
    const lastIdx = rawContent.lastIndexOf('}');
    if (startIdx !== -1 && lastIdx > startIdx) {
      const jsonSnippet = rawContent.substring(startIdx, lastIdx + 1);
      try {
        const parsed = JSON.parse(jsonSnippet);
        const name = parsed.name || parsed.tool || parsed.action;
        const args = parsed.arguments || parsed.args || parsed.parameters || {};
        if (name && (toolNameSet.size === 0 || toolNameSet.has(name))) {
          return {
            id: `call_${Date.now()}_${Math.random().toString(36).substr(2, 6)}`,
            name,
            arguments: typeof args === 'object' ? args : {}
          };
        }
      } catch { }
    }

    // 3. Key-value fallback matching: e.g. {"path": "...", "start_line": ...}
    // If tool name is inferred from target parameters or context
    return null;
  }

  /**
   * Execute chat completion for sub-agent loop
   */
  async generateChat(messages, { tools = [], temperature = 0.1, maxTokens = 160 } = {}) {
    await this.initialize();
    if (!this.generator) {
      throw new Error('SmolSubAgentEngine is not ready.');
    }

    this.executionCount++;
    const formattedMessages = this.formatMessages(messages, tools);

    const output = await this.generator(formattedMessages, {
      max_new_tokens: maxTokens,
      temperature: Math.max(0.01, temperature)
    });

    const lastMessage = output[0]?.generated_text?.[output[0].generated_text.length - 1];
    const rawContent = lastMessage?.content || (typeof output[0]?.generated_text === 'string' ? output[0].generated_text : '');

    const detectedTool = this.extractToolCall(rawContent, tools);

    const toolCalls = detectedTool ? [{
      id: detectedTool.id,
      type: 'function',
      function: {
        name: detectedTool.name,
        arguments: JSON.stringify(detectedTool.arguments)
      }
    }] : [];

    return {
      id: `chatcmpl_smol_${Date.now()}`,
      model: 'SmolLM2-360M-Instruct',
      choices: [{
        index: 0,
        message: {
          role: 'assistant',
          content: rawContent,
          tool_calls: toolCalls.length > 0 ? toolCalls : undefined
        },
        finish_reason: toolCalls.length > 0 ? 'tool_calls' : 'stop'
      }]
    };
  }

  /**
   * Return an llmClient function compatible with subAgent.js
   */
  createLLMClient() {
    return async (payload, step) => {
      return this.generateChat(payload.messages, {
        tools: payload.tools || [],
        temperature: payload.temperature || 0.1
      });
    };
  }

  getStatus() {
    return {
      engine: 'TransformersJS (In-Process ONNX)',
      model: 'SmolLM2-360M-Instruct',
      modelPath: this.modelPath,
      isAvailable: this.isAvailable(),
      isWarm: this.isWarm(),
      warmLoadedAt: this.warmLoadedAt,
      executionCount: this.executionCount
    };
  }
}

export const smolSubAgentEngine = new SmolSubAgentEngine();
