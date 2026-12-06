/**
 * Universal Model Utilities
 *
 * Provides model-agnostic tool-call extraction, reasoning tag stripping,
 * model family profiling, and resilient llama-server HTTP fetch across
 * Gemma, Ministral/Mistral, LFM2, Qwen, Llama, and other GGUF models.
 */

export const KNOWN_TOOL_NAMES = [
  'list_dir', 'tree_summary', 'view_file', 'grep_search',
  'replace_file_content', 'write_file', 'run_command', 'generate_image',
  'ide_get_structure', 'ide_get_symbols', 'ide_find_references',
  'ide_get_context', 'ide_apply_diff', 'ide_replace_all',
  'ide_lint', 'ide_build',
  'retrieve_memory', 'compact_context', 'delegate_subagent', 'switch_memory_branch'
];

/**
 * Strip model-specific reasoning/thinking tags from assistant text.
 */
export function extractReasoning(text) {
  if (!text) return { reasoning: null, cleanedText: '' };

  const patterns = [
    /<think>([\s\S]*?)<\/think>/i,
    /<\|think\|>([\s\S]*?)<turn\|>/i,
    /<\|channel>thought\s*([\s\S]*?)<channel\|>/i,
    /\[THOUGHT\]([\s\S]*?)\[\/THOUGHT\]/i
  ];

  for (const regex of patterns) {
    const match = text.match(regex);
    if (match) {
      const reasoning = match[1].trim();
      const cleanedText = text.replace(match[0], '').trim();
      return { reasoning, cleanedText };
    }
  }

  return { reasoning: null, cleanedText: text };
}

/**
 * Safely parse a JSON string or return fallback object.
 */
function safeParseArgs(rawArgs) {
  if (!rawArgs) return {};
  if (typeof rawArgs === 'object') return rawArgs;
  try {
    return JSON.parse(rawArgs);
  } catch {
    return { raw: rawArgs };
  }
}

/**
 * Normalize a parsed tool-call object into { id, name, arguments }.
 */
function normalizeParsedToolCall(parsed, allowedSet, idx = 0) {
  if (!parsed || typeof parsed !== 'object') return null;
  const name = parsed.name || parsed.action || parsed.tool || parsed.function?.name;
  if (!name || !allowedSet.has(name)) return null;
  const rawArgs = parsed.arguments ?? parsed.action_input ?? parsed.parameters ?? parsed.args ?? parsed.function?.arguments ?? {};
  const args = safeParseArgs(rawArgs);
  return {
    id: parsed.id || `inline_${Date.now()}_${idx}`,
    name,
    arguments: typeof args === 'object' && args !== null ? args : { query: String(args) }
  };
}

/**
 * Extract tool calls universally from any model's response message:
 * 1. Native OpenAI `message.tool_calls`
 * 2. Mistral/Ministral `[TOOL_CALLS] [...]` or `[TOOL_CALLS]name{...}`
 * 3. XML `<tool_call>{...}</tool_call>`
 * 4. Fenced ```json ... ``` blocks or inline JSON objects
 */
export function extractUniversalToolCalls(message, allowedToolNames = KNOWN_TOOL_NAMES) {
  if (!message) return [];
  const allowedSet = new Set(allowedToolNames);

  // 1. Native OpenAI tool_calls
  if (Array.isArray(message.tool_calls) && message.tool_calls.length > 0) {
    return message.tool_calls.map((tc, idx) => ({
      id: tc.id || `call_${Date.now()}_${idx}_${Math.random().toString(36).substr(2, 4)}`,
      name: tc.function?.name || tc.name,
      arguments: safeParseArgs(tc.function?.arguments ?? tc.arguments)
    }));
  }

  const { cleanedText } = extractReasoning(message.content || '');
  const content = cleanedText || message.content || '';
  if (!content) return [];

  const extracted = [];

  // 2. Mistral / Ministral `[TOOL_CALLS]` format
  if (content.includes('[TOOL_CALLS]')) {
    const afterTag = content.split('[TOOL_CALLS]').slice(1).join('[TOOL_CALLS]').trim();
    // Case A: `[TOOL_CALLS] [{"name": "...", "arguments": {...}}]`
    if (afterTag.startsWith('[')) {
      try {
        const endBracket = afterTag.lastIndexOf(']');
        const arr = JSON.parse(afterTag.slice(0, endBracket + 1));
        if (Array.isArray(arr)) {
          arr.forEach((item, idx) => {
            const norm = normalizeParsedToolCall(item, allowedSet, idx);
            if (norm) extracted.push(norm);
          });
          if (extracted.length > 0) return extracted;
        }
      } catch {
        // Fall through to other parsers
      }
    }
    // Case B: `[TOOL_CALLS]tool_name{"arg": ...}`
    const fnMatch = afterTag.match(/^([a-zA-Z0-9_]+)\s*(\{[\s\S]*\})/);
    if (fnMatch && allowedSet.has(fnMatch[1])) {
      try {
        const args = JSON.parse(fnMatch[2]);
        return [{ id: `mistral_${Date.now()}`, name: fnMatch[1], arguments: args }];
      } catch {
        // Fall through
      }
    }
  }

  // 3. XML `<tool_call>...</tool_call>` (Qwen / LFM2 / Hermes)
  const xmlMatches = [...content.matchAll(/<tool_call>\s*([\s\S]*?)\s*<\/tool_call>/gi)];
  if (xmlMatches.length > 0) {
    for (let i = 0; i < xmlMatches.length; i++) {
      try {
        const parsed = JSON.parse(xmlMatches[i][1]);
        const norm = normalizeParsedToolCall(parsed, allowedSet, i);
        if (norm) extracted.push(norm);
      } catch {
        // Ignore malformed block
      }
    }
    if (extracted.length > 0) return extracted;
  }

  // 4. Gemma `<|tool_call>call:name{...}<tool_call|>`
  const gemmaMatches = [...content.matchAll(/<\|tool_call>\s*call:([a-zA-Z0-9_]+)\s*(\{[\s\S]*?\})\s*<tool_call\|>/gi)];
  if (gemmaMatches.length > 0) {
    for (let i = 0; i < gemmaMatches.length; i++) {
      const name = gemmaMatches[i][1];
      if (allowedSet.has(name)) {
        extracted.push({
          id: `gemma_${Date.now()}_${i}`,
          name,
          arguments: safeParseArgs(gemmaMatches[i][2])
        });
      }
    }
    if (extracted.length > 0) return extracted;
  }

  // 5. Fenced ```json ... ``` blocks
  const fencedMatches = [...content.matchAll(/```(?:json)?\s*([\s\S]*?)```/gi)];
  for (let i = 0; i < fencedMatches.length; i++) {
    try {
      const parsed = JSON.parse(fencedMatches[i][1].trim());
      if (Array.isArray(parsed)) {
        parsed.forEach((item, j) => {
          const norm = normalizeParsedToolCall(item, allowedSet, j);
          if (norm) extracted.push(norm);
        });
      } else {
        const norm = normalizeParsedToolCall(parsed, allowedSet, i);
        if (norm) extracted.push(norm);
      }
    } catch {
      // Ignore non-tool JSON blocks
    }
  }
  if (extracted.length > 0) return extracted;

  // 6. Raw inline JSON object fallback
  if (content.includes('{') && content.includes('}')) {
    const startIdx = content.indexOf('{');
    const lastIdx = content.lastIndexOf('}');
    if (startIdx !== -1 && lastIdx > startIdx) {
      const jsonSub = content.substring(startIdx, lastIdx + 1);
      try {
        const parsed = JSON.parse(jsonSub);
        const norm = normalizeParsedToolCall(parsed, allowedSet, 0);
        if (norm) return [norm];
      } catch {
        // Not a single valid JSON object
      }
    }
  }

  return [];
}

/**
 * Resilient fetch with exponential backoff retry for llama-server.
 */
export async function fetchWithRetry(url, options, maxRetries = 2, delayMs = 1200) {
  let lastError;
  for (let attempt = 1; attempt <= maxRetries + 1; attempt++) {
    if (options?.signal?.aborted) {
      const abortErr = new Error('Generation stopped by user.');
      abortErr.name = 'AbortError';
      throw abortErr;
    }
    try {
      const response = await fetch(url, options);
      if (response.ok) return response;

      const errText = await response.text().catch(() => '');
      if (attempt <= maxRetries && (response.status === 503 || response.status === 502 || response.status === 500)) {
        console.warn(`⚠️ [Attempt ${attempt}] llama-server status ${response.status}. Retrying in ${delayMs * attempt}ms...`);
        await new Promise(r => setTimeout(r, delayMs * attempt));
        continue;
      }
      throw new Error(`llama-server returned status ${response.status}: ${errText}`);
    } catch (err) {
      if (err.name === 'AbortError' || options?.signal?.aborted) {
        const abortErr = new Error('Generation stopped by user.');
        abortErr.name = 'AbortError';
        throw abortErr;
      }
      lastError = err;
      if (attempt <= maxRetries) {
        console.warn(`⚠️ [Attempt ${attempt}] Failed to reach llama-server: ${err.message}. Retrying in ${delayMs * attempt}ms...`);
        await new Promise(r => setTimeout(r, delayMs * attempt));
      }
    }
  }
  throw lastError;
}
