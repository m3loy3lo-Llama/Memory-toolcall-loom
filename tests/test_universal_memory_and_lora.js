import assert from 'assert';
import fs from 'fs/promises';
import path from 'path';
import { MemoryManager, generateEmbedding, EMBEDDING_DIM } from '../memoryManager.js';
import { ColdWeightAdapter } from '../distillationEngine.js';
import { extractUniversalToolCalls, extractReasoning } from '../modelUtils.js';
import { runSubAgent } from '../subAgent.js';

async function runTests() {
  console.log('🧪 ========================================================');
  console.log('🧪 Testing Universal Memory, Multi-Model Tooling & Unlimited LoRA');
  console.log('🧪 ========================================================\n');

  let passed = 0;
  const check = (cond, msg) => {
    assert(cond, msg);
    console.log(`✅ [PASS] ${msg}`);
    passed++;
  };

  // -------------------------------------------------------------------------
  // 1. Universal Tool Call & Reasoning Extraction across Model Families
  // -------------------------------------------------------------------------
  console.log('🌐 Test 1: Universal Tool-Call & Reasoning Extraction');

  const openaiMsg = {
    tool_calls: [{ id: '1', function: { name: 'view_file', arguments: '{"path":"package.json"}' } }]
  };
  check(extractUniversalToolCalls(openaiMsg)[0].name === 'view_file', 'Extracts native OpenAI tool_calls');

  const mistralMsg = {
    content: '[TOOL_CALLS] [{"name": "grep_search", "arguments": {"query": "ColdWeightAdapter"}}]'
  };
  const mistralCalls = extractUniversalToolCalls(mistralMsg);
  check(mistralCalls.length === 1 && mistralCalls[0].name === 'grep_search', 'Extracts Ministral/Mistral [TOOL_CALLS] array format');

  const mistralFnMsg = {
    content: '[TOOL_CALLS]list_dir{"path":"."}'
  };
  check(extractUniversalToolCalls(mistralFnMsg)[0].name === 'list_dir', 'Extracts Ministral [TOOL_CALLS]name{...} format');

  const xmlMsg = {
    content: '<think>Let me check the directory.</think><tool_call>{"name":"tree_summary","arguments":{"path":"."}}</tool_call>'
  };
  const xmlCalls = extractUniversalToolCalls(xmlMsg);
  check(xmlCalls.length === 1 && xmlCalls[0].name === 'tree_summary', 'Extracts XML <tool_call> format (Qwen/LFM2)');

  const gemmaMsg = {
    content: '<|channel>thought\nInspecting symbols.<channel|><|tool_call>call:ide_get_symbols{"path":"agent.js"}<tool_call|>'
  };
  const gemmaReasoning = extractReasoning(gemmaMsg.content);
  check(gemmaReasoning.reasoning === 'Inspecting symbols.', 'Extracts Gemma 4 <|channel>thought reasoning');
  const gemmaCalls = extractUniversalToolCalls(gemmaMsg);
  check(gemmaCalls.length === 1 && gemmaCalls[0].name === 'ide_get_symbols', 'Extracts Gemma <|tool_call>call:name{...}<tool_call|> format');

  // -------------------------------------------------------------------------
  // 2. Universal Memory Across Model Switches
  // -------------------------------------------------------------------------
  console.log('\n🧠 Test 2: Universal Memory Across Model Switches');
  const testStorage = path.resolve('./trajectories/test_universal');
  const mem = new MemoryManager({ storageDir: testStorage, maxInMemoryTrajectories: Infinity });

  mem.setActiveModel({ model: 'gemma-4-12b-it-qat-q4_0.gguf', hasVision: true });
  check(mem.activeModelProfile.family === 'gemma', 'Detects Gemma model family');
  await mem.recordToolResult('view_file', { path: 'server.js' }, { success: true, content: 'express()' });

  mem.setActiveModel({ model: 'Ministral-3-8B-Instruct-2512-Q8_0.gguf', hasVision: false });
  check(mem.activeModelProfile.family === 'mistral', 'Detects Ministral/Mistral model family');
  check(mem.observations.length === 1, 'Preserves observations across model switch');

  await mem.recordToolResult('grep_search', { query: 'runAgentLoop' }, { matchCount: 2, results: 'agent.js' });
  const recall = mem.retrieveMemory({ query: 'express server' });
  check(recall.results.length >= 1, 'Universal semantic recall works after switching to Ministral 8B');

  // -------------------------------------------------------------------------
  // 3. Sub-Agent with Ministral [TOOL_CALLS] & Memory Training
  // -------------------------------------------------------------------------
  console.log('\n👷 Test 3: Sub-Agent Universal Tool-Calling & Memory Training');
  let stepCounter = 0;
  const subResult = await runSubAgent({
    task: 'Check package.json',
    instructions: 'Read package.json',
    targetFiles: ['package.json'],
    maxSteps: 3,
    llmClient: async () => {
      stepCounter++;
      if (stepCounter === 1) {
        return {
          choices: [{
            message: {
              content: '[TOOL_CALLS] [{"name": "view_file", "arguments": {"path": "package.json", "start_line": 1, "end_line": 10}}]'
            }
          }]
        };
      }
      return {
        choices: [{
          message: {
            content: '<think>Done checking.</think>Verified package.json successfully.'
          }
        }]
      };
    }
  });
  check(subResult.success === true, 'Sub-agent succeeded using Ministral [TOOL_CALLS] format');
  check(subResult.executedToolsCount === 1, 'Sub-agent executed 1 tool');
  check(subResult.summary === 'Verified package.json successfully.', 'Sub-agent stripped <think> block from final report');

  // -------------------------------------------------------------------------
  // 4. Unlimited Embeddings & LoRA Training Speed Benchmark
  // -------------------------------------------------------------------------
  console.log('\n⚡ Test 4: Unlimited Embeddings & LoRA Training Speed');
  const branchDir = path.resolve('./trajectories/test_unlimited_lora');
  const adapter = new ColdWeightAdapter('unlimited_test', branchDir);

  const NUM_EMBEDDINGS = 1500;
  const t0 = performance.now();
  const pairs = [];
  for (let i = 0; i < NUM_EMBEDDINGS; i++) {
    const vec = generateEmbedding(`Universal engineering invariant #${i} module_${i % 20}.js`);
    pairs.push({
      input: vec,
      target: vec,
      sentence: `Invariant #${i} for module_${i % 20}.js`,
      metadata: { index: i }
    });
  }
  const embedMs = performance.now() - t0;

  const t1 = performance.now();
  const trainRes = adapter.distillBatch(pairs, 2);
  const trainMs = performance.now() - t1;

  check(trainRes.steps === NUM_EMBEDDINGS * 2, `Trained ${trainRes.steps} LoRA steps across ${NUM_EMBEDDINGS} embeddings`);
  check(adapter.coldEmbeddings.length === NUM_EMBEDDINGS, `Stored all ${NUM_EMBEDDINGS} cold embeddings without 50-item cap`);
  check(adapter.coldEmbeddings[0].adaptedEmbedding instanceof Float32Array, 'Cold embeddings stored as Float32Array in memory');
  check(adapter.coldEmbeddings[0].adaptedEmbedding.length === EMBEDDING_DIM, 'Preserves 1280-dim latent vectors');

  // Reload from disk and verify all 1,500 embeddings round-trip cleanly
  const reloaded = new ColdWeightAdapter('unlimited_test', branchDir);
  check(reloaded.coldEmbeddings.length === NUM_EMBEDDINGS, `Reloaded all ${NUM_EMBEDDINGS} cold embeddings from compact base64 storage`);

  console.log(`⏱️  Benchmark: 1500 embeddings generated in ${embedMs.toFixed(1)}ms, LoRA trained (3000 steps) + saved in ${trainMs.toFixed(1)}ms`);

  // Cleanup temp test directories
  await fs.rm(testStorage, { recursive: true, force: true }).catch(() => {});
  await fs.rm(branchDir, { recursive: true, force: true }).catch(() => {});

  console.log(`\n🎉 Universal Memory & Unlimited LoRA Suite Completed: ${passed}/${passed} Tests Passed`);
}

runTests().catch(err => {
  console.error('❌ Test failed:', err);
  process.exit(1);
});
