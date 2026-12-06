import { CompactionManager } from '../distillationEngine.js';
import { executeTool } from '../tools.js';
import { memoryManager } from '../memoryManager.js';
import { modelManager } from '../modelManager.js';
import path from 'path';
import fs from 'fs/promises';

async function runCheckpointTests() {
  console.log('🧪 ========================================================');
  console.log('🧪 Testing Context Checkpointing & Active History Pruning');
  console.log('🧪 ========================================================\n');

  let passed = 0;
  let total = 0;
  const assert = (condition, title) => {
    total++;
    if (condition) {
      console.log(`✅ [PASS] ${title}`);
      passed++;
    } else {
      console.error(`❌ [FAIL] ${title}`);
    }
  };

  try {
    // 1. Compaction Manager Checkpoint Generation
    console.log('📍 Test 1: CompactionManager Checkpoint Output');
    const compactionMgr = new CompactionManager({ defaultBranch: 'checkpoint_test_branch' });
    
    const compactResult = await compactionMgr.compactContext({
      reason: 'Feature refactor milestone',
      milestone: 'Refactored state management subsystem',
      decisionPath: 'Decided to prune active context into LoRA weights to keep KV cache under token budget.',
      heuristics: [
        'Prune conversation steps prior to checkpoint.',
        'Preserve surgical diffs in working memory.'
      ],
      memoryManager
    });

    assert(compactResult.checkpoint !== undefined, 'CompactionManager includes checkpoint in result');
    assert(compactResult.checkpoint.id === compactResult.compactionId, 'Checkpoint ID matches compactionId');
    assert(compactResult.checkpoint.milestone === 'Refactored state management subsystem', 'Checkpoint retains milestone');
    assert(compactResult.checkpoint.heuristics.length === 2, 'Checkpoint retains learned heuristics');
    assert(compactResult.checkpoint.branch === 'checkpoint_test_branch', 'Checkpoint tracks active branch');

    // 2. Tool Execution `compact_context` Checkpoint Passthrough
    console.log('\n🛠️ Test 2: compact_context Tool Checkpoint Return');
    const toolRes = await executeTool('compact_context', {
      milestone: 'Milestone 2 reached',
      reason: 'Compaction call by agent',
      decision_path: 'Pruning old conversational turns',
      heuristics: ['Verify compiler output before completing task']
    });

    assert(toolRes.checkpoint !== undefined, 'compact_context tool returns checkpoint object');
    assert(toolRes.checkpoint.id.startsWith('compact_'), 'Checkpoint has valid compaction ID prefix');
    assert(toolRes.checkpoint.decisionPath === 'Pruning old conversational turns', 'Checkpoint contains decision path');

    // 3. Conversation History Checkpointing Simulation (Client Pruning Logic)
    console.log('\n✂️ Test 3: Client Conversation History Checkpointing & Step Slicing');
    let clientConversationHistory = [
      { role: 'user', content: 'Turn 1: Inspect files' },
      { role: 'assistant', content: 'Turn 1 reply: Inspected 3 files' },
      { role: 'user', content: 'Turn 2: Run build' },
      { role: 'assistant', content: 'Turn 2 reply: Build succeeded' },
      { role: 'user', content: 'Turn 3: Run tests' },
      { role: 'assistant', content: 'Turn 3 reply: Tests passed' }
    ];

    assert(clientConversationHistory.length === 6, 'Initial client history has 6 turns');

    // Compaction triggered at this step
    const priorTurnCount = clientConversationHistory.length;
    const checkpointAnchor = {
      role: 'assistant',
      content: `📍 [Context Checkpoint: ${compactResult.checkpoint.id}]\nMilestone: ${compactResult.checkpoint.milestone}\nDecisions: ${compactResult.checkpoint.decisionPath}`,
      is_checkpoint: true,
      checkpoint_id: compactResult.checkpoint.id,
      checkpoint_data: compactResult.checkpoint
    };

    // Client prunes conversation history to anchor
    clientConversationHistory = [checkpointAnchor];

    assert(clientConversationHistory.length === 1, 'Conversation history successfully pruned to checkpoint anchor');
    assert(clientConversationHistory[0].is_checkpoint === true, 'Anchor retains is_checkpoint flag');

    // Subsequent user message is appended
    const turn4User = { role: 'user', content: 'Turn 4: Implement new feature' };
    clientConversationHistory.push(turn4User);

    assert(clientConversationHistory.length === 2, 'Conversation history only contains checkpoint anchor and Turn 4 user message');
    assert(!clientConversationHistory.some(m => m.content.includes('Turn 1') || m.content.includes('Turn 2')), 'Old turns 1 and 2 are completely absent from payload');

    // 4. Server-Side Slicing Guard in agent.js Simulation
    console.log('\n🛡️ Test 4: Server-Side Checkpoint Slicing Guard');
    // If client accidentally passed full raw history containing a checkpoint anchor
    const unprunedHistoryWithCheckpoint = [
      { role: 'user', content: 'Old raw turn A' },
      { role: 'assistant', content: 'Old raw turn B' },
      checkpointAnchor,
      { role: 'user', content: 'Subsequent turn C' },
      { role: 'assistant', content: 'Subsequent turn D' },
      { role: 'user', content: 'Subsequent turn E' }
    ];

    let lastCpIdx = -1;
    for (let i = unprunedHistoryWithCheckpoint.length - 1; i >= 0; i--) {
      const m = unprunedHistoryWithCheckpoint[i];
      if (m && (m.is_checkpoint || (typeof m.content === 'string' && m.content.includes('[Context Checkpoint')))) {
        lastCpIdx = i;
        break;
      }
    }

    const effectiveActiveMessages = lastCpIdx !== -1 ? unprunedHistoryWithCheckpoint.slice(lastCpIdx) : unprunedHistoryWithCheckpoint;

    assert(lastCpIdx === 2, `Identified checkpoint anchor at index ${lastCpIdx}`);
    assert(effectiveActiveMessages.length === 4, `Server guard pruned prior 2 messages, feeding ${effectiveActiveMessages.length} messages forward`);
    assert(effectiveActiveMessages[0].is_checkpoint === true, 'First message in sliced active context is the checkpoint anchor');
    assert(!effectiveActiveMessages.some(m => m.content.includes('Old raw turn')), 'No pre-checkpoint turns exist in sliced active messages');

    // 5. Full Context Clear & Model Reload with Cold LoRA Adapter Embeddings
    console.log('\n❄️ Test 5: Full Context Clear & Model Reload with Cold LoRA Adapter Embeddings');
    await memoryManager.recordToolResult('replace_file_content', { path: 'engine.js', target: 'old', replacement: 'new' }, { success: true });
    await memoryManager.recordToolResult('grep_search', { query: ' ColdWeightAdapter ' }, { matchCount: 3, results: 'distillationEngine.js:31' });
    assert(memoryManager.mutations.length > 0 && memoryManager.observations.length > 0, 'Pre-compaction hot memory has live mutations and observations');

    const coldReloadCompaction = await compactionMgr.compactContext({
      reason: 'Session boundary reset',
      milestone: 'Completed engine refactor and distilled to Cold LoRA',
      decisionPath: 'Carry task continuity strictly via Cold LoRA 1280-dim embeddings.',
      heuristics: ['Hydrate fresh model sessions exclusively from Cold LoRA Adapter embeddings.'],
      memoryManager
    });

    assert(coldReloadCompaction.clearedAllContext === true, 'Compaction flagged clearedAllContext = true');
    assert(coldReloadCompaction.modelReloaded === true, 'Compaction triggered model reload with Cold LoRA Adapter');
    assert(memoryManager.mutations.length === 0 && memoryManager.observations.length === 0, 'All hot mutations and observations were wiped clean');
    assert(memoryManager.coldAdapterEmbeddings.length > 0, `MemoryManager hydrated with ${memoryManager.coldAdapterEmbeddings.length} Cold LoRA 1280-dim embeddings`);
    assert(modelManager.getStatus().coldAdapter?.branchName === 'checkpoint_test_branch', 'ModelManager bound to active Cold LoRA Adapter branch');

    const postCompactJournal = memoryManager.getJournalMarkdown();
    assert(postCompactJournal.includes('Hydrated Cold LoRA Adapter Embeddings'), 'System prompt journal injects strictly Cold LoRA Adapter embeddings');

    const recalledFromCold = memoryManager.retrieveMemory({ query: 'engine refactor Cold LoRA' });
    assert(recalledFromCold.results.length > 0 && recalledFromCold.results[0].type === 'cold_lora_embedding', 'retrieve_memory recalls task context directly from Cold LoRA Adapter embeddings');

    // Cleanup
    await fs.rm(path.resolve('./trajectories/branches/adapter_checkpoint_test_branch.json'), { force: true }).catch(() => {});
    await fs.rm(path.resolve('./trajectories/compactions/compactions_checkpoint_test_branch.json'), { force: true }).catch(() => {});

    console.log(`\n========================================================`);
    console.log(`🎉 Checkpoint Suite Completed: ${passed}/${total} Tests Passed`);
    console.log(`========================================================\n`);

    if (passed !== total) process.exit(1);
  } catch (err) {
    console.error('Fatal test error:', err);
    process.exit(1);
  }
}

runCheckpointTests();
