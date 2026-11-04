import { ColdWeightAdapter, ActionChainTracker, CompactionManager } from '../distillationEngine.js';
import { memoryManager } from '../memoryManager.js';
import path from 'path';
import fs from 'fs/promises';

async function runTestSuite() {
  console.log('🧪 ========================================================');
  console.log('🧪 Testing Tiered Distillation, Compaction & Sub-Agent Suite');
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
    // 1. ColdWeightAdapter LoRA Matrix Tests
    console.log('🧊 Test 1: ColdWeightAdapter Forward & Online LoRA Training');
    const adapter = new ColdWeightAdapter('test_branch', path.resolve('./trajectories/test_branches'));
    const dummyVec = new Float32Array(1280).fill(0.05);
    const adaptedBefore = adapter.adapt(dummyVec);
    assert(adaptedBefore.length === 1280, 'Adapter preserves 1280-dim embedding space');

    const targetVec = new Float32Array(1280).fill(0.1);
    const initialLoss = adapter.trainPair(dummyVec, targetVec);
    assert(typeof initialLoss === 'number' && initialLoss > 0, `Train step computed loss (${initialLoss.toFixed(6)})`);

    const batch = [
      { input: dummyVec, target: targetVec },
      { input: targetVec, target: dummyVec }
    ];
    const distillRes = adapter.distillBatch(batch, 2);
    assert(distillRes.steps > 0, `Distilled batch of ${distillRes.steps} steps into LoRA matrices`);

    adapter.saveWeightsSync();
    assert(adapter.loadWeightsSync() === true, 'Successfully persisted and reloaded LoRA adapter weights');

    // 2. ActionChainTracker Tests
    console.log('\n🔗 Test 2: Action Chain Connective Tissue & Prediction');
    const tracker = new ActionChainTracker();
    tracker.recordAction('list_dir', { path: '.' }, 'Found 10 files');
    tracker.recordAction('grep_search', { query: 'function' }, 'Matched 3 lines');
    
    const suggestion = tracker.suggestNextAction();
    assert(suggestion.tool === 'view_file', `Predicted next tool after grep is "view_file" (got: ${suggestion.tool})`);

    const pairs = tracker.extractTransitionPairs();
    assert(pairs.length === 1, `Extracted ${pairs.length} action transition pair for connective tissue training`);
    assert(pairs[0].metadata.fromTool === 'list_dir' && pairs[0].metadata.toTool === 'grep_search', 'Transition pair links list_dir -> grep_search');

    // 3. Smart Compaction & Reasoning Distillation
    console.log('\n🧹 Test 3: Reasoning-Centric Smart Compaction');
    const compactionMgr = new CompactionManager({ defaultBranch: 'test_heuristics' });
    
    // Simulate some memory manager observations
    await memoryManager.recordToolResult('replace_file_content', { path: 'test.js', target: 'a', replacement: 'b' }, { success: true });
    
    const compaction = await compactionMgr.compactContext({
      reason: 'Milestone Alpha completed',
      milestone: 'Refactored memory subsystem with Low-Rank adapters',
      decisionPath: 'Chose LoRA adapters over full fine-tuning to prevent catastrophic forgetting and maintain sub-millisecond execution.',
      heuristics: [
        'Always check syntax before committing edits.',
        'Preserve surgical diffs rather than full file overwrites.'
      ],
      memoryManager
    });

    assert(compaction.success, 'Compaction completed successfully');
    assert(compaction.distillation.steps > 0, `Distilled ${compaction.distillation.steps} steps into cold weights`);
    assert(compaction.handoverBrief.includes('Workspace Orientation'), 'Handover briefing generated for incoming agent');
    assert(compaction.handoverBrief.includes('Chose LoRA adapters'), 'Handover briefing captures the architectural decision reasoning');

    // 4. Contextual Branching Tests
    console.log('\n🌿 Test 4: Contextual Branch Swapping');
    const switchRes = await compactionMgr.switchBranch('project_beta');
    assert(switchRes.success && switchRes.branch === 'project_beta', 'Swapped to new contextual memory branch "project_beta"');
    
    const branches = await compactionMgr.listBranches();
    assert(branches.includes('project_beta') && branches.includes('general_heuristics'), 'Branches list contains both base and project branches');

    // Cleanup test branch files
    await fs.rm(path.resolve('./trajectories/test_branches'), { recursive: true, force: true }).catch(() => {});

    console.log(`\n========================================================`);
    console.log(`🎉 Suite Completed: ${passed}/${total} Tests Passed`);
    console.log(`========================================================\n`);

    if (passed !== total) process.exit(1);
  } catch (err) {
    console.error('Fatal test error:', err);
    process.exit(1);
  }
}

runTestSuite();
