import assert from 'assert';
import { ModelManager, modelManager } from '../modelManager.js';

async function testModelSwitching() {
  console.log('🧪 Starting Multi-Model Loading & Discovery Verification...');

  // 1. Search Directories
  const dirs = ModelManager.getSearchDirectories();
  console.log('✅ Discovered directories:', dirs);
  assert(dirs.length >= 2, 'Should discover at least workspace and Agent directories');

  // 2. Discover Models
  const models = await modelManager.listAvailableModels();
  console.log(`✅ Discovered ${models.length} models:`);
  for (const m of models) {
    console.log(`   - [${m.location.toUpperCase()}] ${m.name} (${m.sizeFormatted})${m.hasVision ? ' 👁️' : ''}`);
    assert(m.path, 'Model must have a resolved path');
    assert(m.sizeBytes > 0, 'Model size must be positive');
  }

  assert(models.length >= 4, `Expected at least 4 models across Gemma and Agent folders, found ${models.length}`);

  // Check specific models exist
  const hasMinistral = models.some(m => m.name.toLowerCase().includes('ministral'));
  const hasGemma4 = models.some(m => m.name.toLowerCase().includes('gemma-4'));
  const hasGemma3 = models.some(m => m.name.toLowerCase().includes('gemma-3'));
  const hasLFM2 = models.some(m => m.name.toLowerCase().includes('lfm2'));

  assert(hasMinistral, 'Ministral model should be discovered');
  assert(hasGemma4, 'Gemma 4 model should be discovered');
  assert(hasGemma3, 'Gemma 3 model should be discovered');
  assert(hasLFM2, 'LFM2 model should be discovered');
  console.log('✅ Verified all 4 core model families discovered');

  // 3. Vision / mmproj matching
  const gemma4 = models.find(m => m.name.toLowerCase().includes('gemma-4'));
  assert(gemma4.hasVision, 'Gemma 4 should match its mmproj projector');
  assert(gemma4.mmprojPath && gemma4.mmprojPath.includes('mmproj-gemma-4'), 'mmprojPath should resolve correctly');

  const ministral = models.find(m => m.name.toLowerCase().includes('ministral'));
  assert(!ministral.hasVision, 'Ministral should not attach an unrelated mmproj');

  const lfm2 = models.find(m => m.name.toLowerCase().includes('lfm2'));
  assert(!lfm2.hasVision, 'LFM2 should not attach an unrelated mmproj');
  console.log('✅ Strict mmproj family matching verified (Gemma 4 has vision, text-only models do not)');

  // 4. Resolve Model Path (Fuzzy / Name / Path)
  const resolvedLfm2 = ModelManager.resolveModelPath('LFM2-24B-A2B-Q4_K_M.gguf');
  assert(resolvedLfm2 && resolvedLfm2.endsWith('LFM2-24B-A2B-Q4_K_M.gguf'), 'Should resolve LFM2 filename');

  const resolvedGemma3 = ModelManager.resolveModelPath('gemma-3');
  assert(resolvedGemma3 && resolvedGemma3.includes('gemma-3-12b'), 'Should resolve gemma-3 prefix');

  const resolvedMinistral = ModelManager.resolveModelPath('Ministral');
  assert(resolvedMinistral && resolvedMinistral.includes('Ministral-3-8B'), 'Should resolve Ministral prefix');
  console.log('✅ Robust model path resolution verified for filenames and prefix aliases');

  // 5. Automatic Context Sizing (avoid directly passing -c unless requested)
  assert.strictEqual(modelManager.ctxSize, null, 'Context size should default to null (auto dynamic sizing)');
  const status = modelManager.getStatus();
  assert.strictEqual(status.ctxSize, 'auto', 'Status should report ctxSize as auto');
  console.log('✅ Context size auto dynamic sizing verified (omits -c to avoid breaking model allocations)');

  console.log('\n🎉 Multi-Model Discovery & Configuration Verification Passed!');
}

testModelSwitching().catch(err => {
  console.error('❌ Test failed:', err);
  process.exit(1);
});
