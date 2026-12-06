import fs from 'fs/promises';
import path from 'path';
import { fileURLToPath } from 'url';
import { executeTool, toolReplaceFileContent, toolTreeSummary } from '../tools.js';
import { memoryManager } from '../memoryManager.js';
import { compactionManager } from '../distillationEngine.js';
import { runSubAgent } from '../subAgent.js';
import { lintFileOrProject } from '../headless_ide/feedback.js';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const PROJECT_ROOT = path.resolve(__dirname, '..');

async function runHarnessUpgradesSuite() {
  console.log('🧪 ========================================================');
  console.log('🧪 Testing Harness Upgrades & Stop Signal Verification');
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

  const tempFile = path.join(PROJECT_ROOT, 'temp_replace_test.js');

  try {
    // -------------------------------------------------------------------------
    // 1. Context-Aware Search & Replace (replace_file_content)
    // -------------------------------------------------------------------------
    console.log('✏️ Test 1: Context-Aware "Search & Replace" in replace_file_content');
    const sampleCode = [
      'function calculateTotal(items) {',
      '    let sum = 0;',
      '    for (const item of items) {',
      '        sum += item.price;',
      '    }',
      '    return sum;',
      '}',
      '',
      'function helperOne() {',
      '    return 1;',
      '}',
      '',
      'function helperTwo() {',
      '    return 1;',
      '}'
    ].join('\n');
    await fs.writeFile(tempFile, sampleCode, 'utf-8');

    // Stage 3: Indentation-aware match (target has 0-space indent, file has 4/8-space indent)
    const indentRes = await toolReplaceFileContent({
      path: tempFile,
      target: 'let sum = 0;\nfor (const item of items) {\n  sum += item.price;\n}',
      replacement: 'let sum = 0;\nfor (const item of items) {\n  sum += item.price * item.qty;\n}'
    });
    assert(indentRes.success === true, 'Indentation-agnostic target block matched successfully');
    assert(indentRes.matchStrategy === 'indentation_aware', `Used strategy "indentation_aware" (got: ${indentRes.matchStrategy})`);

    const updatedAfterIndent = await fs.readFile(tempFile, 'utf-8');
    assert(updatedAfterIndent.includes('    let sum = 0;'), 'Auto-reindented replacement preserved 4-space base indentation');
    assert(updatedAfterIndent.includes('sum += item.price * item.qty;'), 'Replacement body applied accurately');

    // Stage 1b: Line-range scoped replacement to disambiguate duplicate target ("return 1;")
    const scopedRes = await toolReplaceFileContent({
      path: tempFile,
      target: '    return 1;',
      replacement: '    return 2;',
      start_line: 12,
      end_line: 15
    });
    assert(scopedRes.success === true, 'Scoped start_line/end_line disambiguated duplicate target block');
    const afterScoped = await fs.readFile(tempFile, 'utf-8');
    assert(afterScoped.includes('function helperOne() {\n    return 1;\n}') && afterScoped.includes('function helperTwo() {\n    return 2;\n}'), 'Only the scoped occurrence in helperTwo was replaced');

    // Stage 4: Fuzzy context-anchor match
    const fuzzyRes = await toolReplaceFileContent({
      path: tempFile,
      target: 'function calculateTotal(items) {\n    let sum = 0;\n    for (const item of items) {\n        sum += item.price * item.qty; // slight drift\n    }\n    return sum;\n}',
      replacement: 'function calculateTotal(items = []) {\n    return items.reduce((acc, item) => acc + item.price * item.qty, 0);\n}'
    });
    assert(fuzzyRes.success === true, `Fuzzy context-anchor match succeeded (strategy: ${fuzzyRes.matchStrategy})`);

    // -------------------------------------------------------------------------
    // 2. Filtered Keyword-Based Directory Tree (`tree_summary`)
    // -------------------------------------------------------------------------
    console.log('\n🌲 Test 2: Filtered Keyword-Based Directory Navigation (tree_summary)');
    const treeRes = await toolTreeSummary({
      path: PROJECT_ROOT,
      keyword: 'symbolParser',
      max_depth: 3
    });
    assert(treeRes.success === true, 'tree_summary executed successfully');
    assert(treeRes.matchedFiles >= 1, `tree_summary matched ${treeRes.matchedFiles} file(s) for keyword "symbolParser"`);
    assert(treeRes.tree.includes('symbolParser.js'), 'ASCII tree output highlights symbolParser.js and prunes unrelated branches');

    // -------------------------------------------------------------------------
    // 3. Automated Heuristic Injection
    // -------------------------------------------------------------------------
    console.log('\n💉 Test 3: Automated Heuristic Injection');
    await compactionManager.compactContext({
      reason: 'Architecture lock',
      milestone: 'Established core invariants',
      decisionPath: 'Enforce strict modular boundaries and zero-regression linting.',
      heuristics: [
        'Never mutate Lead Architect memory directly from sub-agent scratchpad.',
        'Always run ide_lint after modifying JS or C files.'
      ],
      memoryManager
    });

    const injection = compactionManager.injectHeuristicsIntoInstructions('Refactor helper module.');
    assert(injection.injectedHeuristics.length >= 2, `Injected ${injection.injectedHeuristics.length} active architectural invariants`);
    assert(injection.enrichedInstructions.includes('[Automated Heuristic Injection'), 'Enriched instructions contain formal invariant header');
    assert(injection.enrichedInstructions.includes('Never mutate Lead Architect memory directly'), 'Enriched instructions include learned compaction heuristics');

    // -------------------------------------------------------------------------
    // 4. Self-Correction Loop & Sub-Agent Scratchpad Isolation
    // -------------------------------------------------------------------------
    console.log('\n🔄 Test 4: Self-Correction Loop & Sub-Agent Scratchpad Isolation');
    memoryManager.clear();
    const initialArchitectObs = memoryManager.observations.length;

    // Simulate a 3-step sub-agent run using the deterministic llmClient hook:
    // Step 1: Sub-agent writes a JS file with a deliberate syntax error (`const x = ;`)
    //         -> Post-edit auto-lint triggers the Self-Correction Loop!
    // Step 2: Sub-agent receives the [🔄 SELF-CORRECTION LOOP] directive and fixes the file (`const x = 42;`)
    // Step 3: Sub-agent reports completion.
    let sawSelfCorrectionDirective = false;
    const mockLlmClient = async (payload, step) => {
      const messages = payload.messages;
      if (messages.some(m => typeof m.content === 'string' && m.content.includes('[🔄 SELF-CORRECTION LOOP'))) {
        sawSelfCorrectionDirective = true;
      }

      if (step === 1) {
        return {
          choices: [{
            message: {
              role: 'assistant',
              content: '',
              tool_calls: [{
                id: 'call_step_1',
                type: 'function',
                function: {
                  name: 'write_file',
                  arguments: JSON.stringify({
                    path: tempFile,
                    content: 'export function brokenSyntax() {\n  const x = ;\n  return x;\n}\n',
                    overwrite: true
                  })
                }
              }]
            }
          }]
        };
      }

      if (step === 2) {
        return {
          choices: [{
            message: {
              role: 'assistant',
              content: '',
              tool_calls: [{
                id: 'call_step_2',
                type: 'function',
                function: {
                  name: 'replace_file_content',
                  arguments: JSON.stringify({
                    path: tempFile,
                    target: 'const x = ;',
                    replacement: 'const x = 42;'
                  })
                }
              }]
            }
          }]
        };
      }

      return {
        choices: [{
          message: {
            role: 'assistant',
            content: 'Fixed syntax error via self-correction loop and verified clean lint.'
          }
        }]
      };
    };

    const subAgentRes = await runSubAgent({
      task: 'Write and verify module in temp_replace_test.js',
      instructions: 'Ensure valid JS syntax.',
      targetFiles: [tempFile],
      maxSteps: 5,
      llmClient: mockLlmClient
    });

    assert(subAgentRes.success === true, 'Sub-agent completed task');
    assert(subAgentRes.selfCorrectionsTriggered === 1, `Self-Correction Loop triggered (${subAgentRes.selfCorrectionsTriggered} time)`);
    assert(sawSelfCorrectionDirective === true, 'Sub-agent received [🔄 SELF-CORRECTION LOOP] directive with line context');
    assert(subAgentRes.injectedHeuristics.length >= 2, 'Sub-agent result includes injectedHeuristics metadata');
    assert(subAgentRes.memoryBranch === 'subagent_scratchpad', 'Sub-agent executed on isolated "subagent_scratchpad" memory branch');

    // Verify Scratchpad Isolation:
    // Intermediate write_file / replace_file_content observations live in memoryManager.scratchpad,
    // while Lead Architect only receives 1 distilled summary entry!
    assert(memoryManager.scratchpad.mutations.length === 2, `Scratchpad isolated ${memoryManager.scratchpad.mutations.length} intermediate file mutations`);
    assert(memoryManager.observations.length === initialArchitectObs + 1, `Lead Architect memory only received 1 distilled observation (got: ${memoryManager.observations.length})`);

    const scratchQuery = await executeTool('retrieve_memory', {
      branch: 'subagent_scratchpad',
      file: 'temp_replace_test.js'
    });
    assert(scratchQuery.branch === 'subagent_scratchpad' && scratchQuery.mutations.length === 2, 'retrieve_memory(branch="subagent_scratchpad") retrieves isolated sub-agent state');

    // Verify file is now syntax-clean
    const finalLint = await lintFileOrProject(tempFile);
    assert(finalLint.clean === true, 'Self-corrected file passes ide_lint with 0 errors');

    // Verify Sub-Agent Sacred Space Sanctuary Lifecycle:
    const sacredStatus = memoryManager.getSacredSpaceStatus();
    assert(sacredStatus.sanctuaryState === 'crystallized', 'Sacred space marked as crystallized on completion');
    assert(sacredStatus.sanctuaryLock === false, 'Sanctuary lock released after crystallization');
    assert(sacredStatus.selfCorrectionsCount === 1, 'Sacred space tracked self-correction diagnostics');
    assert(sacredStatus.session && sacredStatus.session.task.includes('temp_replace_test.js'), 'Sacred session metadata preserved');

    // Verify clear_scratchpad tool clears and resets the Sacred Space to pristine state
    const clearResult = await executeTool('clear_scratchpad', { reason: 'Pristine sanctuary reset verification' });
    assert(clearResult.success === true, 'clear_scratchpad tool executed successfully');
    assert(memoryManager.scratchpad.sanctuaryState === 'idle', 'Sacred space reset to idle state');
    assert(memoryManager.scratchpad.mutations.length === 0, 'Sacred space mutations cleared');
    assert(memoryManager.scratchpad.observations.length === 0, 'Sacred space observations cleared');

    // -------------------------------------------------------------------------
    // 5. Stop Button / AbortSignal Cancellation
    // -------------------------------------------------------------------------
    console.log('\n⏹️ Test 5: Stop Signal / AbortController Cancellation');
    const abortController = new AbortController();
    abortController.abort();

    let abortCaught = false;
    try {
      await runSubAgent({
        task: 'Should abort immediately',
        signal: abortController.signal,
        llmClient: mockLlmClient
      });
    } catch (err) {
      if (err.message.includes('stopped by user')) {
        abortCaught = true;
      }
    }
    assert(abortCaught === true, 'Aborted signal halts agent execution immediately');

    console.log(`\n========================================================`);
    console.log(`🎉 Harness Upgrades Suite Completed: ${passed}/${total} Tests Passed`);
    console.log(`========================================================\n`);

    if (passed !== total) process.exit(1);
  } finally {
    await fs.rm(tempFile, { force: true }).catch(() => {});
  }
}

runHarnessUpgradesSuite();
