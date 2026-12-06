/**
 * Senior Developer Sub-Agent
 * 
 * Part of the Hierarchical Architecture:
 * - Lead Architect: Primary model for high-level reasoning, strategy, and compaction.
 * - Senior Developer: Sub-agent focused on surgical data navigation, retrieval, and code execution.
 *
 * Features:
 * 1. Automated Heuristic Injection: Appends active architectural invariants to instructions.
 * 2. Sub-Agent Scratchpad Branch ("subagent_scratchpad"): Isolates intermediate execution state
 *    from the Lead Architect's high-level memory, distilling only the final outcome on completion.
 * 3. Self-Correction Loop: Automatically detects syntax/build errors from `ide_lint`, `ide_build`,
 *    and file mutations, feeding surrounding code context back for autonomous repair.
 */

import path from 'path';
import { TOOL_DEFINITIONS, executeTool } from './tools.js';
import { modelManager } from './modelManager.js';
import { memoryManager, generateEmbedding } from './memoryManager.js';
import { compactionManager } from './distillationEngine.js';
import { lintFileOrProject } from './headless_ide/feedback.js';
import { extractUniversalToolCalls, extractReasoning, fetchWithRetry } from './modelUtils.js';

const SUBAGENT_SYSTEM_PROMPT = `You are a Senior Developer sub-agent operating under the Lead Architect.
Your mandate is precision execution: inspect files, parse symbols, apply atomic code diffs, run builds, and report structured findings.
Your intermediate tool steps are isolated in the "subagent_scratchpad" memory branch.

Guidelines:
- Strictly adhere to all Injected Architectural Invariants provided below.
- Focus on the assigned task without deviating into high-level re-architecting.
- Use tree_summary, view_file, grep_search, and ide_get_symbols to inspect code directly. Never hallucinate.
- Use ide_apply_diff or context-aware replace_file_content for atomic code edits.
- Run ide_lint or ide_build after editing to verify correctness. If a Self-Correction Loop is triggered, fix the reported syntax/compiler error immediately before finishing.
- When finished, summarize your exact changes, verification results, and any blockers.`;

function extractSubAgentToolCalls(message, allowedToolNames) {
  return extractUniversalToolCalls(message, allowedToolNames);
}

/**
 * Format a structured Self-Correction directive from lint/build diagnostics
 */
function buildSelfCorrectionDirective(sourceTool, targetPath, checkResult, attempt, maxAttempts) {
  const contexts = checkResult.selfCorrectionContext || [];
  const rawErrors = checkResult.errors || checkResult.diagnostics || [];

  let details = '';
  if (contexts.length > 0) {
    details = contexts.map((c, idx) =>
      `Error ${idx + 1} in "${c.file}" (line ${c.line}): ${c.error}\n` +
      (c.surroundingCode ? `Code Context:\n${c.surroundingCode}\n` : '') +
      `Action: ${c.actionRequired}`
    ).join('\n\n');
  } else if (rawErrors.length > 0) {
    details = rawErrors.slice(0, 5).map((e, idx) =>
      `Error ${idx + 1} in "${e.file || targetPath}" (line ${e.line || 1}): ${e.message}`
    ).join('\n');
  } else {
    details = checkResult.stderr || checkResult.stdout || 'Syntax or build check failed.';
  }

  return `[🔄 SELF-CORRECTION LOOP (Attempt ${attempt}/${maxAttempts}) — ${sourceTool} failed on "${targetPath}"]\n` +
    `Diagnostics:\n${details}\n\n` +
    `Please fix the syntax/build error above using replace_file_content or ide_apply_diff and verify with ide_lint / ide_build before concluding your task.`;
}

/**
 * Execute a delegated task using the Senior Developer sub-agent
 */
export async function runSubAgent({
  task,
  instructions = '',
  targetFiles = [],
  maxSteps = Infinity,
  maxSelfCorrections = 3,
  temperature = 0.1,
  signal = null,
  llmClient = null
}) {
  console.log(`\n👷 [Senior Developer Sub-Agent] Task received: "${task}"`);

  // 1. Automated Heuristic Injection: append active architectural invariants
  const { enrichedInstructions, injectedHeuristics, sourceBranch } =
    compactionManager.injectHeuristicsIntoInstructions(instructions);

  console.log(`💉 [Heuristic Injection] Injected ${injectedHeuristics.length} architectural invariant(s) from branch "${sourceBranch}".`);

  // 2. Isolate intermediate state in Sub-Agent Scratchpad memory branch
  const previousMemoryMode = memoryManager.activeMode;
  memoryManager.activeMode = 'subagent_scratchpad';

  try {
    if (!llmClient) {
      await modelManager.start();
    }
    memoryManager.setActiveModel(modelManager.getStatus());

    // Get distilled context handover from compaction manager & scratchpad journal
    const handoverMd = compactionManager.generateHandoverMarkdown();
    const scratchpadMd = memoryManager.getScratchpadMarkdown();

    let targetFilesNote = '';
    if (targetFiles && targetFiles.length > 0) {
      targetFilesNote = `\nTarget Files in Scope: ${targetFiles.map(f => `\`${f}\``).join(', ')}`;
    }

    const systemContent = `${SUBAGENT_SYSTEM_PROMPT}
${targetFilesNote}
${handoverMd}
${scratchpadMd}

### 💉 Active Architectural Invariants & Instructions:
${enrichedInstructions}`;

    const conversation = [
      { role: 'system', content: systemContent },
      { role: 'user', content: `Please execute the following development task:\n${task}` }
    ];

    const executedTools = [];
    const selfCorrectionHistory = [];
    let currentStep = 0;
    let effectiveMaxSteps = maxSteps;
    let selfCorrectionCount = 0;
    let finalReport = '';

    // Exclude delegation tool from sub-agent to prevent recursion
    const subAgentTools = TOOL_DEFINITIONS.filter(t => t.function.name !== 'delegate_subagent');
    const subAgentToolNames = subAgentTools.map(t => t.function.name);
    const mutationTools = new Set(['replace_file_content', 'write_file', 'ide_apply_diff', 'ide_replace_all']);

    while (currentStep < effectiveMaxSteps) {
      if (signal?.aborted) {
        throw new Error('Sub-agent execution stopped by user.');
      }

      currentStep++;

      const payload = {
        model: modelManager.getStatus().model,
        messages: conversation,
        tools: subAgentTools,
        tool_choice: 'auto',
        temperature: temperature
      };

      let data;
      if (typeof llmClient === 'function') {
        data = await llmClient(payload, currentStep);
      } else {
        let response;
        try {
          response = await fetchWithRetry(`${modelManager.apiUrl}/v1/chat/completions`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(payload),
            signal
          });
        } catch (err) {
          throw new Error(`Sub-agent failed to reach model server: ${err.message}`);
        }
        data = await response.json();
      }

      const choice = data.choices && data.choices[0];
      if (!choice || !choice.message) {
        throw new Error('Invalid response received from model in sub-agent loop.');
      }

      const rawMessage = choice.message;
      const toolCalls = extractSubAgentToolCalls(rawMessage, subAgentToolNames);

      if (toolCalls.length === 0) {
        const { cleanedText } = extractReasoning(rawMessage.content || '');
        finalReport = cleanedText || rawMessage.content || 'Task execution completed.';
        break;
      }

      // Sub-agent is executing tools
      console.log(`🔨 [Senior Developer Step ${currentStep}] Executing ${toolCalls.length} tool(s):`,
        toolCalls.map(t => t.name).join(', ')
      );

      conversation.push({
        role: 'assistant',
        content: rawMessage.content || '',
        tool_calls: rawMessage.tool_calls || toolCalls.map(tc => ({
          id: tc.id,
          type: 'function',
          function: { name: tc.name, arguments: JSON.stringify(tc.arguments) }
        }))
      });

      for (const toolCall of toolCalls) {
        if (signal?.aborted) {
          throw new Error('Sub-agent execution stopped by user.');
        }

        const startTime = Date.now();
        let result;
        let error = null;

        try {
          result = await executeTool(toolCall.name, toolCall.arguments);
        } catch (err) {
          error = err.message;
          result = { error: err.message };
        }

        // Automatic Post-Edit Lint Check for Self-Correction on modified source files
        let autoLintCheck = null;
        if (!error && !result?.error && mutationTools.has(toolCall.name)) {
          const editedPath = toolCall.arguments?.path || result?.path;
          if (editedPath) {
            const ext = path.extname(editedPath).toLowerCase();
            if (['.js', '.mjs', '.c', '.cpp', '.h', '.hpp', '.json'].includes(ext)) {
              try {
                autoLintCheck = await lintFileOrProject(editedPath, { autoFix: true });
                if (autoLintCheck.autoFixesApplied?.length > 0) {
                  result.autoFixesApplied = autoLintCheck.autoFixesApplied;
                }
                if (!autoLintCheck.clean) {
                  result.postEditLintErrors = autoLintCheck.errors;
                  result.selfCorrectionRequired = true;
                  result.selfCorrectionContext = autoLintCheck.selfCorrectionContext;
                }
              } catch {
                // Non-fatal
              }
            }
          }
        }

        const durationMs = Date.now() - startTime;
        const isSuccess = !error && !result?.error && result?.success !== false;
        const resultSummary = isSuccess
          ? (typeof result === 'object' && result.message ? result.message : 'Success')
          : `Error: ${error || result?.error || 'Check failed'}`;

        // Record in isolated Scratchpad ActionChainTracker
        compactionManager.scratchpadChainTracker.recordAction(
          toolCall.name,
          toolCall.arguments,
          resultSummary,
          isSuccess
        );

        // Record into isolated Sub-Agent Scratchpad memory branch ("subagent_scratchpad")
        if (memoryManager) {
          await memoryManager.recordSubAgentScratchpad(toolCall.name, toolCall.arguments, result).catch(() => {});
        }

        executedTools.push({
          name: toolCall.name,
          arguments: toolCall.arguments,
          durationMs,
          resultSummary,
          branch: 'subagent_scratchpad',
          result
        });

        conversation.push({
          role: 'tool',
          tool_call_id: toolCall.id,
          name: toolCall.name,
          content: typeof result === 'object' ? JSON.stringify(result) : String(result)
        });

        // ---------------------------------------------------------------------
        // 3. Self-Correction Loop for ide_lint, ide_build, or Post-Edit Lint
        // ---------------------------------------------------------------------
        const lintFailed = (toolCall.name === 'ide_lint' && result && (!result.clean || result.errorCount > 0));
        const buildFailed = (toolCall.name === 'ide_build' && result && result.success === false);
        const postEditFailed = (autoLintCheck && !autoLintCheck.clean);

        if ((lintFailed || buildFailed || postEditFailed) && selfCorrectionCount < maxSelfCorrections) {
          selfCorrectionCount++;
          // Grant bonus step allowance if near limit so sub-agent can complete the repair
          if (currentStep >= effectiveMaxSteps) {
            effectiveMaxSteps += 2;
          }

          const diagSource = postEditFailed ? autoLintCheck : result;
          const targetRef = toolCall.arguments?.path || toolCall.arguments?.directory || result?.target || '.';
          const directive = buildSelfCorrectionDirective(
            postEditFailed ? `${toolCall.name} -> auto_lint` : toolCall.name,
            targetRef,
            diagSource,
            selfCorrectionCount,
            maxSelfCorrections
          );

          console.log(`🔄 [Self-Correction Loop ${selfCorrectionCount}/${maxSelfCorrections}] Triggered on "${targetRef}"`);
          selfCorrectionHistory.push({
            attempt: selfCorrectionCount,
            triggerTool: toolCall.name,
            target: targetRef,
            errors: diagSource.errors || diagSource.diagnostics || []
          });

          conversation.push({
            role: 'user',
            content: directive
          });
        }
      }
    }

    // Train the isolated subagent_scratchpad LoRA adapter on the sub-agent's transition pairs
    const scratchTransitions = compactionManager.scratchpadChainTracker.extractTransitionPairs();
    compactionManager.scratchpadChainTracker.finalizeChain(task);
    let scratchpadDistillation = { steps: 0, avgLoss: 0 };
    if (scratchTransitions.length > 0 && compactionManager.scratchpadAdapter) {
      scratchpadDistillation = compactionManager.scratchpadAdapter.distillBatch(scratchTransitions, 2);
    }

    // Distill scratchpad outcome into a single clean summary in Lead Architect memory
    const scratchpadDistilled = await memoryManager.distillScratchpadToArchitect({
      task,
      summary: finalReport,
      promoteMutations: true
    });

    // Also anchor the distilled sub-agent outcome into the active project Cold LoRA adapter
    // so sub-agent learnings transfer universally across model switches
    if (compactionManager.projectAdapter && executedTools.length > 0) {
      const outcomeSentence = `Sub-Agent Outcome (${memoryManager.activeModelProfile?.name || 'universal'}): ${task} -> ${String(finalReport).slice(0, 180)}`;
      const outcomeVec = generateEmbedding(outcomeSentence);
      compactionManager.projectAdapter.distillBatch([{
        input: outcomeVec,
        target: outcomeVec,
        sentence: outcomeSentence,
        metadata: { type: 'subagent_outcome', model: memoryManager.activeModelProfile?.name || 'universal' }
      }], 1);
    }

    console.log(`✅ [Senior Developer Sub-Agent] Completed task with ${executedTools.length} tool execution(s) (Self-corrections: ${selfCorrectionCount}).`);

    return {
      success: true,
      task,
      summary: finalReport,
      memoryBranch: 'subagent_scratchpad',
      injectedHeuristics,
      selfCorrectionsTriggered: selfCorrectionCount,
      selfCorrectionHistory,
      scratchpadDistillation,
      scratchpadSummary: scratchpadDistilled,
      executedToolsCount: executedTools.length,
      executedTools,
      stepsUsed: currentStep
    };
  } finally {
    // Always restore memory manager mode back to Lead Architect
    memoryManager.activeMode = previousMemoryMode;
  }
}
