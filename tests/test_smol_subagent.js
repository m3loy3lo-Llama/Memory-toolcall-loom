import assert from 'assert';
import { smolSubAgentEngine } from '../smolSubAgentEngine.js';
import { runSubAgent } from '../subAgent.js';

async function testSmolSubAgent() {
  console.log('🧪 Starting Warm-Loaded SmolLM2 Sub-Agent Verification...');

  // 1. Availability check
  console.log('1. Checking model availability...');
  assert(smolSubAgentEngine.isAvailable(), 'SmolLM2-360M model should be available in models directory');
  console.log('✅ Model directory found at:', smolSubAgentEngine.modelPath);

  // 2. Warm-loading engine
  console.log('\n2. Warm-loading engine in-process...');
  const initSuccess = await smolSubAgentEngine.initialize();
  assert(initSuccess, 'SmolSubAgentEngine initialization should succeed');
  assert(smolSubAgentEngine.isWarm(), 'SmolSubAgentEngine should report isWarm = true');
  console.log('✅ Status:', smolSubAgentEngine.getStatus());

  // 3. Test generateChat with tool schema
  console.log('\n3. Testing generateChat with single-blind tool calling...');
  const testMessages = [
    { role: 'system', content: 'You are a Senior Developer sub-agent.' },
    { role: 'user', content: 'Inspect line 1 to 20 of package.json using view_file.' }
  ];
  const testTools = [
    {
      function: {
        name: 'view_file',
        description: 'View file lines with range slicing',
        parameters: {
          properties: {
            path: { type: 'string' },
            start_line: { type: 'number' },
            end_line: { type: 'number' }
          }
        }
      }
    }
  ];

  const chatResponse = await smolSubAgentEngine.generateChat(testMessages, {
    tools: testTools,
    maxTokens: 80,
    temperature: 0.1
  });

  console.log('✅ Received chat completion response:');
  console.log('   - Model:', chatResponse.model);
  console.log('   - Content:', chatResponse.choices[0].message.content.trim());
  if (chatResponse.choices[0].message.tool_calls) {
    console.log('   - Detected Tool Call:', chatResponse.choices[0].message.tool_calls);
  }

  // 4. Test runSubAgent using the warm-loaded SmolLM2 engine
  console.log('\n4. Testing runSubAgent integration...');
  const result = await runSubAgent({
    task: 'Inspect package.json and verify dependency configuration',
    instructions: 'Check that @huggingface/transformers is present in package.json',
    targetFiles: ['package.json'],
    maxSteps: 2
  });

  console.log('✅ Sub-Agent finished execution:');
  console.log('   - Success:', result.success);
  console.log('   - Tool Executions:', result.executedToolsCount || 0);
  console.log('   - Final Summary:', result.summary);
  console.log('   - Execution Count:', smolSubAgentEngine.executionCount);

  console.log('\n🎉 Warm-Loaded SmolLM2 Sub-Agent Verification Passed!');
}

testSmolSubAgent().catch(err => {
  console.error('❌ Test failed:', err);
  process.exit(1);
});
