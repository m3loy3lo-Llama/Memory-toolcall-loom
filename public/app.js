// State Management
let attachedImages = []; // Array of { id, name, base64, size }
let attachedDocs = [];   // Array of { id, name, content, size }
let conversationHistory = []; // Standard OpenAI-compatible format
let activeCheckpoint = null; // Current context checkpoint anchor
let turnsSinceCheckpoint = 0; // Number of turns executed since the last checkpoint

// DOM Elements
const messagesContainer = document.getElementById('messages-container');
const chatForm = document.getElementById('chat-form');
const promptInput = document.getElementById('prompt-input');
const imageUpload = document.getElementById('image-upload');
const folderUpload = document.getElementById('folder-upload');
const attachBtn = document.getElementById('attach-btn');
const attachmentDropdown = document.getElementById('attachment-dropdown');
const attachFilesOpt = document.getElementById('attach-files-opt');
const attachFolderOpt = document.getElementById('attach-folder-opt');
const imagePreviewBar = document.getElementById('image-preview-bar');
const clearChatBtn = document.getElementById('clear-chat-btn');
const engineStatus = document.getElementById('engine-status');
const activeModelName = document.getElementById('active-model-name');
const modelSelector = document.getElementById('model-selector');
const branchSelector = document.getElementById('branch-selector');
const compactTriggerBtn = document.getElementById('compact-trigger-btn');
const compactBtnFooter = document.getElementById('compact-btn-footer');
const tierHotVal = document.getElementById('tier-hot-val');
const tierWarmVal = document.getElementById('tier-warm-val');
const tierColdVal = document.getElementById('tier-cold-val');
const tierScratchpadVal = document.getElementById('tier-scratchpad-val');
const tierChainVal = document.getElementById('tier-chain-val');
const checkpointStatusPill = document.getElementById('checkpoint-status-pill');
const checkpointStatusText = document.getElementById('checkpoint-status-text');
const sendBtn = document.getElementById('send-btn');
const stopBtn = document.getElementById('stop-btn');
let currentActiveModel = 'Assistant';
let activeChatAbortController = null;

function setGeneratingState(isGenerating) {
  if (sendBtn) sendBtn.classList.toggle('hidden', isGenerating);
  if (stopBtn) stopBtn.classList.toggle('hidden', !isGenerating);
  if (engineStatus) {
    engineStatus.textContent = isGenerating ? 'Generating / Executing Tools...' : 'Inference Ready';
  }
}

if (stopBtn) {
  stopBtn.addEventListener('click', async () => {
    if (activeChatAbortController) {
      activeChatAbortController.abort();
      activeChatAbortController = null;
    }
    setGeneratingState(false);
    try {
      await fetch('/api/chat/stop', { method: 'POST' });
    } catch {
      // Ignore network errors on stop
    }
  });
}

// Auto-grow textarea
promptInput.addEventListener('input', () => {
  promptInput.style.height = 'auto';
  promptInput.style.height = promptInput.scrollHeight + 'px';
});

// Dropdown Toggles
attachBtn.addEventListener('click', (e) => {
  e.stopPropagation();
  attachmentDropdown.classList.toggle('hidden');
});

document.addEventListener('click', () => {
  attachmentDropdown.classList.add('hidden');
});

attachFilesOpt.addEventListener('click', () => {
  imageUpload.click();
  attachmentDropdown.classList.add('hidden');
});

attachFolderOpt.addEventListener('click', () => {
  folderUpload.click();
  attachmentDropdown.classList.add('hidden');
});

// Format byte sizes
function formatBytes(bytes) {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

// Fetch Engine Status
async function updateStatus() {
  try {
    const res = await fetch('/api/status');
    if (res.ok) {
      const data = await res.json();
      if (engineStatus) {
        engineStatus.textContent = data.status === 'ready' ? 'Inference Ready' : (data.status === 'starting' ? 'Starting Model...' : 'Offline');
      }
      if (activeModelName && data.model) {
        currentActiveModel = data.model.replace(/\.gguf$/i, '');
        activeModelName.textContent = currentActiveModel;
      }
      const memStatusText = document.getElementById('memory-status-text');
      if (memStatusText && data.workingMemory) {
        const coldCount = data.workingMemory.coldEmbeddings || 0;
        memStatusText.textContent = coldCount > 0 && data.workingMemory.mutations === 0 && data.workingMemory.observations === 0
          ? `Memory: Cold LoRA Active (${coldCount} latent vectors)`
          : `Memory: ${data.workingMemory.mutations} edits, ${data.workingMemory.observations} obs (${data.workingMemory.trajectories} trainable)`;
      }
    }
  } catch {
    if (engineStatus) engineStatus.textContent = 'Connecting...';
  }
}

// Fetch & Populate Models for Hot-Swapping
async function loadAvailableModels() {
  if (!modelSelector) return;
  try {
    const res = await fetch('/api/models');
    if (!res.ok) return;
    const data = await res.json();
    if (!data.models || data.models.length === 0) {
      modelSelector.innerHTML = '<option value="">No models detected</option>';
      return;
    }

    modelSelector.innerHTML = '';
    data.models.forEach(model => {
      const opt = document.createElement('option');
      opt.value = model.path;
      const visionBadge = model.hasVision ? ' 👁️' : '';
      opt.textContent = `${model.displayName || model.name} (${model.sizeFormatted})${visionBadge}`;
      if (model.isActive) {
        opt.selected = true;
      }
      modelSelector.appendChild(opt);
    });
  } catch (err) {
    console.warn('Failed to load models list:', err);
  }
}

if (modelSelector) {
  modelSelector.addEventListener('change', async () => {
    const selectedPath = modelSelector.value;
    if (!selectedPath) return;

    if (engineStatus) engineStatus.textContent = 'Hot-Swapping Model...';
    try {
      const res = await fetch('/api/models/switch', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ modelPath: selectedPath })
      });
      const data = await res.json();
      if (data.success && data.status) {
        currentActiveModel = data.status.model.replace(/\.gguf$/i, '');
        if (activeModelName) activeModelName.textContent = currentActiveModel;
        if (engineStatus) engineStatus.textContent = 'Inference Ready';
      } else {
        alert(`Failed to switch model: ${data.error || 'Unknown error'}`);
        await updateStatus();
      }
    } catch (err) {
      alert(`Network error while switching model: ${err.message}`);
      await updateStatus();
    }
  });
}

// Update Tiered Memory (Hot, Warm, Cold)
async function updateTiers() {
  try {
    const res = await fetch('/api/memory/tiers');
    if (res.ok) {
      const data = await res.json();
      const tiers = data.tiers;
      if (tierHotVal && tiers.hot) {
        tierHotVal.textContent = `${(tiers.hot.liveMutations || 0) + (tiers.hot.liveObservations || 0)} ops`;
      }
      if (tierWarmVal && tiers.warm) {
        tierWarmVal.textContent = `${tiers.warm.compactionsCount || 0} summaries`;
      }
      if (tierColdVal && tiers.cold) {
        const embCount = tiers.cold.coldEmbeddingsCount || 0;
        tierColdVal.textContent = `${tiers.cold.trainSteps || 0} steps (${embCount} vecs)`;
      }
      if (tierScratchpadVal && tiers.scratchpad) {
        const scratchOps = (tiers.scratchpad.observations || 0) + (tiers.scratchpad.mutations || 0);
        tierScratchpadVal.textContent = `${scratchOps} ops (${tiers.scratchpad.trainSteps || 0} steps)`;
      }
      if (tierChainVal && tiers.actionChains) {
        tierChainVal.textContent = tiers.actionChains.activeChainLength > 0 
          ? `${tiers.actionChains.activeChainLength} active` 
          : 'idle';
      }
    }
  } catch (err) {
    // Non-fatal
  }
}

// Load Contextual Memory Branches
async function loadBranches() {
  if (!branchSelector) return;
  try {
    const res = await fetch('/api/memory/branches');
    if (!res.ok) return;
    const data = await res.json();
    if (!data.branches) return;

    branchSelector.innerHTML = '';
    data.branches.forEach(b => {
      const opt = document.createElement('option');
      opt.value = b;
      opt.textContent = b;
      if (b === data.activeBranch) opt.selected = true;
      branchSelector.appendChild(opt);
    });
  } catch {
    // Non-fatal
  }
}

if (branchSelector) {
  branchSelector.addEventListener('change', async () => {
    const branchName = branchSelector.value;
    if (!branchName) return;
    try {
      const res = await fetch('/api/memory/branch', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ branch_name: branchName })
      });
      const data = await res.json();
      if (data.success) {
        updateTiers();
      }
    } catch (err) {
      alert(`Failed to switch memory branch: ${err.message}`);
    }
  });
}

// Render Checkpoint Divider & Card in UI
function renderCheckpointCard({ id, milestone, decisionPath, heuristics, branch, distillationSteps, coldEmbeddingsCount, priorMsgCount, timestamp }) {
  const divider = document.createElement('div');
  divider.className = 'checkpoint-divider';
  divider.id = `checkpoint-${id}`;

  const heuristicsHtml = (heuristics || []).map(h => 
    `<span class="checkpoint-heuristic-tag">💡 ${h}</span>`
  ).join('');

  divider.innerHTML = `
    <div class="checkpoint-line"></div>
    <div class="checkpoint-card">
      <div class="checkpoint-card-header">
        <div class="checkpoint-title">
          <span class="checkpoint-pin">❄️</span>
          <span class="checkpoint-badge">Cold LoRA Adapter Reload & Context Cleared</span>
          <span class="checkpoint-id">${id}</span>
        </div>
        <span class="checkpoint-time">${timestamp || new Date().toLocaleTimeString()}</span>
      </div>
      <div class="checkpoint-card-body">
        <div class="checkpoint-milestone">
          <strong>Milestone:</strong> ${milestone}
        </div>
        <div class="checkpoint-decisions">
          <strong>Architectural Intent:</strong> ${decisionPath}
        </div>
        ${heuristicsHtml ? `<div class="checkpoint-heuristics">${heuristicsHtml}</div>` : ''}
        <div class="checkpoint-meta-footer">
          <span>❄️ Model reloaded with ${coldEmbeddingsCount || distillationSteps} Cold LoRA 1280-dim embedding(s) on branch "<code>${branch}</code>" (${distillationSteps} LoRA steps)</span>
          <span class="checkpoint-prune-pill">🧹 Cleared ${priorMsgCount} prior turns & hot memory</span>
        </div>
      </div>
    </div>
    <div class="checkpoint-line"></div>
  `;

  messagesContainer.appendChild(divider);
  messagesContainer.scrollTop = messagesContainer.scrollHeight;
}

// Update header checkpoint status badge
function updateCheckpointPill() {
  if (!checkpointStatusPill || !checkpointStatusText) return;

  if (activeCheckpoint) {
    checkpointStatusPill.classList.remove('hidden');
    const stepLabel = turnsSinceCheckpoint === 1 ? '1 step' : `${turnsSinceCheckpoint} steps`;
    const shortId = (activeCheckpoint.id || 'compact').slice(-8);
    checkpointStatusText.textContent = `Checkpoint ...${shortId} (${stepLabel})`;
    checkpointStatusPill.title = `Context Checkpoint: ${activeCheckpoint.milestone || activeCheckpoint.id} (${turnsSinceCheckpoint} subsequent turn(s) active in LLM window)`;
  } else {
    checkpointStatusPill.classList.add('hidden');
  }
}

// Create and apply a context checkpoint: seals prior turns and only feeds future turns
function applyContextCheckpoint(checkpointData) {
  if (!checkpointData) return;

  const priorMsgCount = conversationHistory.length;
  activeCheckpoint = checkpointData.checkpoint || checkpointData;
  turnsSinceCheckpoint = 0;

  const cpId = activeCheckpoint.id || checkpointData.compactionId || `compact_${Date.now()}`;
  const milestone = activeCheckpoint.milestone || checkpointData.summary?.milestone || 'Context milestone checkpoint';
  const decisionPath = activeCheckpoint.decisionPath || checkpointData.summary?.decisionPath || 'Reasoning distilled into cold weights';
  const heuristics = activeCheckpoint.heuristics || checkpointData.summary?.heuristics || [];
  const branch = activeCheckpoint.branch || checkpointData.summary?.branch || 'general_heuristics';
  const distillationSteps = activeCheckpoint.distillationSteps || checkpointData.distillation?.steps || 0;
  const coldEmbeddingsCount = activeCheckpoint.coldEmbeddingsCount || checkpointData.distillation?.coldEmbeddingsCount || distillationSteps;

  // 1. Create distilled Cold LoRA Adapter seed message
  const anchorContent = `❄️ [Context Checkpoint: ${cpId} — Cold LoRA Adapter Reload]\n` +
    `• Milestone: ${milestone}\n` +
    `• Architectural Intent: ${decisionPath}\n` +
    `• Learned Heuristics: ${heuristics.length > 0 ? heuristics.join('; ') : 'Workspace safety and atomic diffs preserved'}\n` +
    `• Active Branch: ${branch} (${coldEmbeddingsCount} Cold LoRA 1280-dim embeddings loaded)\n\n` +
    `[All ${priorMsgCount} prior message(s) and hot/warm context cleared. Model reloaded with Cold LoRA Adapter embeddings.]`;

  const checkpointAnchor = {
    role: 'assistant',
    content: anchorContent,
    is_checkpoint: true,
    checkpoint_id: cpId,
    checkpoint_data: activeCheckpoint
  };

  // 2. CLEAR EVERYTHING: Wipe conversation history & UI chat log, keeping strictly the Cold LoRA Adapter seed
  conversationHistory = [checkpointAnchor];
  messagesContainer.innerHTML = '';

  // 3. Update header status pill
  updateCheckpointPill();

  // 4. Render sleek Cold LoRA Reload Card in chat
  renderCheckpointCard({
    id: cpId,
    milestone,
    decisionPath,
    heuristics,
    branch,
    distillationSteps,
    coldEmbeddingsCount,
    priorMsgCount,
    timestamp: new Date().toLocaleTimeString()
  });
}

// Smart Compaction Trigger
async function triggerSmartCompaction() {
  if (engineStatus) engineStatus.textContent = 'Compacting Context...';
  try {
    const res = await fetch('/api/memory/compact', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        milestone: 'Workspace context snapshot compacted',
        reason: 'Manual compaction and LoRA distillation triggered',
        heuristics: [
          'Preserve surgical diff modifications across turns.',
          'Verify compiler diagnostics before task completion.'
        ]
      })
    });
    const data = await res.json();
    if (data.success) {
      if (engineStatus) engineStatus.textContent = 'Inference Ready';
      await updateTiers();
      await updateStatus();

      // Apply context checkpoint and seal history from this point forward
      applyContextCheckpoint(data);
    }
  } catch (err) {
    alert(`Compaction error: ${err.message}`);
  } finally {
    if (engineStatus) engineStatus.textContent = 'Inference Ready';
  }
}

if (compactTriggerBtn) compactTriggerBtn.addEventListener('click', triggerSmartCompaction);
if (compactBtnFooter) compactBtnFooter.addEventListener('click', triggerSmartCompaction);

// Load Latest Context Checkpoint from server
async function loadLatestCheckpoint() {
  try {
    const res = await fetch('/api/memory/checkpoint');
    if (!res.ok) return;
    const data = await res.json();
    if (data.success && data.checkpoint) {
      activeCheckpoint = data.checkpoint;
      updateCheckpointPill();
    }
  } catch {
    // Non-fatal
  }
}

updateStatus();
loadAvailableModels();
loadBranches();
loadLatestCheckpoint();
updateTiers();
setInterval(() => {
  updateStatus();
  updateTiers();
}, 8000);

// File Attachments Handler
imageUpload.addEventListener('change', handleFileSelection);
folderUpload.addEventListener('change', handleFileSelection);

function handleFileSelection(e) {
  const files = Array.from(e.target.files);
  if (files.length === 0) return;

  files.forEach(file => {
    const fileId = `${Date.now()}-${Math.random().toString(36).substr(2, 9)}`;
    const sizeText = formatBytes(file.size);

    if (file.type.startsWith('image/') || /\.(jpg|jpeg|png|webp|gif|bmp|svg)$/i.test(file.name)) {
      const reader = new FileReader();
      reader.onload = (event) => {
        attachedImages.push({
          id: fileId,
          name: file.name,
          base64: event.target.result,
          size: sizeText
        });
        renderChips();
      };
      reader.readAsDataURL(file);
    } else {
      const reader = new FileReader();
      reader.onload = (event) => {
        attachedDocs.push({
          id: fileId,
          name: file.name,
          path: file.webkitRelativePath || file.name,
          content: event.target.result,
          size: sizeText
        });
        renderChips();
      };
      reader.readAsText(file);
    }
  });

  // Reset file inputs
  e.target.value = '';
}

function renderChips() {
  imagePreviewBar.innerHTML = '';
  const hasAttachments = attachedImages.length > 0 || attachedDocs.length > 0;

  if (!hasAttachments) {
    imagePreviewBar.classList.add('hidden');
    return;
  }

  imagePreviewBar.classList.remove('hidden');

  // Render Document Chips
  attachedDocs.forEach(doc => {
    const chip = document.createElement('div');
    chip.className = 'attachment-chip';
    chip.innerHTML = `
      <span class="chip-icon">📄</span>
      <div class="chip-details">
        <span class="chip-name">${doc.name}</span>
        <span class="chip-size">${doc.size}</span>
      </div>
      <button type="button" class="chip-remove-btn" title="Remove attachment">✕</button>
    `;
    chip.querySelector('.chip-remove-btn').addEventListener('click', () => {
      attachedDocs = attachedDocs.filter(d => d.id !== doc.id);
      renderChips();
    });
    imagePreviewBar.appendChild(chip);
  });

  // Render Image Chips
  attachedImages.forEach(img => {
    const chip = document.createElement('div');
    chip.className = 'attachment-chip';
    chip.innerHTML = `
      <img src="${img.base64}" class="chip-thumbnail" alt="${img.name}">
      <div class="chip-details">
        <span class="chip-name">${img.name}</span>
        <span class="chip-size">${img.size}</span>
      </div>
      <button type="button" class="chip-remove-btn" title="Remove attachment">✕</button>
    `;
    chip.querySelector('.chip-remove-btn').addEventListener('click', () => {
      attachedImages = attachedImages.filter(i => i.id !== img.id);
      renderChips();
    });
    imagePreviewBar.appendChild(chip);
  });
}

function removeAttachments() {
  attachedImages = [];
  attachedDocs = [];
  renderChips();
}

// Display Message in UI
function displayMessage(role, text, toolExecutions = [], reasoning = null, images = [], docNames = []) {
  const bubble = document.createElement('article');
  bubble.className = `message-bubble ${role}`;

  const header = document.createElement('div');
  header.className = 'message-header';
  header.textContent = role === 'user' ? 'You' : (currentActiveModel || 'Assistant');
  bubble.appendChild(header);

  const body = document.createElement('div');
  body.className = 'message-body';

  // Render attached document badges for user turn
  if (docNames && docNames.length > 0) {
    docNames.forEach(docName => {
      const docBadge = document.createElement('div');
      docBadge.className = 'message-doc-badge';
      docBadge.innerHTML = `<span class="badge-icon">📄</span> <span class="badge-text">${docName}</span>`;
      body.appendChild(docBadge);
    });
  }

  // Render Tool Executions if model used native tools
  if (toolExecutions && toolExecutions.length > 0) {
    const toolContainer = document.createElement('div');
    toolContainer.className = 'tool-executions-container';

    toolExecutions.forEach(exec => {
      const card = document.createElement('div');
      card.className = 'tool-execution-card';

      const isError = exec.resultSummary && exec.resultSummary.startsWith('Error');
      const argsStr = typeof exec.arguments === 'object' ? JSON.stringify(exec.arguments) : String(exec.arguments);

      const isSubAgent = exec.name === 'delegate_subagent';
      const isCompaction = exec.name === 'compact_context';
      const badgeIcon = isSubAgent ? '👷' : (isCompaction ? '🧊' : '⚡');
      const badgeClass = isSubAgent ? 'subagent-badge' : (isCompaction ? 'compact-badge' : '');

      let subDetail = '';
      if (isSubAgent && exec.result?.summary) {
        const heurCount = exec.result.injectedHeuristics?.length || 0;
        const selfCorrCount = exec.result.selfCorrectionsTriggered || 0;
        subDetail = `<div style="margin-top: 6px; font-size: 0.8rem; color: #a5b4fc; background: rgba(0,0,0,0.3); padding: 8px; border-radius: 6px;">
          <div style="margin-bottom: 4px; font-size: 0.72rem; color: #818cf8;">
            🧪 Branch: <code>${exec.result.memoryBranch || 'subagent_scratchpad'}</code> • 💉 ${heurCount} Invariant(s) Injected • 🔄 ${selfCorrCount} Self-Correction(s)
          </div>
          <strong>Sub-Agent Report:</strong> ${exec.result.summary.slice(0, 300)}
        </div>`;
      } else if (isCompaction && exec.result?.milestone) {
        subDetail = `<div style="margin-top: 6px; font-size: 0.8rem; color: #a5b4fc; background: rgba(0,0,0,0.3); padding: 8px; border-radius: 6px;">
          <strong>Distilled Milestone:</strong> ${exec.result.milestone} (${exec.result.distillationSteps || 0} LoRA steps)
        </div>`;
      }

      card.innerHTML = `
        <div class="tool-execution-header">
          <span class="tool-name-badge ${badgeClass}">${badgeIcon} ${exec.name}</span>
          <span class="tool-args-preview" title="${argsStr.replace(/"/g, '&quot;')}">${argsStr}</span>
          <span class="tool-status-pill ${isError ? 'error' : ''}">${exec.resultSummary} (${exec.durationMs}ms)</span>
        </div>
        ${subDetail}
      `;
      toolContainer.appendChild(card);
    });

    body.appendChild(toolContainer);
  }

  // Render Thought Process if present
  if (reasoning) {
    const thinkBlock = document.createElement('div');
    thinkBlock.className = 'thinking-block';
    thinkBlock.innerHTML = `
      <div class="thinking-title">💡 Reasoning</div>
      <div>${reasoning}</div>
    `;
    body.appendChild(thinkBlock);
  }

  // Render main text response
  const paragraphs = (text || '').split('\n').filter(p => p.trim());
  if (paragraphs.length === 0 && (!toolExecutions || toolExecutions.length === 0)) {
    const p = document.createElement('p');
    p.textContent = '(Completed action)';
    body.appendChild(p);
  } else {
    paragraphs.forEach(pText => {
      const p = document.createElement('p');
      p.textContent = pText;
      body.appendChild(p);
    });
  }

  // Collect any generated images from tool executions
  const generatedImgs = (toolExecutions || [])
    .filter(e => e.name === 'generate_image' && e.result && e.result.image_url)
    .map(e => e.result.image_url);
  const allImages = [...(images || []), ...generatedImgs];

  // Render attached or generated images
  if (allImages && allImages.length > 0) {
    allImages.forEach(src => {
      const img = document.createElement('img');
      img.src = src;
      img.className = 'message-image';
      img.alt = 'Visual content';
      body.appendChild(img);
    });
  }

  bubble.appendChild(body);
  messagesContainer.appendChild(bubble);
  messagesContainer.scrollTop = messagesContainer.scrollHeight;
}

// Clear Session
clearChatBtn.addEventListener('click', async () => {
  conversationHistory = [];
  activeCheckpoint = null;
  turnsSinceCheckpoint = 0;
  updateCheckpointPill();
  removeAttachments();
  messagesContainer.innerHTML = `
    <div class="system-message">
      <span class="system-icon">✨</span>
      <p>Welcome to Local Agent Sanctuary. The model can inspect your code, search files, make edits, and execute terminal commands natively.</p>
    </div>
  `;
  try {
    await fetch('/api/clear', { method: 'POST' });
  } catch (e) {
    console.error('Failed to clear session:', e);
  }
});

// Chat Submit Flow
chatForm.addEventListener('submit', async (e) => {
  e.preventDefault();

  const text = promptInput.value.trim();
  if (!text && attachedImages.length === 0 && attachedDocs.length === 0) return;

  const imageBase64s = attachedImages.map(img => img.base64);
  const docNames = attachedDocs.map(doc => doc.name);

  // Construct message content
  let promptText = text;
  if (attachedDocs.length > 0) {
    const docsContext = attachedDocs.map(d => `[Attached File: ${d.name}]\n${d.content}`).join('\n\n');
    promptText = promptText ? `${promptText}\n\n${docsContext}` : docsContext;
  }

  let userPayload;
  if (attachedImages.length > 0) {
    const multiContent = [{ type: 'text', text: promptText || 'Please inspect these images.' }];
    attachedImages.forEach(img => {
      multiContent.push({
        type: 'image_url',
        image_url: { url: img.base64 }
      });
    });
    userPayload = { role: 'user', content: multiContent };
  } else {
    userPayload = { role: 'user', content: promptText };
  }

  // Display user message in UI
  displayMessage('user', text, null, null, imageBase64s, docNames);

  conversationHistory.push(userPayload);
  if (activeCheckpoint) turnsSinceCheckpoint++;
  updateCheckpointPill();

  // Clear inputs and attachments
  promptInput.value = '';
  promptInput.style.height = 'auto';
  removeAttachments();

  // Show loading indicator
  const loading = document.createElement('div');
  loading.className = 'message-bubble assistant loading-bubble';
  loading.innerHTML = `
    <div class="loading-dots">
      <span></span>
      <span></span>
      <span></span>
    </div>
  `;
  messagesContainer.appendChild(loading);
  messagesContainer.scrollTop = messagesContainer.scrollHeight;

  const abortController = new AbortController();
  activeChatAbortController = abortController;
  setGeneratingState(true);

  try {
    const response = await fetch('/api/chat', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        messages: conversationHistory
      }),
      signal: abortController.signal
    });

    if (loading.parentNode) messagesContainer.removeChild(loading);
    setGeneratingState(false);
    activeChatAbortController = null;

    if (!response.ok) {
      const errData = await response.json().catch(() => ({}));
      throw new Error(errData.error || `Server returned error ${response.status}`);
    }

    const data = await response.json();
    if (data.success && data.message) {
      const assistantMessage = data.message;
      conversationHistory.push(assistantMessage);
      if (activeCheckpoint) turnsSinceCheckpoint++;
      updateCheckpointPill();

      displayMessage(
        'assistant',
        assistantMessage.content,
        assistantMessage.tool_executions || [],
        assistantMessage.reasoning_content
      );

      // Check if compaction occurred during this assistant turn (e.g. via compact_context tool)
      const hasCompactionTool = assistantMessage.tool_executions && assistantMessage.tool_executions.some(t => t.name === 'compact_context');
      if (assistantMessage.checkpoint || hasCompactionTool) {
        const cpData = assistantMessage.checkpoint || 
          assistantMessage.tool_executions?.find(t => t.name === 'compact_context')?.result?.checkpoint;
        if (cpData) {
          applyContextCheckpoint(cpData);
        }
      }

      if (assistantMessage.can_continue) {
        const continueBar = document.createElement('div');
        continueBar.className = 'continue-action-bar';
        continueBar.style.marginTop = '12px';
        continueBar.innerHTML = `
          <button class="btn btn-primary continue-btn" style="padding: 6px 14px; font-size: 0.85rem; display: inline-flex; align-items: center; gap: 6px; cursor: pointer; border-radius: 6px;">
            <span>▶️</span> Continue Remaining Steps
          </button>
        `;
        const continueBtn = continueBar.querySelector('.continue-btn');
        continueBtn.addEventListener('click', () => {
          continueBtn.disabled = true;
          continueBtn.textContent = 'Continuing...';
          promptInput.value = 'Please continue with the next steps from where you left off.';
          chatForm.dispatchEvent(new Event('submit'));
        });
        const lastMsgBody = messagesContainer.lastElementChild?.querySelector('.message-body');
        if (lastMsgBody) {
          lastMsgBody.appendChild(continueBar);
        }
      }
    } else {
      displayMessage('assistant', `⚠️ Error: Unexpected response format from server.`);
    }
  } catch (err) {
    if (loading.parentNode) messagesContainer.removeChild(loading);
    setGeneratingState(false);
    activeChatAbortController = null;

    if (err.name === 'AbortError') {
      displayMessage('assistant', '⏹️ Generation stopped by user.');
      return;
    }
    console.error('Chat request error:', err);
    displayMessage('assistant', `❌ Error: ${err.message || 'Could not communicate with local model.'}`);
  }
});
