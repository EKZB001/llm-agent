/* MacroTrack AI Web Chat Client */
(() => {
  "use strict";

  // --------------------------------------------------------------------------
  // 1. DOM References & Session State
  // --------------------------------------------------------------------------
  const sidebar = document.getElementById("sidebar");
  const mobileMenuBtn = document.getElementById("mobile-menu-btn");
  const modeButtons = document.querySelectorAll(".mode-pill");
  const targetDateInput = document.getElementById("target-date");
  const modelSelect = document.getElementById("model-select");
  const autoFallbackChk = document.getElementById("auto-fallback-chk");
  const statusPill = document.getElementById("status-pill");
  const statusText = document.getElementById("status-text");
  const transcriptWrap = document.getElementById("transcript-wrap");
  const transcriptInner = document.getElementById("transcript-inner");
  const heroSection = document.getElementById("hero");
  const chatForm = document.getElementById("chat-form");
  const promptInput = document.getElementById("prompt-input");
  const sendBtn = document.getElementById("send-btn");
  const attachBtn = document.getElementById("attach-btn");
  const heroUploadBtn = document.getElementById("hero-upload-btn");
  const imageInput = document.getElementById("image-input");
  const attachmentStrip = document.getElementById("attachment-strip");
  const attachmentThumb = document.getElementById("attachment-thumb");
  const attachmentName = document.getElementById("attachment-name");
  const attachmentRemove = document.getElementById("attachment-remove");
  const replayBtn = document.getElementById("replay-btn");
  const newChatBtn = document.getElementById("new-chat-btn");
  const refreshStateBtn = document.getElementById("refresh-state-btn");
  const themeToggleBtn = document.getElementById("theme-toggle-btn");

  const confirmDialog = document.getElementById("confirm-dialog");
  const confirmDesc = document.getElementById("confirm-desc");
  const confirmArgs = document.getElementById("confirm-args");
  const confirmDenyBtn = document.getElementById("confirm-deny-btn");
  const confirmApproveBtn = document.getElementById("confirm-approve-btn");

  let selectedMode = "unified";
  let sessionId = createSessionId();
  let pendingFile = null;
  let pendingPreviewUrl = null;
  let busy = false;
  let activeConfirmJobId = null;

  function createSessionId() {
    if (window.crypto && typeof window.crypto.randomUUID === "function") {
      return window.crypto.randomUUID();
    }
    return `sess_${Date.now()}`;
  }

  function todayDateString() {
    const d = new Date();
    const dd = String(d.getDate()).padStart(2, "0");
    const mm = String(d.getMonth() + 1).padStart(2, "0");
    const yyyy = d.getFullYear();
    return `${dd}-${mm}-${yyyy}`;
  }

  targetDateInput.value = todayDateString();

  // --------------------------------------------------------------------------
  // 2. Theme Toggle & Status Helpers
  // --------------------------------------------------------------------------
  const colorMeta = document.querySelector('meta[name="color-scheme"]');

  function updateThemeButtonLabel() {
    const current = colorMeta.content;
    const sysDark = window.matchMedia("(prefers-color-scheme: dark)").matches;
    const effectiveDark = current === "dark" || (current === "light dark" && sysDark);
    themeToggleBtn.textContent = effectiveDark ? "Light" : "Dark";
  }

  themeToggleBtn.addEventListener("click", () => {
    const sysDark = window.matchMedia("(prefers-color-scheme: dark)").matches;
    const currentlyDark =
      colorMeta.content === "dark" || (colorMeta.content === "light dark" && sysDark);
    const target = currentlyDark ? "light" : "dark";
    const systemMatchesTarget =
      (target === "dark" && sysDark) || (target === "light" && !sysDark);

    try {
      if (systemMatchesTarget) {
        localStorage.removeItem("macrotrack-color-scheme");
        colorMeta.content = "light dark";
      } else {
        localStorage.setItem("macrotrack-color-scheme", target);
        colorMeta.content = target;
      }
    } catch (_) {
      colorMeta.content = target;
    }
    updateThemeButtonLabel();
  });

  function setStatus(label, warning = false, isBusy = false) {
    statusText.textContent = label;
    statusPill.classList.toggle("is-warning", warning);
    statusPill.classList.toggle("is-busy", isBusy);
  }

  function setMode(mode) {
    selectedMode = mode;
    modeButtons.forEach((btn) => {
      btn.setAttribute("aria-pressed", String(btn.dataset.mode === mode));
    });
  }

  modeButtons.forEach((btn) => {
    btn.addEventListener("click", () => setMode(btn.dataset.mode));
  });

  mobileMenuBtn.addEventListener("click", () => {
    sidebar.classList.toggle("open");
  });

  // --------------------------------------------------------------------------
  // 3. Model Discovery & Daily Balance Telemetry
  // --------------------------------------------------------------------------
  async function loadModels() {
    try {
      const resp = await fetch("/api/models");
      if (!resp.ok) return;
      const data = await resp.json();
      const currentVal = data.default_model || modelSelect.value;
      modelSelect.innerHTML = "";

      (data.models || []).forEach((model) => {
        const opt = document.createElement("option");
        opt.value = model.id;
        opt.textContent = `${model.label || model.id} (${model.tier || "Gemini"})`;
        if (model.id === currentVal) {
          opt.selected = true;
        }
        modelSelect.appendChild(opt);
      });

      setStatus(data.live_discovery ? "Live API Connected" : "Ready (Curated Models)");
    } catch (_) {
      setStatus("Offline Mode Ready", true);
    }
  }

  function renderStateSnapshot(snap) {
    if (!snap) return;
    document.getElementById("stat-intake").textContent = snap.combined_intake_kcal ?? 0;
    document.getElementById("stat-burned").textContent = snap.combined_burned_kcal ?? 0;
    document.getElementById("stat-net").textContent = snap.combined_net_kcal ?? 0;
    const macrosEl = document.getElementById("stat-macros");
    macrosEl.textContent = "";
    const macrosSpan = document.createElement("span");
    macrosSpan.textContent = `P: ${snap.combined_protein_g ?? 0}g · C: ${snap.combined_carbs_g ?? 0}g · F: ${snap.combined_fats_g ?? 0}g`;
    const countsSpan = document.createElement("span");
    countsSpan.textContent = `${snap.combined_meals_count ?? 0}m · ${snap.combined_workouts_count ?? 0}w`;
    macrosEl.appendChild(macrosSpan);
    macrosEl.appendChild(countsSpan);
  }

  async function refreshState() {
    const targetDate = targetDateInput.value.trim();
    try {
      const resp = await fetch(`/api/state?date_str=${encodeURIComponent(targetDate)}`);
      if (resp.ok) {
        renderStateSnapshot(await resp.json());
      }
    } catch (_) {
      // Non-fatal UI refresh failure
    }
  }

  refreshStateBtn.addEventListener("click", refreshState);
  targetDateInput.addEventListener("change", refreshState);

  // --------------------------------------------------------------------------
  // 4. Image Attachment, Drag-Drop & Clipboard Paste
  // --------------------------------------------------------------------------
  function clearAttachment() {
    pendingFile = null;
    if (pendingPreviewUrl) {
      URL.revokeObjectURL(pendingPreviewUrl);
      pendingPreviewUrl = null;
    }
    imageInput.value = "";
    attachmentStrip.classList.remove("visible");
  }

  function attachImageFile(file) {
    if (!file) return;
    clearAttachment();
    pendingFile = file;
    pendingPreviewUrl = URL.createObjectURL(file);
    attachmentThumb.src = pendingPreviewUrl;
    const sizeKb = Math.max(1, Math.round(file.size / 1024));
    attachmentName.textContent = `${file.name || "pasted-image.png"} (${sizeKb} KB)`;
    attachmentStrip.classList.add("visible");
    promptInput.focus();
  }

  attachBtn.addEventListener("click", () => imageInput.click());
  heroUploadBtn.addEventListener("click", () => imageInput.click());
  attachmentRemove.addEventListener("click", clearAttachment);

  imageInput.addEventListener("change", () => {
    if (imageInput.files && imageInput.files[0]) {
      attachImageFile(imageInput.files[0]);
    }
  });

  promptInput.addEventListener("paste", (ev) => {
    const items = ev.clipboardData?.items || [];
    for (const item of items) {
      if (item.type.startsWith("image/")) {
        const file = item.getAsFile();
        if (file) {
          attachImageFile(file);
          ev.preventDefault();
          return;
        }
      }
    }
  });

  chatForm.addEventListener("dragover", (ev) => {
    ev.preventDefault();
    chatForm.classList.add("drag-active");
  });

  chatForm.addEventListener("dragleave", () => {
    chatForm.classList.remove("drag-active");
  });

  chatForm.addEventListener("drop", (ev) => {
    ev.preventDefault();
    chatForm.classList.remove("drag-active");
    const file = ev.dataTransfer?.files?.[0];
    if (file && file.type.startsWith("image/")) {
      attachImageFile(file);
    }
  });

  // --------------------------------------------------------------------------
  // 5. Safe Markdown & Citation Formatting
  // --------------------------------------------------------------------------
  function escapeHtml(str) {
    return str
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function formatAnswerHtml(text) {
    const escaped = escapeHtml(text || "");
    const withCitations = escaped.replace(
      /\[([a-zA-Z0-9_.\-]+(?:#chunk-\d+|:[a-zA-Z0-9_\-]+))\]/g,
      '<span class="citation-chip">[$1]</span>'
    );
    const withInlineCode = withCitations
      .replace(/`([^`]+)`/g, "<code>$1</code>")
      .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");

    const blocks = withInlineCode.split(/\n{2,}/);
    return blocks
      .map((block) => {
        const lines = block.split("\n").filter((line) => line.trim() !== "");
        if (!lines.length) return "";
        if (lines.length === 1 && /^---+$/.test(lines[0].trim())) {
          return "<hr>";
        }
        if (lines.every((line) => /^#{1,3}\s+/.test(line.trim()))) {
          return lines
            .map((line) => `<strong>${line.trim().replace(/^#{1,3}\s+/, "")}</strong>`)
            .join("<br>");
        }
        if (lines.every((line) => /^[-*]\s+/.test(line.trim()))) {
          const items = lines.map((line) => `<li>${line.trim().slice(2)}</li>`).join("");
          return `<ul>${items}</ul>`;
        }
        if (lines.every((line) => /^\d+\.\s+/.test(line.trim()))) {
          const items = lines
            .map((line) => `<li>${line.trim().replace(/^\d+\.\s+/, "")}</li>`)
            .join("");
          return `<ol>${items}</ol>`;
        }
        const formattedLines = lines.map((line) => {
          const trimmed = line.trim();
          if (/^#{1,3}\s+/.test(trimmed)) {
            return `<strong>${trimmed.replace(/^#{1,3}\s+/, "")}</strong>`;
          }
          if (/^[-*]\s+/.test(trimmed)) {
            return `&bull; ${trimmed.slice(2)}`;
          }
          return line;
        });
        return `<p>${formattedLines.join("<br>")}</p>`;
      })
      .join("");
  }

  // --------------------------------------------------------------------------
  // 6. Transcript Renderers
  // --------------------------------------------------------------------------
  function hideHero() {
    heroSection.style.display = "none";
  }

  function scrollToBottom() {
    transcriptWrap.scrollTop = transcriptWrap.scrollHeight;
  }

  function appendUserMessage(text, imagePreviewSrc) {
    hideHero();
    const row = document.createElement("div");
    row.className = "msg-row user";

    const bubble = document.createElement("div");
    bubble.className = "user-bubble";

    if (imagePreviewSrc) {
      const img = document.createElement("img");
      img.src = imagePreviewSrc;
      img.alt = "Uploaded meal or workout image";
      img.className = "user-img-preview";
      if (imagePreviewSrc.startsWith("blob:")) {
        const revoke = () => URL.revokeObjectURL(imagePreviewSrc);
        img.addEventListener("load", revoke, { once: true });
        img.addEventListener("error", revoke, { once: true });
      }
      bubble.appendChild(img);
    }

    const txtNode = document.createElement("div");
    txtNode.textContent = text;
    bubble.appendChild(txtNode);

    row.appendChild(bubble);
    transcriptInner.appendChild(row);
    scrollToBottom();
  }

  function appendThinkingPlaceholder() {
    hideHero();
    const row = document.createElement("div");
    row.className = "msg-row assistant";
    row.innerHTML = `
      <div class="assistant-card">
        <div class="assistant-avatar" aria-hidden="true">M</div>
        <div class="assistant-body">
          <div class="thinking-dots" role="status">
            <span class="spinner" aria-hidden="true"></span>
            <span>MacroTrack is working in the background</span>
            <span class="pulse-dots" aria-hidden="true"><span></span><span></span><span></span></span>
          </div>
        </div>
      </div>`;
    transcriptInner.appendChild(row);
    scrollToBottom();
    return row;
  }

  function appendAssistantResponse(data, placeholderRow = null) {
    hideHero();
    const row = placeholderRow || document.createElement("div");
    row.className = "msg-row assistant";
    row.innerHTML = "";

    const card = document.createElement("div");
    card.className = "assistant-card";

    const avatar = document.createElement("div");
    avatar.className = "assistant-avatar";
    avatar.setAttribute("aria-hidden", "true");
    avatar.textContent = "M";

    const body = document.createElement("div");
    body.className = "assistant-body";

    const badges = document.createElement("div");
    badges.className = "meta-badges";

    const modeLabels = {
      unified: "Unified Agent",
      chat: "Tools & MCP",
      rag: "LangGraph RAG",
      vision: "Vision Guard",
      offline_replay: "Offline Backup Replay",
    };

    const modeSpan = document.createElement("span");
    modeSpan.className = "badge mode";
    modeSpan.textContent = modeLabels[data.mode_used] || data.mode_used || "Agent";
    badges.appendChild(modeSpan);

    const capLabels = {
      tools: "Tools",
      mcp_fitness: "Fitness MCP",
      rag: "RAG",
      vision: "Vision Guard",
    };
    (data.capabilities_used || []).forEach((cap) => {
      const capSpan = document.createElement("span");
      capSpan.className = "badge";
      capSpan.textContent = capLabels[cap] || cap;
      badges.appendChild(capSpan);
    });

    if (data.model_used) {
      const modelSpan = document.createElement("span");
      modelSpan.className = "badge";
      modelSpan.textContent = data.model_used;
      badges.appendChild(modelSpan);
    }

    if (data.fallback_triggered) {
      const fbSpan = document.createElement("span");
      fbSpan.className = "badge fallback";
      fbSpan.textContent = `Auto-switched from ${data.requested_model}`;
      badges.appendChild(fbSpan);
      setStatus(`Fallback active: ${data.model_used}`, true);
    }

    if ((data.blocked_actions || []).length > 0) {
      const blkSpan = document.createElement("span");
      blkSpan.className = "badge blocked";
      blkSpan.textContent = `${data.blocked_actions.length} policy block(s)`;
      badges.appendChild(blkSpan);
    }

    const textDiv = document.createElement("div");
    textDiv.className = "assistant-text";
    textDiv.innerHTML = formatAnswerHtml(data.answer || "No response.");

    const details = document.createElement("details");
    details.className = "trace-details";

    const summary = document.createElement("summary");
    const totalTokens = (data.prompt_tokens || 0) + (data.completion_tokens || 0);
    summary.textContent =
      `Execution Telemetry · status=${data.status || "COMPLETED"} · ` +
      `steps=${data.steps ?? 1} · tokens=${totalTokens} · ` +
      `latency=${data.latency_s ?? 0}s`;

    const pre = document.createElement("pre");
    pre.className = "trace-pre";
    pre.textContent = JSON.stringify(
      {
        status: data.status,
        capabilities_used: data.capabilities_used || [],
        citations: data.citations || [],
        tool_executions: data.tool_executions || [],
        blocked_actions: data.blocked_actions || [],
        decision_basis: data.decision_basis || undefined,
        cost_usd: data.cost_usd || 0,
      },
      null,
      2
    );

    details.appendChild(summary);
    details.appendChild(pre);

    body.appendChild(badges);
    body.appendChild(textDiv);
    body.appendChild(details);
    card.appendChild(avatar);
    card.appendChild(body);
    row.appendChild(card);

    if (!placeholderRow) {
      transcriptInner.appendChild(row);
    }
    if (data.state_snapshot) {
      renderStateSnapshot(data.state_snapshot);
    }
    scrollToBottom();
  }

  function appendErrorResponse(errMessage, placeholderRow = null) {
    appendAssistantResponse(
      {
        mode_used: selectedMode,
        status: "ERROR",
        answer: `Request failed: ${errMessage}\n\nTip: Switch to another Gemini model above or use **Offline Backup Replay** in the sidebar.`,
        steps: 0,
        prompt_tokens: 0,
        completion_tokens: 0,
        latency_s: 0,
      },
      placeholderRow
    );
  }

  // --------------------------------------------------------------------------
  // 7. Sensitive Action Confirmation Modal Flow
  // --------------------------------------------------------------------------
  function showConfirmationModal(jobId, confirmation, placeholderRow) {
    activeConfirmJobId = { jobId, placeholderRow };
    confirmDesc.textContent = confirmation?.description || "Authorize sensitive operation?";
    const detailsPayload = confirmation?.target_preview || confirmation?.args || {};
    confirmArgs.textContent = JSON.stringify(detailsPayload, null, 2);
    confirmDialog.showModal();
  }

  async function resolveConfirmation(approved) {
    if (!activeConfirmJobId) return;
    const { jobId, placeholderRow } = activeConfirmJobId;
    activeConfirmJobId = null;
    confirmDialog.close();

    try {
      const resp = await fetch("/api/confirm", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ job_id: jobId, approved }),
      });
      const data = await resp.json();
      if (!resp.ok) {
        appendErrorResponse(data.error || "Confirmation failed.", placeholderRow);
        return;
      }
      if (data.status === "needs_confirmation") {
        showConfirmationModal(data.job_id, data.confirmation, placeholderRow);
        return;
      }
      appendAssistantResponse(data, placeholderRow);
    } catch (err) {
      appendErrorResponse(err.message, placeholderRow);
    } finally {
      busy = false;
      sendBtn.disabled = false;
      setStatus("Ready");
    }
  }

  confirmDenyBtn.addEventListener("click", () => resolveConfirmation(false));
  confirmApproveBtn.addEventListener("click", () => resolveConfirmation(true));
  confirmDialog.addEventListener("cancel", (ev) => {
    ev.preventDefault();
    resolveConfirmation(false);
  });

  // --------------------------------------------------------------------------
  // 8. Chat Submission, Presets & Offline Backup Replay
  // --------------------------------------------------------------------------
  async function sendPrompt(explicitText = null, explicitMode = null) {
    if (busy) return;
    const text = (explicitText ?? promptInput.value).trim();
    const fileToSend = explicitText ? null : pendingFile;
    if (!text && !fileToSend) return;

    busy = true;
    sendBtn.disabled = true;
    setStatus("Working...", false, true);
    sidebar.classList.remove("open");

    const previewCopy = fileToSend ? URL.createObjectURL(fileToSend) : null;
    appendUserMessage(text || "Inspect attached nutrition image.", previewCopy);

    if (!explicitText) {
      promptInput.value = "";
      promptInput.style.height = "auto";
    }

    const formData = new FormData();
    formData.append("message", text);
    formData.append("session_id", sessionId);
    formData.append("mode", explicitMode || selectedMode);
    formData.append("model", modelSelect.value);
    formData.append("auto_fallback", String(autoFallbackChk.checked));
    formData.append("date_str", targetDateInput.value.trim());
    if (fileToSend) {
      formData.append("image", fileToSend);
      clearAttachment();
    }

    const placeholder = appendThinkingPlaceholder();

    try {
      const resp = await fetch("/api/chat", { method: "POST", body: formData });
      const data = await resp.json();
      if (!resp.ok) {
        appendErrorResponse(data.error || `HTTP ${resp.status}`, placeholder);
        return;
      }
      if (data.status === "needs_confirmation") {
        setStatus("Waiting for confirmation", true, false);
        showConfirmationModal(data.job_id, data.confirmation, placeholder);
        return;
      }
      setStatus("Ready");
      appendAssistantResponse(data, placeholder);
    } catch (err) {
      setStatus("Request error", true, false);
      appendErrorResponse(err.message, placeholder);
    } finally {
      if (!confirmDialog.open) {
        busy = false;
        sendBtn.disabled = false;
        if (statusPill.classList.contains("is-busy")) {
          setStatus("Ready");
        }
      }
    }
  }

  chatForm.addEventListener("submit", (ev) => {
    ev.preventDefault();
    sendPrompt();
  });

  promptInput.addEventListener("input", () => {
    promptInput.style.height = "auto";
    promptInput.style.height = `${Math.min(promptInput.scrollHeight, 160)}px`;
  });

  promptInput.addEventListener("keydown", (ev) => {
    if (ev.key === "Enter" && !ev.shiftKey) {
      ev.preventDefault();
      sendPrompt();
    }
  });

  document.querySelectorAll(".preset-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const presetPrompt = btn.dataset.prompt;
      const presetMode = btn.dataset.mode || "unified";
      setMode(presetMode);
      sendPrompt(presetPrompt, presetMode);
    });
  });

  replayBtn.addEventListener("click", async () => {
    if (busy) return;
    sidebar.classList.remove("open");
    setStatus("Replaying trace...", false, true);
    appendUserMessage("Run Offline Backup Presentation Demo Replay (saved Stage 5 trace)", null);
    const placeholder = appendThinkingPlaceholder();

    try {
      const resp = await fetch("/api/replay", { method: "POST" });
      const data = await resp.json();
      const summaryLines = (data.events || []).map((evt) => {
        const label = evt.phase || evt.stage || "Stage";
        const status = evt.status || "OK";
        let detail = evt.summary || evt.answer || "";
        if (!detail && evt.final_sandbox_state) {
          const st = evt.final_sandbox_state;
          const costTxt =
            typeof evt.total_cost_usd === "number"
              ? ` · cost=$${evt.total_cost_usd.toFixed(6)}`
              : "";
          const blockedTxt =
            typeof evt.blocked_unsafe_count === "number"
              ? ` · blocked=${evt.blocked_unsafe_count}`
              : "";
          detail = `intake=${st.daily_totals?.calories ?? 0} kcal, burned=${st.total_burned_calories ?? 0} kcal, net=${st.net_calories ?? 0} kcal${costTxt}${blockedTxt}`;
        }
        if (!detail) {
          detail = JSON.stringify(evt.details || {}).slice(0, 120);
        }
        const compactDetail = String(detail).replace(/\s+/g, " ").trim().slice(0, 200);
        return `- **${label}**: status=\`${status}\` | ${compactDetail}`;
      });
      appendAssistantResponse(
        {
          mode_used: "offline_replay",
          model_used: "saved-trace-replay",
          status: data.status,
          answer:
            `Replayed **${data.events_count}** verified checkpoints from \`${data.trace_file}\` without external API calls:\n\n` +
            summaryLines.join("\n"),
          steps: data.events_count,
          prompt_tokens: 0,
          completion_tokens: 0,
          latency_s: 0.01,
          tool_executions: data.events || [],
        },
        placeholder
      );
      setStatus("Offline Replay Complete", true);
    } catch (err) {
      setStatus("Replay error", true);
      appendErrorResponse(err.message, placeholder);
    }
  });

  newChatBtn.addEventListener("click", () => {
    clearAttachment();
    sessionId = createSessionId();
    Array.from(transcriptInner.children).forEach((child) => {
      if (child !== heroSection) child.remove();
    });
    heroSection.style.display = "flex";
    setMode("unified");
    promptInput.focus();
  });

  // Initial hydration
  updateThemeButtonLabel();
  loadModels();
  refreshState();
})();
