/* MacroTrack AI Web Chat Client */
(() => {
  "use strict";

  // --------------------------------------------------------------------------
  // 1. DOM References & Session State
  // --------------------------------------------------------------------------
  const appShell = document.getElementById("app-shell");
  const sidebar = document.getElementById("sidebar");
  const drawerBackdrop = document.getElementById("drawer-backdrop");
  const drawerCloseBtn = document.getElementById("drawer-close-btn");
  const balancePillBtn = document.getElementById("balance-pill-btn");
  const balancePopover = document.getElementById("balance-popover");
  const popoverDate = document.getElementById("popover-date");
  const mobileMenuBtn = document.getElementById("mobile-menu-btn");
  const themeIcon = document.getElementById("theme-icon");
  const pillIntake = document.getElementById("pill-intake");
  const pillBurned = document.getElementById("pill-burned");
  const pillNet = document.getElementById("pill-net");
  const modeButtons = document.querySelectorAll(".mode-pill");
  const targetDateInput = document.getElementById("target-date");
  const dateTriggerBtn = document.getElementById("date-trigger-btn");
  const dateDisplay = document.getElementById("date-display");
  const datePopover = document.getElementById("date-popover");
  const datePrevMonth = document.getElementById("date-prev-month");
  const dateNextMonth = document.getElementById("date-next-month");
  const dateMonthLabel = document.getElementById("date-month-label");
  const dateGrid = document.getElementById("date-grid");
  const dateTodayBtn = document.getElementById("date-today-btn");
  const modelSelect = document.getElementById("model-select");
  const modelSlotComposer = document.getElementById("model-slot-composer");
  const modelSlotToolbar = document.getElementById("model-slot-toolbar");
  const modelSelectLabel = modelSelect ? document.querySelector('label[for="model-select"]') : null;
  const autoFallbackBtn = document.getElementById("auto-fallback-btn");
  const autoFallbackState = document.getElementById("auto-fallback-state");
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

  const clarifyDialog = document.getElementById("clarify-dialog");
  const clarifyTitle = document.getElementById("clarify-title");
  const clarifyReason = document.getElementById("clarify-reason");
  const clarifyQuestion = document.getElementById("clarify-question");
  const clarifyEstPortion = document.getElementById("clarify-est-portion");
  const clarifyEstKcal = document.getElementById("clarify-est-kcal");
  const clarifyEstProtein = document.getElementById("clarify-est-protein");
  const clarifyEstFats = document.getElementById("clarify-est-fats");
  const clarifyEstCarbs = document.getElementById("clarify-est-carbs");
  const clarifyAcceptBtn = document.getElementById("clarify-accept-btn");
  const clarifyCustomBtn = document.getElementById("clarify-custom-btn");
  const clarifySkipBtn = document.getElementById("clarify-skip-btn");
  const clarifyInputPanel = document.getElementById("clarify-input-panel");
  const clarifyCustomText = document.getElementById("clarify-custom-text");
  const clarifyImageInput = document.getElementById("clarify-image-input");
  const clarifyImageBtn = document.getElementById("clarify-image-btn");
  const clarifyImagePreviewWrap = document.getElementById("clarify-image-preview-wrap");
  const clarifyImageThumb = document.getElementById("clarify-image-thumb");
  const clarifyImageName = document.getElementById("clarify-image-name");
  const clarifyImageRemove = document.getElementById("clarify-image-remove");
  const clarifyCustomCancel = document.getElementById("clarify-custom-cancel");
  const clarifyCustomSubmit = document.getElementById("clarify-custom-submit");

  let selectedMode = "unified";
  let sessionId = createSessionId();
  let pendingFile = null;
  let pendingPreviewUrl = null;
  let busy = false;
  let activeConfirmJobId = null;
  let activeClarifyJob = null;
  let clarifyPendingFile = null;
  let clarifyPreviewUrl = null;
  let autoFallbackEnabled = true;
  let calendarViewDate = new Date();

  function createSessionId() {
    if (window.crypto && typeof window.crypto.randomUUID === "function") {
      return window.crypto.randomUUID();
    }
    return `sess_${Date.now()}`;
  }

  function formatDateString(d) {
    const dd = String(d.getDate()).padStart(2, "0");
    const mm = String(d.getMonth() + 1).padStart(2, "0");
    const yyyy = d.getFullYear();
    return `${dd}-${mm}-${yyyy}`;
  }

  function parseDateString(dateStr) {
    const match = /^(\d{2})-(\d{2})-(\d{4})$/.exec(String(dateStr || "").trim());
    if (!match) return new Date();
    const day = Number(match[1]);
    const month = Number(match[2]) - 1;
    const year = Number(match[3]);
    const dt = new Date(year, month, day);
    return Number.isNaN(dt.getTime()) ? new Date() : dt;
  }

  function setTargetDate(dateStr, shouldRefresh = false) {
    const normalized = String(dateStr || "").trim() || formatDateString(new Date());
    targetDateInput.value = normalized;
    if (dateDisplay) dateDisplay.textContent = normalized;
    if (popoverDate) popoverDate.textContent = normalized;
    calendarViewDate = parseDateString(normalized);
    if (shouldRefresh) refreshState();
  }

  setTargetDate(formatDateString(new Date()), false);

  // --------------------------------------------------------------------------
  // 2. Theme Toggle & Status Helpers
  // --------------------------------------------------------------------------
  const colorMeta = document.querySelector('meta[name="color-scheme"]');

  function updateThemeButtonLabel() {
    const current = colorMeta.content;
    const sysDark = window.matchMedia("(prefers-color-scheme: dark)").matches;
    const effectiveDark = current === "dark" || (current === "light dark" && sysDark);
    themeToggleBtn.title = effectiveDark ? "Switch to light theme" : "Switch to dark theme";
    themeToggleBtn.setAttribute("aria-label", themeToggleBtn.title);
    if (themeIcon) {
      themeIcon.innerHTML = effectiveDark
        ? '<circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M4.93 4.93l1.41 1.41M17.66 17.66l1.41 1.41M2 12h2M20 12h2M6.34 17.66l-1.41 1.41M19.07 4.93l-1.41 1.41"/>'
        : '<path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z"/>';
    }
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

  function isCompactViewport() {
    return window.matchMedia("(max-width: 960px)").matches;
  }

  function setDrawerOpen(open) {
    if (isCompactViewport()) {
      sidebar.classList.toggle("open", open);
      sidebar.setAttribute("aria-hidden", String(!open));
      if (drawerBackdrop) {
        drawerBackdrop.classList.toggle("open", open);
        drawerBackdrop.setAttribute("aria-hidden", String(!open));
      }
      mobileMenuBtn.setAttribute("aria-expanded", String(open));
      return;
    }

    if (appShell) {
      appShell.classList.toggle("sidebar-collapsed", !open);
    }
    sidebar.setAttribute("aria-hidden", String(!open));
    mobileMenuBtn.setAttribute("aria-expanded", String(open));
  }

  function toggleDrawer() {
    if (isCompactViewport()) {
      setDrawerOpen(!sidebar.classList.contains("open"));
      return;
    }
    const isCurrentlyOpen = !appShell || !appShell.classList.contains("sidebar-collapsed");
    setDrawerOpen(!isCurrentlyOpen);
  }

  function setBalancePopoverOpen(open) {
    if (!balancePopover || !balancePillBtn) return;
    if (open && popoverDate) {
      popoverDate.textContent = targetDateInput.value.trim();
    }
    balancePopover.hidden = !open;
    balancePopover.classList.toggle("open", open);
    balancePillBtn.setAttribute("aria-expanded", String(open));
  }

  const mobileModelQuery = window.matchMedia("(max-width: 760px)");

  function syncModelSelectPlacement() {
    if (!modelSelect) return;
    const targetSlot = mobileModelQuery.matches ? modelSlotToolbar : modelSlotComposer;
    if (!targetSlot || modelSelect.parentElement === targetSlot) return;
    if (modelSelectLabel) targetSlot.appendChild(modelSelectLabel);
    targetSlot.appendChild(modelSelect);
  }

  function setAutoFallback(enabled) {
    autoFallbackEnabled = Boolean(enabled);
    if (!autoFallbackBtn) return;
    autoFallbackBtn.setAttribute("aria-checked", String(autoFallbackEnabled));
    autoFallbackBtn.classList.toggle("is-off", !autoFallbackEnabled);
    if (autoFallbackState) {
      autoFallbackState.textContent = autoFallbackEnabled ? "On" : "Off";
    }
  }

  if (autoFallbackBtn) {
    setAutoFallback(true);
    autoFallbackBtn.addEventListener("click", () => {
      setAutoFallback(!autoFallbackEnabled);
    });
  }

  function renderCalendarGrid() {
    if (!dateGrid || !dateMonthLabel) return;
    const year = calendarViewDate.getFullYear();
    const month = calendarViewDate.getMonth();
    const monthNames = [
      "January", "February", "March", "April", "May", "June",
      "July", "August", "September", "October", "November", "December",
    ];
    dateMonthLabel.textContent = `${monthNames[month]} ${year}`;

    const selectedStr = targetDateInput.value.trim();
    const todayStr = formatDateString(new Date());
    const firstOfMonth = new Date(year, month, 1);
    const mondayOffset = (firstOfMonth.getDay() + 6) % 7;
    const startDate = new Date(year, month, 1 - mondayOffset);

    dateGrid.textContent = "";
    for (let i = 0; i < 42; i++) {
      const cellDate = new Date(startDate.getFullYear(), startDate.getMonth(), startDate.getDate() + i);
      const cellStr = formatDateString(cellDate);
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "date-day-btn";
      btn.textContent = String(cellDate.getDate());
      if (cellDate.getMonth() !== month) btn.classList.add("is-outside");
      if (cellStr === todayStr) btn.classList.add("is-today");
      if (cellStr === selectedStr) btn.classList.add("is-selected");
      btn.setAttribute("aria-label", cellStr);
      btn.addEventListener("click", () => {
        setTargetDate(cellStr, true);
        setDatePopoverOpen(false);
      });
      dateGrid.appendChild(btn);
    }
  }

  function positionDatePopover() {
    if (!datePopover || !dateTriggerBtn) return;
    const rect = dateTriggerBtn.getBoundingClientRect();
    const popWidth = Math.min(264, window.innerWidth - 24);
    const left = Math.max(12, Math.min(rect.left, window.innerWidth - popWidth - 12));
    const spaceBelow = window.innerHeight - rect.bottom - 12;
    const estHeight = 286;
    const top = spaceBelow >= estHeight ? rect.bottom + 8 : Math.max(12, rect.top - estHeight - 8);
    datePopover.style.left = `${Math.round(left)}px`;
    datePopover.style.top = `${Math.round(top)}px`;
  }

  function setDatePopoverOpen(open) {
    if (!datePopover || !dateTriggerBtn) return;
    if (open) {
      calendarViewDate = parseDateString(targetDateInput.value);
      renderCalendarGrid();
      datePopover.hidden = false;
      positionDatePopover();
    } else {
      datePopover.hidden = true;
    }
    dateTriggerBtn.setAttribute("aria-expanded", String(open));
  }

  if (dateTriggerBtn) {
    dateTriggerBtn.addEventListener("click", (ev) => {
      ev.stopPropagation();
      setBalancePopoverOpen(false);
      setDatePopoverOpen(Boolean(datePopover && datePopover.hidden));
    });
  }
  if (datePrevMonth) {
    datePrevMonth.addEventListener("click", (ev) => {
      ev.stopPropagation();
      calendarViewDate = new Date(calendarViewDate.getFullYear(), calendarViewDate.getMonth() - 1, 1);
      renderCalendarGrid();
    });
  }
  if (dateNextMonth) {
    dateNextMonth.addEventListener("click", (ev) => {
      ev.stopPropagation();
      calendarViewDate = new Date(calendarViewDate.getFullYear(), calendarViewDate.getMonth() + 1, 1);
      renderCalendarGrid();
    });
  }
  if (dateTodayBtn) {
    dateTodayBtn.addEventListener("click", (ev) => {
      ev.stopPropagation();
      setTargetDate(formatDateString(new Date()), true);
      setDatePopoverOpen(false);
    });
  }

  mobileMenuBtn.addEventListener("click", toggleDrawer);
  if (balancePillBtn) {
    balancePillBtn.addEventListener("click", (ev) => {
      ev.stopPropagation();
      setDatePopoverOpen(false);
      setBalancePopoverOpen(Boolean(balancePopover && balancePopover.hidden));
    });
  }
  document.addEventListener("click", (ev) => {
    if (balancePopover && !balancePopover.hidden) {
      const anchor = balancePillBtn ? balancePillBtn.closest(".balance-anchor") : null;
      if (anchor && !anchor.contains(ev.target)) {
        setBalancePopoverOpen(false);
      }
    }
    if (datePopover && !datePopover.hidden) {
      if (!datePopover.contains(ev.target) && (!dateTriggerBtn || !dateTriggerBtn.contains(ev.target))) {
        setDatePopoverOpen(false);
      }
    }
  });
  if (drawerCloseBtn) drawerCloseBtn.addEventListener("click", () => setDrawerOpen(false));
  if (drawerBackdrop) drawerBackdrop.addEventListener("click", () => setDrawerOpen(false));
  document.addEventListener("keydown", (ev) => {
    if (ev.key !== "Escape") return;
    if (balancePopover && !balancePopover.hidden) {
      setBalancePopoverOpen(false);
    }
    if (datePopover && !datePopover.hidden) {
      setDatePopoverOpen(false);
    }
    if (isCompactViewport() && sidebar.classList.contains("open")) {
      setDrawerOpen(false);
    }
  });
  if (typeof mobileModelQuery.addEventListener === "function") {
    mobileModelQuery.addEventListener("change", syncModelSelectPlacement);
  }

  // --------------------------------------------------------------------------
  // 3. Model Discovery & Daily Balance Telemetry
  // --------------------------------------------------------------------------
  async function loadModels() {
    try {
      const resp = await fetch("/api/models");
      if (!resp.ok) return;
      const data = await resp.json();
      const currentVal = data.default_model || modelSelect.value;
      modelSelect.querySelectorAll("option").forEach((opt) => opt.remove());

      (data.models || []).forEach((model) => {
        const opt = document.createElement("option");
        opt.value = model.id;
        opt.textContent = `${model.label || model.id} (${model.tier || "Endpoint"})`;
        if (model.id === currentVal) {
          opt.selected = true;
        }
        modelSelect.appendChild(opt);
      });
      if (currentVal && Array.from(modelSelect.options).some((o) => o.value === currentVal)) {
        modelSelect.value = currentVal;
      }

      setStatus(data.live_discovery ? "Live" : "Ready");
    } catch (_) {
      setStatus("Offline Mode Ready", true);
    }
  }

  function renderStateSnapshot(snap) {
    if (!snap) return;
    const intake = snap.combined_intake_kcal ?? 0;
    const burned = Math.abs(snap.combined_burned_kcal ?? 0);
    const burnedLabel = burned > 0 ? `-${burned}` : "0";
    const net = snap.combined_net_kcal ?? 0;
    const mealsCount = snap.combined_meals_count ?? 0;
    const workoutsCount = snap.combined_workouts_count ?? 0;
    const hasCalorieActivity =
      intake > 0 || burned > 0 || net !== 0 || mealsCount > 0 || workoutsCount > 0;
    document.getElementById("stat-intake").textContent = intake;
    document.getElementById("stat-burned").textContent = burnedLabel;
    document.getElementById("stat-net").textContent = net;
    if (pillIntake) pillIntake.textContent = String(intake);
    if (pillBurned) pillBurned.textContent = burnedLabel;
    if (pillNet) pillNet.textContent = hasCalorieActivity ? `${net} kcal` : "0";
    if (popoverDate) popoverDate.textContent = targetDateInput.value.trim();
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
      .replace(/`([^`\n]+)`/g, "<code>$1</code>")
      .replace(/\*\*([^*\n]+)\*\*/g, "<strong>$1</strong>");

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

    const rawAnswer = String(data.answer || "No response.");
    const hasQuestionCue = Boolean(data.needs_user_attention) || /\?/.test(rawAnswer);
    if (hasQuestionCue && data.status !== "ERROR") {
      const attnSpan = document.createElement("span");
      attnSpan.className = "badge attention";
      attnSpan.textContent = "Action Needed";
      badges.appendChild(attnSpan);
    }

    const textDiv = document.createElement("div");
    textDiv.className = "assistant-text";
    let questionCalloutEl = null;

    if (hasQuestionCue && data.status !== "ERROR") {
      const blocks = rawAnswer.split(/\n{2,}/).filter((b) => b.trim() !== "");
      let splitIdx = -1;
      for (let i = 0; i < blocks.length; i++) {
        if (/\?/.test(blocks[i]) || (/:\s*$/.test(blocks[i].trim()) && i + 1 < blocks.length && /\?/.test(blocks.slice(i).join("\n\n")))) {
          splitIdx = i;
          break;
        }
      }
      if (splitIdx > 0) {
        textDiv.innerHTML = formatAnswerHtml(blocks.slice(0, splitIdx).join("\n\n"));
        questionCalloutEl = buildQuestionCallout(blocks.slice(splitIdx).join("\n\n"));
      } else {
        textDiv.style.display = "none";
        questionCalloutEl = buildQuestionCallout(rawAnswer);
      }
    } else {
      textDiv.innerHTML = formatAnswerHtml(rawAnswer);
    }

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
    if (textDiv.style.display !== "none") {
      body.appendChild(textDiv);
    }
    if (questionCalloutEl) {
      body.appendChild(questionCalloutEl);
    }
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

  function buildQuestionCallout(questionMarkdown) {
    const callout = document.createElement("div");
    callout.className = "question-callout";
    const head = document.createElement("div");
    head.className = "question-callout-head";
    head.innerHTML =
      '<svg viewBox="0 0 24 24" width="13" height="13" fill="none" stroke="currentColor" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="12" cy="12" r="10"/><path d="M9.09 9a3 3 0 0 1 5.83 1c0 2-3 3-3 3"/><line x1="12" y1="17" x2="12.01" y2="17"/></svg>' +
      "<span>Agent Needs Your Input</span>";
    const qBody = document.createElement("div");
    qBody.className = "assistant-text question-callout-body";
    qBody.innerHTML = formatAnswerHtml(questionMarkdown);
    callout.appendChild(head);
    callout.appendChild(qBody);
    return callout;
  }

  function appendErrorResponse(errMessage, placeholderRow = null) {
    appendAssistantResponse(
      {
        mode_used: selectedMode,
        status: "ERROR",
        answer: `Request failed: ${errMessage}\n\nTip: Switch to another available model above or use **Offline Backup Replay** in the sidebar.`,
        steps: 0,
        prompt_tokens: 0,
        completion_tokens: 0,
        latency_s: 0,
      },
      placeholderRow
    );
  }

  // --------------------------------------------------------------------------
  // 7. Confirmation & Unverified-Item Clarification Modal Flows
  // --------------------------------------------------------------------------
  function isModalPending() {
    return Boolean(confirmDialog.open || (clarifyDialog && clarifyDialog.open));
  }

  function handleAgentTurnResponse(resp, data, placeholderRow) {
    if (!resp.ok) {
      setStatus("Request error", true, false);
      appendErrorResponse(data.error || `HTTP ${resp.status}`, placeholderRow);
      return;
    }
    if (data.status === "needs_confirmation") {
      setStatus("Waiting for confirmation", true, false);
      showConfirmationModal(data.job_id, data.confirmation, placeholderRow);
      return;
    }
    if (data.status === "needs_clarification") {
      setStatus("Needs your decision", true, false);
      showClarificationModal(data.job_id, data.clarification, placeholderRow);
      return;
    }
    setStatus("Ready");
    appendAssistantResponse(data, placeholderRow);
  }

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
    setStatus("Working...", false, true);

    try {
      const resp = await fetch("/api/confirm", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ job_id: jobId, approved }),
      });
      const data = await resp.json();
      handleAgentTurnResponse(resp, data, placeholderRow);
    } catch (err) {
      setStatus("Request error", true, false);
      appendErrorResponse(err.message, placeholderRow);
    } finally {
      if (!isModalPending()) {
        busy = false;
        sendBtn.disabled = false;
        if (statusPill.classList.contains("is-busy")) setStatus("Ready");
      }
    }
  }

  confirmDenyBtn.addEventListener("click", () => resolveConfirmation(false));
  confirmApproveBtn.addEventListener("click", () => resolveConfirmation(true));
  confirmDialog.addEventListener("cancel", (ev) => {
    ev.preventDefault();
    resolveConfirmation(false);
  });

  function clearClarifyAttachment() {
    clarifyPendingFile = null;
    if (clarifyPreviewUrl) {
      URL.revokeObjectURL(clarifyPreviewUrl);
      clarifyPreviewUrl = null;
    }
    if (clarifyImageInput) clarifyImageInput.value = "";
    if (clarifyImagePreviewWrap) clarifyImagePreviewWrap.hidden = true;
  }

  function attachClarifyImage(file) {
    if (!file) return;
    clearClarifyAttachment();
    clarifyPendingFile = file;
    clarifyPreviewUrl = URL.createObjectURL(file);
    if (clarifyImageThumb) clarifyImageThumb.src = clarifyPreviewUrl;
    if (clarifyImageName) clarifyImageName.textContent = file.name || "label-photo.png";
    if (clarifyImagePreviewWrap) clarifyImagePreviewWrap.hidden = false;
  }

  function showClarificationModal(jobId, clarification, placeholderRow) {
    if (!clarifyDialog) return;
    activeClarifyJob = { jobId, placeholderRow };
    clearClarifyAttachment();
    if (clarifyCustomText) clarifyCustomText.value = "";
    if (clarifyInputPanel) clarifyInputPanel.hidden = true;

    const itemName = clarification?.item_name || "Unverified item";
    const proposal = clarification?.proposal || {};
    if (clarifyTitle) clarifyTitle.textContent = `Verify "${itemName}"`;
    if (clarifyReason) clarifyReason.textContent = clarification?.reason || "";
    if (clarifyQuestion) clarifyQuestion.textContent = clarification?.question || "";
    if (clarifyEstPortion) clarifyEstPortion.textContent = `~${proposal.amount_g ?? 100} g`;
    if (clarifyEstKcal) clarifyEstKcal.textContent = `${proposal.calories ?? 0}`;
    if (clarifyEstProtein) clarifyEstProtein.textContent = `${proposal.protein ?? 0}g`;
    if (clarifyEstFats) clarifyEstFats.textContent = `${proposal.fats ?? 0}g`;
    if (clarifyEstCarbs) clarifyEstCarbs.textContent = `${proposal.carbs ?? 0}g`;

    clarifyDialog.showModal();
  }

  async function resolveClarification(choice, customText = "", customFile = null) {
    if (!activeClarifyJob) return;
    const { jobId, placeholderRow } = activeClarifyJob;
    activeClarifyJob = null;
    if (clarifyDialog && clarifyDialog.open) clarifyDialog.close();
    setStatus("Working...", false, true);

    try {
      let resp;
      if (choice === "custom_input" && customFile) {
        const fd = new FormData();
        fd.append("job_id", jobId);
        fd.append("choice", choice);
        fd.append("custom_text", customText);
        fd.append("image", customFile);
        resp = await fetch("/api/clarify", { method: "POST", body: fd });
      } else {
        resp = await fetch("/api/clarify", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ job_id: jobId, choice, custom_text: customText }),
        });
      }
      clearClarifyAttachment();
      const data = await resp.json();
      handleAgentTurnResponse(resp, data, placeholderRow);
    } catch (err) {
      clearClarifyAttachment();
      setStatus("Request error", true, false);
      appendErrorResponse(err.message, placeholderRow);
    } finally {
      if (!isModalPending()) {
        busy = false;
        sendBtn.disabled = false;
        if (statusPill.classList.contains("is-busy")) setStatus("Ready");
      }
    }
  }

  if (clarifyAcceptBtn) {
    clarifyAcceptBtn.addEventListener("click", () => resolveClarification("accept_estimate"));
  }
  if (clarifySkipBtn) {
    clarifySkipBtn.addEventListener("click", () => resolveClarification("skip"));
  }
  if (clarifyCustomBtn) {
    clarifyCustomBtn.addEventListener("click", () => {
      if (!clarifyInputPanel) return;
      clarifyInputPanel.hidden = false;
      if (clarifyCustomText) clarifyCustomText.focus();
    });
  }
  if (clarifyCustomCancel) {
    clarifyCustomCancel.addEventListener("click", () => {
      if (clarifyInputPanel) clarifyInputPanel.hidden = true;
    });
  }
  if (clarifyImageBtn && clarifyImageInput) {
    clarifyImageBtn.addEventListener("click", () => clarifyImageInput.click());
    clarifyImageInput.addEventListener("change", () => {
      if (clarifyImageInput.files && clarifyImageInput.files[0]) {
        attachClarifyImage(clarifyImageInput.files[0]);
      }
    });
  }
  if (clarifyImageRemove) {
    clarifyImageRemove.addEventListener("click", clearClarifyAttachment);
  }
  if (clarifyCustomText) {
    clarifyCustomText.addEventListener("paste", (ev) => {
      const items = ev.clipboardData?.items || [];
      for (const item of items) {
        if (item.type.startsWith("image/")) {
          const file = item.getAsFile();
          if (file) {
            attachClarifyImage(file);
            ev.preventDefault();
            return;
          }
        }
      }
    });
  }
  if (clarifyCustomSubmit) {
    clarifyCustomSubmit.addEventListener("click", () => {
      const txt = (clarifyCustomText?.value || "").trim();
      if (!txt && !clarifyPendingFile) {
        if (clarifyCustomText) clarifyCustomText.focus();
        return;
      }
      resolveClarification("custom_input", txt, clarifyPendingFile);
    });
  }
  if (clarifyDialog) {
    clarifyDialog.addEventListener("cancel", (ev) => {
      ev.preventDefault();
      resolveClarification("skip");
    });
  }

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
    if (isCompactViewport()) setDrawerOpen(false);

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
    formData.append("auto_fallback", String(autoFallbackEnabled));
    formData.append("date_str", targetDateInput.value.trim());
    if (fileToSend) {
      formData.append("image", fileToSend);
      clearAttachment();
    }

    const placeholder = appendThinkingPlaceholder();

    try {
      const resp = await fetch("/api/chat", { method: "POST", body: formData });
      const data = await resp.json();
      handleAgentTurnResponse(resp, data, placeholder);
    } catch (err) {
      setStatus("Request error", true, false);
      appendErrorResponse(err.message, placeholder);
    } finally {
      if (!isModalPending()) {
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
    if (isCompactViewport()) setDrawerOpen(false);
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
        const compactDetail = String(detail).replace(/`/g, "").replace(/\s+/g, " ").trim().slice(0, 200);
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
  syncModelSelectPlacement();
  loadModels();
  refreshState();
})();
