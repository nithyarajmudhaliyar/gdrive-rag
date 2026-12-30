"use strict";

const CHAT_STORAGE_KEY = "gdrive_rag_ui_chat_v1";
const REFUSAL_PREFIX = "I couldn't find relevant information in the synced Google Drive documents.";
const SYNC_POLL_INTERVAL_MS = 1500;

const QUICK_PROMPTS = [
  "What is our refund policy?",
  "What are our company policies on compliance?",
  "How many earned leaves does an intern get?",
  "What is the hotel limit for grade G7 in a Tier 2 city?",
  "What should I do if I lose my laptop?",
  "What does SOP-SEC-014 cover?",
  "What is the annual learning budget?",
  "What are the payment terms with Kaveri Logistics?",
  "When are supplier deliveries?",
  "What is the CEO's salary?",
  "What is our stock option policy?",
];

const MIME_LABELS = {
  "application/pdf": { label: "PDF", cls: "mime-pdf" },
  "application/vnd.google-apps.document": { label: "GDoc", cls: "mime-gdoc" },
  "application/vnd.openxmlformats-officedocument.wordprocessingml.document": {
    label: "DOCX",
    cls: "mime-docx",
  },
  "text/plain": { label: "TXT", cls: "mime-txt" },
};

const state = {
  documents: [],
  selectedFileNames: new Set(),
  selectedMimeType: "",
  topK: 5,
  syncing: false,
  asking: false,
  pollTimerId: null,
  messages: [],
  lastQuery: "",
};

const els = {
  appShell: document.getElementById("appShell"),
  sidebarBackdrop: document.getElementById("sidebarBackdrop"),
  openSidebarBtn: document.getElementById("openSidebarBtn"),
  closeSidebarBtn: document.getElementById("closeSidebarBtn"),

  healthDot: document.getElementById("healthDot"),
  healthStatusText: document.getElementById("healthStatusText"),
  vectorStoreBadge: document.getElementById("vectorStoreBadge"),
  docsIndexedValue: document.getElementById("docsIndexedValue"),
  syncVersionValue: document.getElementById("syncVersionValue"),
  refreshAllBtn: document.getElementById("refreshAllBtn"),

  folderIdInput: document.getElementById("folderIdInput"),
  forceFullSyncCheckbox: document.getElementById("forceFullSyncCheckbox"),
  asyncSyncCheckbox: document.getElementById("asyncSyncCheckbox"),
  syncDriveBtn: document.getElementById("syncDriveBtn"),
  syncBtnSpinner: document.getElementById("syncBtnSpinner"),
  syncBtnLabel: document.getElementById("syncBtnLabel"),
  syncLiveBadge: document.getElementById("syncLiveBadge"),
  syncLiveText: document.getElementById("syncLiveText"),
  syncErrorBanner: document.getElementById("syncErrorBanner"),

  syncReportCard: document.getElementById("syncReportCard"),
  reportStatusBadge: document.getElementById("reportStatusBadge"),
  reportJobId: document.getElementById("reportJobId"),
  reportDuration: document.getElementById("reportDuration"),
  reportAdded: document.getElementById("reportAdded"),
  reportUpdated: document.getElementById("reportUpdated"),
  reportSkipped: document.getElementById("reportSkipped"),
  reportDeleted: document.getElementById("reportDeleted"),
  reportChunks: document.getElementById("reportChunks"),
  reportErrorsDetails: document.getElementById("reportErrorsDetails"),
  reportErrorsSummary: document.getElementById("reportErrorsSummary"),
  reportErrorsList: document.getElementById("reportErrorsList"),

  docsCountPill: document.getElementById("docsCountPill"),
  clearFiltersBtn: document.getElementById("clearFiltersBtn"),
  mimeFilterSelect: document.getElementById("mimeFilterSelect"),
  topKSlider: document.getElementById("topKSlider"),
  topKValue: document.getElementById("topKValue"),
  documentsList: document.getElementById("documentsList"),

  activeFiltersBar: document.getElementById("activeFiltersBar"),
  clearChatBtn: document.getElementById("clearChatBtn"),
  chatScroll: document.getElementById("chatScroll"),
  chatContainer: document.getElementById("chatContainer"),
  promptChips: document.getElementById("promptChips"),
  chatErrorBanner: document.getElementById("chatErrorBanner"),

  composerForm: document.getElementById("composerForm"),
  queryInput: document.getElementById("queryInput"),
  rerunLastBtn: document.getElementById("rerunLastBtn"),
  sendBtn: document.getElementById("sendBtn"),
  sendBtnSpinner: document.getElementById("sendBtnSpinner"),
  sendBtnLabel: document.getElementById("sendBtnLabel"),
};

/* ---------- Safe DOM helpers ---------- */

function createEl(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined && text !== null) node.textContent = String(text);
  return node;
}

function showError(bannerEl, message) {
  bannerEl.textContent = message;
  bannerEl.classList.remove("hidden");
}

function clearError(bannerEl) {
  bannerEl.textContent = "";
  bannerEl.classList.add("hidden");
}

function formatApiError(status, payload, fallbackText) {
  if (payload && typeof payload === "object") {
    if (typeof payload.detail === "string") {
      return `HTTP ${status}: ${payload.detail}`;
    }
    if (Array.isArray(payload.detail)) {
      const parts = payload.detail.map((item) =>
        item && typeof item === "object" && item.msg ? item.msg : String(item)
      );
      return `HTTP ${status}: ${parts.join("; ")}`;
    }
    if (typeof payload.message === "string") {
      return `HTTP ${status}: ${payload.message}`;
    }
  }
  return fallbackText ? `HTTP ${status}: ${fallbackText}` : `HTTP ${status} error`;
}

async function fetchJson(url, options = {}) {
  const response = await fetch(url, options);
  const contentType = response.headers.get("content-type") || "";
  let data = null;
  let text = "";
  if (contentType.includes("application/json")) {
    try {
      data = await response.json();
    } catch {
      data = null;
    }
  } else {
    try {
      text = await response.text();
    } catch {
      text = "";
    }
  }
  return { ok: response.ok, status: response.status, data, text };
}

function formatTimestamp(isoString) {
  if (!isoString) return "—";
  const date = new Date(isoString);
  if (Number.isNaN(date.getTime())) return isoString;
  return date.toLocaleString(undefined, {
    month: "short",
    day: "numeric",
    hour: "2-digit",
    minute: "2-digit",
  });
}

function formatDuration(ms) {
  const num = Number(ms);
  if (!Number.isFinite(num)) return "—";
  if (num >= 1000) return `${(num / 1000).toFixed(2)} s`;
  return `${Math.round(num)} ms`;
}

function mimeBadgeInfo(mimeType) {
  return MIME_LABELS[mimeType] || { label: "FILE", cls: "mime-other" };
}

/* ---------- Safe inline text formatting (textContent + safe DOM nodes only) ---------- */

function appendInlineFormatted(parent, line) {
  // Supports **bold** and `code` strictly using text nodes and safe tags.
  const tokenRegex = /(\*\*[^*]+\*\*|`[^`]+`)/g;
  let lastIndex = 0;
  let match;
  while ((match = tokenRegex.exec(line)) !== null) {
    if (match.index > lastIndex) {
      parent.appendChild(document.createTextNode(line.slice(lastIndex, match.index)));
    }
    const token = match[0];
    if (token.startsWith("**") && token.endsWith("**") && token.length > 4) {
      parent.appendChild(createEl("strong", "", token.slice(2, -2)));
    } else if (token.startsWith("`") && token.endsWith("`") && token.length > 2) {
      parent.appendChild(createEl("code", "", token.slice(1, -1)));
    } else {
      parent.appendChild(document.createTextNode(token));
    }
    lastIndex = match.index + token.length;
  }
  if (lastIndex < line.length) {
    parent.appendChild(document.createTextNode(line.slice(lastIndex)));
  }
}

function renderFormattedAnswer(container, text) {
  container.replaceChildren();
  const lines = String(text || "").replace(/\r\n/g, "\n").split("\n");
  let currentList = null;

  for (const rawLine of lines) {
    const trimmed = rawLine.trim();
    if (!trimmed) {
      currentList = null;
      continue;
    }

    const bulletMatch = /^(?:[-*•])\s+(.+)$/.exec(trimmed);
    if (bulletMatch) {
      if (!currentList) {
        currentList = document.createElement("ul");
        container.appendChild(currentList);
      }
      const li = document.createElement("li");
      appendInlineFormatted(li, bulletMatch[1]);
      currentList.appendChild(li);
      continue;
    }

    currentList = null;
    const p = document.createElement("p");
    appendInlineFormatted(p, trimmed);
    container.appendChild(p);
  }

  if (!container.childNodes.length) {
    container.appendChild(createEl("p", "", ""));
  }
}

/* ---------- localStorage persistence ---------- */

function loadChatHistory() {
  try {
    const raw = window.localStorage.getItem(CHAT_STORAGE_KEY);
    if (!raw) return;
    const parsed = JSON.parse(raw);
    if (parsed && Array.isArray(parsed.messages)) {
      state.messages = parsed.messages;
      state.lastQuery = typeof parsed.lastQuery === "string" ? parsed.lastQuery : "";
    }
  } catch {
    state.messages = [];
    state.lastQuery = "";
  }
}

function saveChatHistory() {
  try {
    window.localStorage.setItem(
      CHAT_STORAGE_KEY,
      JSON.stringify({
        messages: state.messages.slice(-100),
        lastQuery: state.lastQuery,
      })
    );
  } catch {
    // Ignore storage quota or private-mode restrictions.
  }
}

/* ---------- Health & Documents ---------- */

async function loadHealth() {
  try {
    const { ok, data } = await fetchJson("/health");
    if (!ok || !data) {
      els.healthDot.className = "status-dot dot-error";
      els.healthStatusText.textContent = "Unreachable";
      return;
    }
    const status = String(data.status || "unknown");
    els.healthDot.className =
      status === "ok"
        ? "status-dot dot-ok"
        : status === "degraded"
          ? "status-dot dot-warn"
          : "status-dot dot-error";
    els.healthStatusText.textContent = status;

    const store = String(data.vector_store || "—");
    els.vectorStoreBadge.textContent = store;
    els.vectorStoreBadge.className = "badge badge-store";
    if (store === "opensearch") {
      els.vectorStoreBadge.classList.add("badge-opensearch");
    } else if (store === "faiss") {
      els.vectorStoreBadge.classList.add("badge-faiss");
    }

    els.docsIndexedValue.textContent = String(data.documents_indexed ?? 0);
    els.syncVersionValue.textContent = `v${data.sync_version ?? 0}`;
  } catch {
    els.healthDot.className = "status-dot dot-error";
    els.healthStatusText.textContent = "Offline";
  }
}

async function loadDocuments() {
  try {
    const { ok, data, status, text } = await fetchJson("/documents");
    if (!ok || !data) {
      els.documentsList.replaceChildren(
        createEl("div", "empty-docs", formatApiError(status, data, text || "Failed to load documents"))
      );
      return;
    }
    state.documents = Array.isArray(data.documents) ? data.documents : [];
    const existingNames = new Set(state.documents.map((d) => d.file_name));
    for (const selected of Array.from(state.selectedFileNames)) {
      if (!existingNames.has(selected)) {
        state.selectedFileNames.delete(selected);
      }
    }
    renderDocuments();
    renderActiveFilters();
  } catch {
    els.documentsList.replaceChildren(
      createEl("div", "empty-docs", "Network error while loading documents.")
    );
  }
}

function renderDocuments() {
  els.docsCountPill.textContent = String(state.documents.length);
  if (!state.documents.length) {
    els.documentsList.replaceChildren(
      createEl("div", "empty-docs", "No documents synced yet. Click Sync Drive to ingest.")
    );
    return;
  }

  const fragment = document.createDocumentFragment();
  for (const doc of state.documents) {
    const label = createEl("label", "doc-item");
    if (state.selectedFileNames.has(doc.file_name)) {
      label.classList.add("selected");
    }
    label.setAttribute("role", "listitem");

    const checkbox = document.createElement("input");
    checkbox.type = "checkbox";
    checkbox.checked = state.selectedFileNames.has(doc.file_name);
    checkbox.addEventListener("change", () => {
      if (checkbox.checked) {
        state.selectedFileNames.add(doc.file_name);
        label.classList.add("selected");
      } else {
        state.selectedFileNames.delete(doc.file_name);
        label.classList.remove("selected");
      }
      renderActiveFilters();
    });

    const body = createEl("div", "doc-body");
    const nameRow = createEl("div", "doc-name-row");
    const nameEl = createEl("span", "doc-name", doc.file_name);
    nameEl.title = doc.file_name;

    const mimeInfo = mimeBadgeInfo(doc.mime_type);
    const mimeEl = createEl("span", `mime-badge ${mimeInfo.cls}`, mimeInfo.label);
    mimeEl.title = doc.mime_type || "";
    nameRow.append(nameEl, mimeEl);

    const metaRow = createEl("div", "doc-meta-row");
    const chunks = Number(doc.chunk_count ?? 0);
    metaRow.append(
      createEl("span", "mono", `${chunks} ${chunks === 1 ? "chunk" : "chunks"}`),
      createEl("span", "", formatTimestamp(doc.modified_time))
    );

    body.append(nameRow, metaRow);
    label.append(checkbox, body);
    fragment.appendChild(label);
  }
  els.documentsList.replaceChildren(fragment);
}

/* ---------- Active Filters ---------- */

function buildAskFilters() {
  const filters = {};
  if (state.selectedFileNames.size > 0) {
    filters.file_name = Array.from(state.selectedFileNames);
  }
  if (state.selectedMimeType) {
    filters.mime_type = state.selectedMimeType;
  }
  return Object.keys(filters).length > 0 ? filters : undefined;
}

function renderActiveFilters() {
  els.activeFiltersBar.replaceChildren();

  for (const name of state.selectedFileNames) {
    const chip = createEl("span", "filter-chip");
    chip.appendChild(createEl("span", "mono", `file: ${name}`));
    const closeBtn = createEl("button", "filter-chip-close", "×");
    closeBtn.type = "button";
    closeBtn.title = `Remove filter for ${name}`;
    closeBtn.addEventListener("click", () => {
      state.selectedFileNames.delete(name);
      renderDocuments();
      renderActiveFilters();
    });
    chip.appendChild(closeBtn);
    els.activeFiltersBar.appendChild(chip);
  }

  if (state.selectedMimeType) {
    const info = mimeBadgeInfo(state.selectedMimeType);
    const chip = createEl("span", "filter-chip");
    chip.appendChild(createEl("span", "", `type: ${info.label}`));
    const closeBtn = createEl("button", "filter-chip-close", "×");
    closeBtn.type = "button";
    closeBtn.title = "Remove MIME type filter";
    closeBtn.addEventListener("click", () => {
      state.selectedMimeType = "";
      els.mimeFilterSelect.value = "";
      renderActiveFilters();
    });
    chip.appendChild(closeBtn);
    els.activeFiltersBar.appendChild(chip);
  }

  if (state.topK !== 5) {
    const chip = createEl("span", "filter-chip");
    chip.appendChild(createEl("span", "mono", `top_k: ${state.topK}`));
    els.activeFiltersBar.appendChild(chip);
  }
}

function clearFilters() {
  state.selectedFileNames.clear();
  state.selectedMimeType = "";
  state.topK = 5;
  els.mimeFilterSelect.value = "";
  els.topKSlider.value = "5";
  els.topKValue.textContent = "5";
  renderDocuments();
  renderActiveFilters();
}

/* ---------- Sync Drive Controls ---------- */

function setSyncingState(active, labelText = "Syncing…") {
  state.syncing = active;
  els.syncDriveBtn.disabled = active;
  els.syncBtnSpinner.classList.toggle("hidden", !active);
  els.syncBtnLabel.textContent = active ? labelText : "Sync Drive";
  els.syncLiveBadge.classList.toggle("hidden", !active);
  els.syncLiveText.textContent = labelText;
}

function clearPollTimer() {
  if (state.pollTimerId !== null) {
    window.clearTimeout(state.pollTimerId);
    state.pollTimerId = null;
  }
}

function renderSyncReport(report) {
  els.syncReportCard.classList.remove("hidden");

  const statusStr = String(report.status || "queued");
  els.reportStatusBadge.textContent = statusStr;
  els.reportStatusBadge.className = `badge badge-${statusStr}`;

  const jobId = String(report.job_id || "—");
  els.reportJobId.textContent = `job: ${jobId.slice(0, 10)}`;
  els.reportJobId.title = jobId;
  els.reportDuration.textContent = formatDuration(report.duration_ms);

  els.reportAdded.textContent = String(report.added ?? 0);
  els.reportUpdated.textContent = String(report.updated ?? 0);
  els.reportSkipped.textContent = String(report.skipped ?? 0);
  els.reportDeleted.textContent = String(report.deleted ?? 0);
  els.reportChunks.textContent = String(report.chunks_indexed ?? 0);

  const errors = Array.isArray(report.errors) ? report.errors : [];
  if (errors.length > 0) {
    els.reportErrorsDetails.classList.remove("hidden");
    els.reportErrorsSummary.textContent = `Errors (${errors.length})`;
    const frag = document.createDocumentFragment();
    for (const err of errors) {
      const li = createEl("li", "error-item");
      const fileLabel = err.file_name || err.doc_id || "Sync task";
      const stage = err.stage ? ` [${err.stage}]` : "";
      li.appendChild(createEl("div", "error-item-title", `${fileLabel}${stage}`));
      li.appendChild(createEl("div", "", err.error || "Unknown error"));
      frag.appendChild(li);
    }
    els.reportErrorsList.replaceChildren(frag);
  } else {
    els.reportErrorsDetails.classList.add("hidden");
    els.reportErrorsDetails.open = false;
    els.reportErrorsList.replaceChildren();
  }
}

async function pollSyncStatus(jobId) {
  try {
    const { ok, status, data, text } = await fetchJson(
      `/sync-status/${encodeURIComponent(jobId)}`
    );
    if (!ok || !data) {
      setSyncingState(false);
      showError(els.syncErrorBanner, formatApiError(status, data, text));
      return;
    }

    renderSyncReport(data);

    if (data.status === "completed" || data.status === "failed") {
      setSyncingState(false);
      await Promise.all([loadHealth(), loadDocuments()]);
      return;
    }

    setSyncingState(true, `Syncing (${data.status})…`);
    state.pollTimerId = window.setTimeout(() => {
      pollSyncStatus(jobId);
    }, SYNC_POLL_INTERVAL_MS);
  } catch {
    setSyncingState(false);
    showError(els.syncErrorBanner, "Network error while polling /sync-status.");
  }
}

async function handleSyncDrive() {
  if (state.syncing) return;
  clearPollTimer();
  clearError(els.syncErrorBanner);

  const folderOverride = els.folderIdInput.value.trim();
  const waitMode = !els.asyncSyncCheckbox.checked;
  const payload = {
    folder_id: folderOverride || null,
    force_full_sync: Boolean(els.forceFullSyncCheckbox.checked),
    wait: waitMode,
  };

  setSyncingState(true, waitMode ? "Syncing (waiting)…" : "Starting…");

  try {
    const { ok, status, data, text } = await fetchJson("/sync-drive", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });

    if (!ok) {
      setSyncingState(false);
      showError(els.syncErrorBanner, formatApiError(status, data, text));
      return;
    }

    if (waitMode) {
      if (data) renderSyncReport(data);
      setSyncingState(false);
      await Promise.all([loadHealth(), loadDocuments()]);
      return;
    }

    if (data && data.job_id) {
      renderSyncReport({
        job_id: data.job_id,
        status: data.status || "queued",
        added: 0,
        updated: 0,
        skipped: 0,
        deleted: 0,
        chunks_indexed: 0,
        duration_ms: 0,
        errors: [],
      });
      setSyncingState(true, "Syncing (queued)…");
      state.pollTimerId = window.setTimeout(() => {
        pollSyncStatus(data.job_id);
      }, SYNC_POLL_INTERVAL_MS);
    } else {
      setSyncingState(false);
      showError(els.syncErrorBanner, "Unexpected response from /sync-drive (missing job_id).");
    }
  } catch {
    setSyncingState(false);
    showError(els.syncErrorBanner, "Network error while triggering /sync-drive.");
  }
}

/* ---------- Chat Rendering ---------- */

function isRefusalResponse(msg) {
  const sources = Array.isArray(msg.sources) ? msg.sources : [];
  if (sources.length === 0) return true;
  return String(msg.answer || "").trim().startsWith(REFUSAL_PREFIX);
}

function buildEmptyState() {
  const box = createEl("div", "empty-state");
  const iconWrap = createEl("div", "empty-state-icon");
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("viewBox", "0 0 24 24");
  svg.setAttribute("width", "22");
  svg.setAttribute("height", "22");
  svg.setAttribute("fill", "none");
  svg.setAttribute("stroke", "currentColor");
  svg.setAttribute("stroke-width", "1.8");
  svg.setAttribute("stroke-linecap", "round");
  svg.setAttribute("stroke-linejoin", "round");
  const path1 = document.createElementNS("http://www.w3.org/2000/svg", "path");
  path1.setAttribute("d", "M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z");
  svg.appendChild(path1);
  iconWrap.appendChild(svg);

  box.append(
    iconWrap,
    createEl("h2", "", "Chat over your Google Drive"),
    createEl(
      "p",
      "",
      "Sync your Drive folder from the left inspector, apply optional metadata filters, and test hybrid RAG answers, citations, cache hits, and strict refusals."
    )
  );
  return box;
}

function buildUserMessageEl(msg) {
  const row = createEl("div", "msg-row msg-row-user");
  const wrapper = createEl("div");
  wrapper.appendChild(createEl("div", "user-bubble", msg.text));
  if (msg.timestamp) {
    wrapper.appendChild(createEl("div", "user-meta mono", formatTimestamp(msg.timestamp)));
  }
  row.appendChild(wrapper);
  return row;
}

function buildAssistantMessageEl(msg) {
  const row = createEl("div", "msg-row msg-row-assistant");
  const refusal = isRefusalResponse(msg);
  const card = createEl("article", refusal ? "assistant-card is-refusal" : "assistant-card");

  // Status badges row
  const badgeRow = createEl("div", "assistant-badge-row");
  if (msg.cached) {
    badgeRow.appendChild(createEl("span", "badge badge-cached", "Cached"));
  } else {
    badgeRow.appendChild(createEl("span", "badge badge-live", "Live"));
  }
  if (typeof msg.latencyMs === "number" && Number.isFinite(msg.latencyMs)) {
    badgeRow.appendChild(createEl("span", "badge badge-latency", formatDuration(msg.latencyMs)));
  }
  if (refusal) {
    badgeRow.appendChild(createEl("span", "badge badge-refusal", "Out of Scope / Refusal"));
  }
  card.appendChild(badgeRow);

  // Answer body (safe DOM formatting)
  const answerBody = createEl("div", "answer-body");
  renderFormattedAnswer(answerBody, msg.answer);
  card.appendChild(answerBody);

  // Sources chips
  const sources = Array.isArray(msg.sources) ? msg.sources : [];
  if (sources.length > 0) {
    const sourcesRow = createEl("div", "sources-row");
    sourcesRow.appendChild(createEl("span", "sources-label", "Sources"));
    for (const src of sources) {
      sourcesRow.appendChild(createEl("span", "source-chip", src));
    }
    card.appendChild(sourcesRow);
  }

  // Collapsible Citations
  const citations = Array.isArray(msg.citations) ? msg.citations : [];
  if (citations.length > 0) {
    const details = createEl("details", "collapsible");
    details.appendChild(
      createEl("summary", "collapsible-summary", `Citations (${citations.length})`)
    );

    const list = createEl("div", "citations-list");
    for (const cit of citations) {
      const item = createEl("div", "citation-item");
      const head = createEl("div", "citation-head");

      const title = createEl("div", "citation-title");
      title.appendChild(createEl("span", "", cit.file_name || "document"));
      const locParts = [];
      if (cit.page !== undefined && cit.page !== null) locParts.push(`p.${cit.page}`);
      if (cit.chunk_index !== undefined && cit.chunk_index !== null) {
        locParts.push(`chunk #${cit.chunk_index}`);
      }
      if (locParts.length > 0) {
        title.appendChild(createEl("span", "citation-loc", locParts.join(" · ")));
      }

      const rawScore = Number(cit.score ?? 0);
      const clampedPct = Math.max(0, Math.min(100, rawScore * 100));
      const scoreWrap = createEl("div", "score-wrap");
      const bar = createEl("div", "score-bar");
      const fill = createEl("div", "score-bar-fill");
      fill.style.width = `${clampedPct.toFixed(1)}%`;
      bar.appendChild(fill);
      scoreWrap.append(
        bar,
        createEl("span", "score-num", Number.isFinite(rawScore) ? rawScore.toFixed(4) : "—")
      );

      head.append(title, scoreWrap);
      item.appendChild(head);
      if (cit.excerpt) {
        item.appendChild(createEl("p", "citation-excerpt", cit.excerpt));
      }
      list.appendChild(item);
    }

    details.appendChild(list);
    card.appendChild(details);
  }

  row.appendChild(card);
  return row;
}

function buildTypingEl() {
  const row = createEl("div", "msg-row msg-row-assistant");
  const card = createEl("div", "assistant-card typing-row");
  const dots = createEl("span", "typing-dots");
  dots.append(createEl("span"), createEl("span"), createEl("span"));
  card.append(dots, createEl("span", "", "Searching Google Drive and generating grounded answer…"));
  row.appendChild(card);
  return row;
}

function renderChat() {
  const frag = document.createDocumentFragment();
  if (state.messages.length === 0 && !state.asking) {
    frag.appendChild(buildEmptyState());
  } else {
    for (const msg of state.messages) {
      if (msg.role === "user") {
        frag.appendChild(buildUserMessageEl(msg));
      } else {
        frag.appendChild(buildAssistantMessageEl(msg));
      }
    }
    if (state.asking) {
      frag.appendChild(buildTypingEl());
    }
  }
  els.chatContainer.replaceChildren(frag);
  els.chatScroll.scrollTop = els.chatScroll.scrollHeight;
  updateComposerButtons();
}

/* ---------- Composer & Ask Flow ---------- */

function updateComposerButtons() {
  const hasText = els.queryInput.value.trim().length > 0;
  els.sendBtn.disabled = state.asking || !hasText;
  els.sendBtnSpinner.classList.toggle("hidden", !state.asking);
  els.sendBtnLabel.textContent = state.asking ? "Asking…" : "Send";
  els.rerunLastBtn.disabled = state.asking || !state.lastQuery;

  for (const chip of els.promptChips.querySelectorAll(".prompt-chip")) {
    chip.disabled = state.asking;
  }
}

function autoResizeTextarea() {
  els.queryInput.style.height = "auto";
  const nextHeight = Math.min(els.queryInput.scrollHeight, 160);
  els.queryInput.style.height = `${Math.max(nextHeight, 44)}px`;
}

async function submitQuery(rawQuery) {
  const query = String(rawQuery || "").trim();
  if (!query || state.asking) return;

  clearError(els.chatErrorBanner);
  state.asking = true;
  state.lastQuery = query;
  state.messages.push({
    role: "user",
    text: query,
    timestamp: new Date().toISOString(),
  });
  saveChatHistory();
  renderChat();

  const body = { query, top_k: state.topK };
  const filters = buildAskFilters();
  if (filters) body.filters = filters;

  const startedAt = performance.now();
  try {
    const { ok, status, data, text } = await fetchJson("/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    const latencyMs = performance.now() - startedAt;

    if (!ok || !data) {
      showError(els.chatErrorBanner, formatApiError(status, data, text));
      return;
    }

    state.messages.push({
      role: "assistant",
      answer: String(data.answer || ""),
      sources: Array.isArray(data.sources) ? data.sources : [],
      citations: Array.isArray(data.citations) ? data.citations : [],
      cached: Boolean(data.cached),
      latencyMs,
      timestamp: new Date().toISOString(),
    });
    saveChatHistory();
  } catch {
    showError(els.chatErrorBanner, "Network error while calling POST /ask.");
  } finally {
    state.asking = false;
    renderChat();
  }
}

function renderPromptChips() {
  const frag = document.createDocumentFragment();
  for (const prompt of QUICK_PROMPTS) {
    const chip = createEl("button", "prompt-chip", prompt);
    chip.type = "button";
    chip.addEventListener("click", () => {
      if (state.asking) return;
      els.queryInput.value = "";
      autoResizeTextarea();
      submitQuery(prompt);
    });
    frag.appendChild(chip);
  }
  els.promptChips.replaceChildren(frag);
}

/* ---------- Events & Init ---------- */

function bindEvents() {
  els.refreshAllBtn.addEventListener("click", () => {
    loadHealth();
    loadDocuments();
  });

  els.syncDriveBtn.addEventListener("click", handleSyncDrive);
  els.clearFiltersBtn.addEventListener("click", clearFilters);

  els.mimeFilterSelect.addEventListener("change", () => {
    state.selectedMimeType = els.mimeFilterSelect.value;
    renderActiveFilters();
  });

  els.topKSlider.addEventListener("input", () => {
    state.topK = Number(els.topKSlider.value) || 5;
    els.topKValue.textContent = String(state.topK);
    renderActiveFilters();
  });

  els.clearChatBtn.addEventListener("click", () => {
    clearError(els.chatErrorBanner);
    state.messages = [];
    state.lastQuery = "";
    saveChatHistory();
    renderChat();
  });

  els.queryInput.addEventListener("input", () => {
    autoResizeTextarea();
    updateComposerButtons();
  });

  els.queryInput.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      const text = els.queryInput.value;
      if (text.trim() && !state.asking) {
        els.queryInput.value = "";
        autoResizeTextarea();
        submitQuery(text);
      }
    }
  });

  els.composerForm.addEventListener("submit", (event) => {
    event.preventDefault();
    const text = els.queryInput.value;
    if (text.trim() && !state.asking) {
      els.queryInput.value = "";
      autoResizeTextarea();
      submitQuery(text);
    }
  });

  els.rerunLastBtn.addEventListener("click", () => {
    if (state.lastQuery && !state.asking) {
      submitQuery(state.lastQuery);
    }
  });

  // Mobile sidebar drawer
  const openSidebar = () => els.appShell.classList.add("sidebar-open");
  const closeSidebar = () => els.appShell.classList.remove("sidebar-open");
  els.openSidebarBtn.addEventListener("click", openSidebar);
  els.closeSidebarBtn.addEventListener("click", closeSidebar);
  els.sidebarBackdrop.addEventListener("click", closeSidebar);

  window.addEventListener("beforeunload", clearPollTimer);
}

function init() {
  loadChatHistory();
  renderPromptChips();
  renderActiveFilters();
  renderChat();
  autoResizeTextarea();
  bindEvents();
  loadHealth();
  loadDocuments();
}

init();
