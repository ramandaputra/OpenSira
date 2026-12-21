(() => {
  const state = {
    currentView: "chat",
    currentSessionId: null,
    sessions: [],
    models: [],
    abortController: null,
    voiceDialogMode: false,
    isListening: false,
    isSpeaking: false,
    recognition: null,
    currentAudio: null,
  };

  const els = {
    version: document.getElementById("app-version"),
    statusDot: document.getElementById("status-dot"),
    statusText: document.getElementById("status-text"),
    themeToggle: document.getElementById("theme-toggle"),
    sidebar: document.getElementById("sidebar"),
    sidebarToggle: document.getElementById("sidebar-toggle"),
    sidebarBackdrop: document.getElementById("sidebar-backdrop"),
    newChatBtn: document.getElementById("new-chat-btn"),
    sessionList: document.getElementById("session-list"),
    hwSummary: document.getElementById("hw-summary"),
    navTabs: document.querySelectorAll(".nav-tab"),
    views: {
      chat: document.getElementById("view-chat"),
      rag: document.getElementById("view-rag"),
      traces: document.getElementById("view-traces"),
      settings: document.getElementById("view-settings"),
    },
    ragForm: document.getElementById("rag-form"),
    ragTitle: document.getElementById("rag-title"),
    ragCategory: document.getElementById("rag-category"),
    ragTime: document.getElementById("rag-time"),
    ragTags: document.getElementById("rag-tags"),
    ragContent: document.getElementById("rag-content"),
    ragFeedback: document.getElementById("rag-feedback"),
    ragItemsList: document.getElementById("rag-items-list"),
    seedRagBtn: document.getElementById("seed-rag-btn"),
    ragSearchForm: document.getElementById("rag-search-form"),
    ragSearchInput: document.getElementById("rag-search-input"),
    ragSearchResults: document.getElementById("rag-search-results"),
    providerSelect: document.getElementById("provider-select"),
    modelSelect: document.getElementById("model-select"),
    modelSuggestions: document.getElementById("model-suggestions"),
    chatMessages: document.getElementById("chat-messages"),
    chatEmptyState: document.getElementById("chat-empty-state"),
    chatForm: document.getElementById("chat-form"),
    chatInput: document.getElementById("chat-input"),
    sendBtn: document.getElementById("send-btn"),
    stopBtn: document.getElementById("stop-btn"),
    voiceDialogToggle: document.getElementById("voice-dialog-toggle"),
    autoSpeakToggle: document.getElementById("auto-speak-toggle"),
    voiceStatusBar: document.getElementById("voice-status-bar"),
    micBtn: document.getElementById("mic-btn"),
    stopAudioBtn: document.getElementById("stop-audio-btn"),
    tracesContainer: document.getElementById("traces-container"),
    refreshTracesBtn: document.getElementById("refresh-traces-btn"),
    settingsForm: document.getElementById("settings-form"),
    cfgProvider: document.getElementById("cfg-provider"),
    cfgModel: document.getElementById("cfg-model"),
    cfgFallbackProvider: document.getElementById("cfg-fallback-provider"),
    cfgFallbackModel: document.getElementById("cfg-fallback-model"),
    cfgTemperature: document.getElementById("cfg-temperature"),
    cfgMaxSteps: document.getElementById("cfg-max-steps"),
    cfgWorkspace: document.getElementById("cfg-workspace"),
    cfgAllowWrite: document.getElementById("cfg-allow-write"),
    cfgAllowTerminal: document.getElementById("cfg-allow-terminal"),
    cfgAllowWeb: document.getElementById("cfg-allow-web"),
    settingsFeedback: document.getElementById("settings-feedback"),
    apiKeyForm: document.getElementById("api-key-form"),
    cfgGeminiKey: document.getElementById("cfg-gemini-key"),
    apiKeyFeedback: document.getElementById("api-key-feedback"),
    apiKeysList: document.getElementById("api-keys-list"),
    toolsList: document.getElementById("tools-list"),
  };

  function escapeHtml(str) {
    return String(str ?? "")
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;")
      .replaceAll('"', "&quot;");
  }

  // ---- Theme ----
  function applyTheme(theme) {
    document.documentElement.setAttribute("data-theme", theme);
    localStorage.setItem("opensira-theme", theme);
    els.themeToggle.textContent = theme === "dark" ? "Light mode" : "Dark mode";
  }

  function initTheme() {
    const saved = localStorage.getItem("opensira-theme");
    applyTheme(saved === "dark" ? "dark" : "light");
  }

  // ---- Navigation & Mobile Drawer ----
  function switchView(viewName) {
    state.currentView = viewName;
    els.navTabs.forEach((btn) => {
      const active = btn.dataset.view === viewName;
      btn.classList.toggle("is-active", active);
      if (active) btn.setAttribute("aria-current", "page");
      else btn.removeAttribute("aria-current");
    });
    Object.entries(els.views).forEach(([key, section]) => {
      const active = key === viewName;
      section.classList.toggle("is-active", active);
      section.hidden = !active;
    });
    if (viewName === "rag") loadRagItems();
    if (viewName === "traces") loadTraces();
    if (viewName === "settings") {
      loadConfig();
      loadTools();
    }
    closeSidebar();
  }

  function openSidebar() {
    els.sidebar.classList.add("is-open");
    els.sidebarBackdrop.hidden = false;
    els.sidebarToggle.setAttribute("aria-expanded", "true");
  }

  function closeSidebar() {
    els.sidebar.classList.remove("is-open");
    els.sidebarBackdrop.hidden = true;
    els.sidebarToggle.setAttribute("aria-expanded", "false");
  }

  // ---- API Helpers ----
  async function apiJson(url, options = {}) {
    const resp = await fetch(url, {
      headers: { "Content-Type": "application/json", ...(options.headers || {}) },
      ...options,
    });
    if (!resp.ok) {
      let detail = `HTTP ${resp.status}`;
      try {
        const errBody = await resp.json();
        detail = errBody.detail || detail;
      } catch (_) {}
      throw new Error(detail);
    }
    return resp.json();
  }

  // ---- Health, Models, Config, Tools ----
  async function loadHealth() {
    try {
      const data = await apiJson("/api/health");
      els.version.textContent = `v${data.version}`;
      const eng = data.engine;
      els.statusDot.classList.toggle("is-online", Boolean(eng.healthy));
      els.statusDot.classList.toggle("is-offline", !eng.healthy);
      els.statusText.textContent = eng.healthy
        ? `${eng.provider}/${eng.model} online`
        : `${eng.provider}/${eng.model} offline`;
      els.statusText.title = eng.detail || "";

      const hw = data.hardware;
      const gpu = hw.gpu_name ? `, ${hw.gpu_name}` : "";
      els.hwSummary.textContent = `${hw.cpu_cores} cores, ${hw.ram_gb} GB RAM${gpu}`;
    } catch (err) {
      els.statusDot.classList.add("is-offline");
      els.statusText.textContent = "Server unreachable";
      els.hwSummary.textContent = err.message;
    }
  }

  async function loadModels() {
    try {
      const data = await apiJson("/api/models");
      state.models = data.models || [];
      els.providerSelect.value = data.active_provider;
      els.modelSelect.value = data.active_model;
      renderModelSuggestions(data.active_provider);
    } catch (_) {}
  }

  function renderModelSuggestions(provider) {
    els.modelSuggestions.innerHTML = "";
    state.models
      .filter((m) => m.provider === provider)
      .forEach((m) => {
        const opt = document.createElement("option");
        opt.value = m.id;
        opt.label = m.display_name;
        els.modelSuggestions.appendChild(opt);
      });
  }

  async function loadConfig() {
    try {
      const data = await apiJson("/api/config");
      els.cfgProvider.value = data.engine.provider;
      els.cfgModel.value = data.engine.model;
      els.cfgFallbackProvider.value = data.engine.fallback_provider || "";
      els.cfgFallbackModel.value = data.engine.fallback_model || "";
      els.cfgTemperature.value = data.engine.temperature;
      els.cfgMaxSteps.value = data.agent.max_steps;
      els.cfgWorkspace.value = data.agent.workspace_dir;
      els.cfgAllowWrite.checked = Boolean(data.agent.allow_file_write);
      els.cfgAllowTerminal.checked = Boolean(data.agent.allow_terminal);
      els.cfgAllowWeb.checked = Boolean(data.agent.allow_web_search);

      const keys = data.api_keys_configured || {};
      els.apiKeysList.innerHTML = Object.entries(keys)
        .map(
          ([k, ok]) =>
            `<li><strong>${escapeHtml(k)}</strong>: ${ok ? "Configured" : "Not set in .env"}</li>`
        )
        .join("");
    } catch (err) {
      els.settingsFeedback.textContent = `Failed to load config: ${err.message}`;
      els.settingsFeedback.classList.add("is-error");
    }
  }

  async function loadTools() {
    try {
      const data = await apiJson("/api/tools");
      if (!data.tools.length) {
        els.toolsList.innerHTML = "<li>No tools enabled.</li>";
        return;
      }
      els.toolsList.innerHTML = data.tools
        .map(
          (t) =>
            `<li><strong>${escapeHtml(t.name)}</strong> (${escapeHtml(t.category)})<br /><span class="muted-note">${escapeHtml(t.description)}</span></li>`
        )
        .join("");
    } catch (err) {
      els.toolsList.innerHTML = `<li>Failed to load tools: ${escapeHtml(err.message)}</li>`;
    }
  }

  // ---- Sessions ----
  async function loadSessions() {
    try {
      const data = await apiJson("/api/sessions");
      state.sessions = data.sessions || [];
      renderSessions();
    } catch (err) {
      els.sessionList.innerHTML = `<p class="muted-note">Could not load sessions: ${escapeHtml(err.message)}</p>`;
    }
  }

  function renderSessions() {
    if (!state.sessions.length) {
      els.sessionList.innerHTML =
        '<p class="muted-note">No saved chats yet. Send a message to begin.</p>';
      return;
    }
    els.sessionList.innerHTML = "";
    state.sessions.forEach((s) => {
      const row = document.createElement("div");
      row.className = `session-item${s.id === state.currentSessionId ? " is-active" : ""}`;
      row.setAttribute("role", "listitem");

      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "session-title";
      btn.style.border = "none";
      btn.style.background = "transparent";
      btn.style.color = "inherit";
      btn.style.textAlign = "left";
      btn.style.padding = "0";
      btn.textContent = s.title || "Untitled Chat";
      btn.addEventListener("click", () => selectSession(s.id));

      const del = document.createElement("button");
      del.type = "button";
      del.className = "session-delete";
      del.setAttribute("aria-label", `Delete session ${s.title}`);
      del.textContent = "x";
      del.addEventListener("click", async (e) => {
        e.stopPropagation();
        await apiJson(`/api/sessions/${s.id}`, { method: "DELETE" });
        if (state.currentSessionId === s.id) {
          startNewChat();
        }
        await loadSessions();
      });

      row.appendChild(btn);
      row.appendChild(del);
      els.sessionList.appendChild(row);
    });
  }

  async function selectSession(sessionId) {
    try {
      const data = await apiJson(`/api/sessions/${sessionId}`);
      state.currentSessionId = sessionId;
      switchView("chat");
      renderSessions();
      renderMessageList(data.messages || []);
    } catch (err) {
      appendErrorMessage(`Could not load session: ${err.message}`);
    }
  }

  function startNewChat() {
    state.currentSessionId = null;
    renderSessions();
    els.chatMessages.innerHTML = "";
    els.chatMessages.appendChild(els.chatEmptyState);
    els.chatEmptyState.hidden = false;
    switchView("chat");
    els.chatInput.focus();
  }

  function renderMessageList(messages) {
    els.chatMessages.innerHTML = "";
    if (!messages.length) {
      els.chatMessages.appendChild(els.chatEmptyState);
      els.chatEmptyState.hidden = false;
      return;
    }
    els.chatEmptyState.hidden = true;
    messages.forEach((m) => {
      appendMessageCard(m.role, m.content);
    });
    els.chatMessages.scrollTop = els.chatMessages.scrollHeight;
  }

  function appendMessageCard(role, content, meta = "") {
    if (els.chatEmptyState.parentNode === els.chatMessages) {
      els.chatEmptyState.hidden = true;
    }
    const card = document.createElement("article");
    card.className = `msg-card ${role === "user" ? "is-user" : "is-assistant"}`;
    card.innerHTML = `
      <div class="msg-header">
        <span class="msg-role">${role === "user" ? "You" : "OpenSira"}</span>
        <span class="msg-meta">${escapeHtml(meta)}</span>
      </div>
      <div class="msg-body">${escapeHtml(content)}</div>
    `;
    if (role !== "user" && content) {
      const actions = document.createElement("div");
      actions.className = "msg-actions";
      const playBtn = document.createElement("button");
      playBtn.type = "button";
      playBtn.className = "btn btn-secondary btn-sm";
      playBtn.textContent = "Dengarkan";
      playBtn.addEventListener("click", () => speakText(content));
      actions.appendChild(playBtn);
      card.appendChild(actions);
    }
    els.chatMessages.appendChild(card);
    els.chatMessages.scrollTop = els.chatMessages.scrollHeight;
    return card;
  }

  // ---- Voice: STT (Web Speech API) & TTS (Backend Neural TTS + Browser Fallback) ----
  function setVoiceStatus(text, listening = false) {
    if (!text) {
      els.voiceStatusBar.hidden = true;
      els.voiceStatusBar.textContent = "";
      els.voiceStatusBar.classList.remove("is-listening");
      return;
    }
    els.voiceStatusBar.hidden = false;
    els.voiceStatusBar.textContent = text;
    els.voiceStatusBar.classList.toggle("is-listening", listening);
  }

  const VOICE_ID = "id-ID-GadisNeural";

  function currentVoiceLang() {
    return "id-ID";
  }

  function stopSpeaking() {
    if (state.currentAudio) {
      state.currentAudio.pause();
      state.currentAudio.currentTime = 0;
      state.currentAudio = null;
    }
    if ("speechSynthesis" in window) {
      window.speechSynthesis.cancel();
    }
    state.isSpeaking = false;
    els.stopAudioBtn.hidden = true;
    if (!state.isListening) setVoiceStatus("");
  }

  function cleanForBrowserSpeech(text) {
    return String(text || "")
      .replace(/```[\s\S]*?```/g, " kode disingkat ")
      .replace(/[#*_`>|]/g, " ")
      .replace(/https?:\/\/\S+/g, "")
      .replace(/\s+/g, " ")
      .trim();
  }

  async function speakText(text) {
    const clean = cleanForBrowserSpeech(text);
    if (!clean) return;

    stopSpeaking();
    state.isSpeaking = true;
    els.stopAudioBtn.hidden = false;
    setVoiceStatus("OpenSira sedang berbicara...");

    const onDone = () => {
      state.isSpeaking = false;
      els.stopAudioBtn.hidden = true;
      setVoiceStatus("");
      if (state.voiceDialogMode && !els.sendBtn.disabled) {
        startListening();
      }
    };

    try {
      const resp = await fetch("/api/voice/tts", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text: clean, voice: VOICE_ID }),
      });
      if (resp.ok) {
        const blob = await resp.blob();
        const url = URL.createObjectURL(blob);
        const audio = new Audio(url);
        state.currentAudio = audio;
        audio.onended = () => {
          URL.revokeObjectURL(url);
          state.currentAudio = null;
          onDone();
        };
        audio.onerror = () => {
          URL.revokeObjectURL(url);
          state.currentAudio = null;
          speakWithBrowser(clean, onDone);
        };
        await audio.play();
        return;
      }
    } catch (_) {
      // Fallback to browser SpeechSynthesis
    }

    speakWithBrowser(clean, onDone);
  }

  function speakWithBrowser(cleanText, onDone) {
    if (!("speechSynthesis" in window)) {
      onDone();
      return;
    }
    const utter = new SpeechSynthesisUtterance(cleanText);
    utter.lang = currentVoiceLang();
    utter.onend = onDone;
    utter.onerror = onDone;
    window.speechSynthesis.speak(utter);
  }

  function stopListening() {
    if (state.recognition) {
      try {
        state.recognition.stop();
      } catch (_) {}
      state.recognition = null;
    }
    state.isListening = false;
    els.micBtn.classList.remove("btn-voice-active");
    els.micBtn.textContent = "Bicara";
    if (!state.isSpeaking) setVoiceStatus("");
  }

  function startListening() {
    const SpeechRec = window.SpeechRecognition || window.webkitSpeechRecognition;
    if (!SpeechRec) {
      setVoiceStatus("Browser ini belum mendukung SpeechRecognition. Gunakan Chrome atau Edge.");
      return;
    }
    if (state.isListening) {
      stopListening();
      return;
    }

    stopSpeaking();
    const rec = new SpeechRec();
    rec.lang = currentVoiceLang();
    rec.interimResults = true;
    rec.continuous = false;

    let finalTranscript = "";

    rec.onstart = () => {
      state.isListening = true;
      els.micBtn.classList.add("btn-voice-active");
      els.micBtn.textContent = "Berhenti";
      setVoiceStatus(`Mendengarkan (${rec.lang})... silakan berbicara.`, true);
    };

    rec.onresult = (event) => {
      let interim = "";
      for (let i = event.resultIndex; i < event.results.length; i++) {
        const t = event.results[i][0].transcript;
        if (event.results[i].isFinal) finalTranscript += t;
        else interim += t;
      }
      const preview = (finalTranscript + " " + interim).trim();
      els.chatInput.value = preview;
      if (preview) setVoiceStatus(`Terdengar: "${preview}"`, true);
    };

    rec.onerror = (event) => {
      stopListening();
      if (event.error !== "no-speech" && event.error !== "aborted") {
        setVoiceStatus(`Gagal mendengar suara: ${event.error}`);
      }
    };

    rec.onend = () => {
      const spoken = (finalTranscript || els.chatInput.value).trim();
      stopListening();
      if (spoken && !els.sendBtn.disabled) {
        sendMessage(spoken);
      }
    };

    state.recognition = rec;
    rec.start();
  }

  function appendErrorMessage(text) {
    const card = document.createElement("article");
    card.className = "msg-card is-error";
    card.innerHTML = `
      <div class="msg-header"><span class="msg-role">Error</span></div>
      <div class="msg-body">${escapeHtml(text)}</div>
    `;
    els.chatMessages.appendChild(card);
    els.chatMessages.scrollTop = els.chatMessages.scrollHeight;
  }

  // ---- Chat Streaming (SSE) ----
  async function sendMessage(text) {
    const trimmed = text.trim();
    if (!trimmed) return;

    appendMessageCard("user", trimmed);
    els.chatInput.value = "";
    els.sendBtn.disabled = true;
    els.stopBtn.hidden = false;

    const assistantCard = document.createElement("article");
    assistantCard.className = "msg-card is-assistant";
    assistantCard.innerHTML = `
      <div class="msg-header">
        <div>
          <span class="msg-role">OpenSira</span>
          <span class="source-tag" hidden></span>
        </div>
        <span class="msg-meta">Routing query...</span>
      </div>
      <details class="steps-panel" open>
        <summary>Reasoning, RAG context &amp; tool steps</summary>
        <div class="steps-log"></div>
      </details>
      <div class="msg-body"></div>
    `;
    els.chatMessages.appendChild(assistantCard);
    els.chatMessages.scrollTop = els.chatMessages.scrollHeight;

    const metaEl = assistantCard.querySelector(".msg-meta");
    const sourceTagEl = assistantCard.querySelector(".source-tag");
    const stepsPanel = assistantCard.querySelector(".steps-panel");
    const stepsLog = assistantCard.querySelector(".steps-log");
    const bodyEl = assistantCard.querySelector(".msg-body");

    state.abortController = new AbortController();

    try {
      const resp = await fetch("/api/chat/stream", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        signal: state.abortController.signal,
        body: JSON.stringify({
          message: trimmed,
          session_id: state.currentSessionId,
          provider: els.providerSelect.value,
          model: els.modelSelect.value.trim() || null,
        }),
      });

      if (!resp.ok) {
        throw new Error(`HTTP ${resp.status}`);
      }

      const reader = resp.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";
      let stepCount = 0;

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const parts = buffer.split("\n\n");
        buffer = parts.pop() || "";

        for (const chunk of parts) {
          const line = chunk.trim();
          if (!line.startsWith("data:")) continue;
          const ev = JSON.parse(line.slice(5).trim());

          if (ev.type === "session") {
            state.currentSessionId = ev.session_id;
          } else if (ev.type === "route") {
            const isRag = ev.data.source === "rag";
            if (isRag) {
              sourceTagEl.hidden = false;
              sourceTagEl.classList.add("is-rag");
              sourceTagEl.textContent = "Personal RAG";
            } else {
              sourceTagEl.hidden = true;
            }
            const div = document.createElement("div");
            div.className = "step-entry";
            const matches = ev.data.rag_matches || [];
            const matchSummary = matches.length
              ? `<ul>${matches.map((m) => `<li><strong>[${escapeHtml(m.category)}] ${escapeHtml(m.title)}</strong>${m.schedule_time ? ` (${escapeHtml(m.schedule_time)})` : ""}: ${escapeHtml(m.content)}</li>`).join("")}</ul>`
              : "";
            div.innerHTML = `<strong>Routing:</strong> ${escapeHtml(ev.data.reason)}${matchSummary}`;
            stepsLog.appendChild(div);
          } else if (ev.type === "step_start") {
            stepCount = ev.step;
            metaEl.textContent = `Step ${ev.step} of ${ev.data.max_steps}...`;
          } else if (ev.type === "thought") {
            const div = document.createElement("div");
            div.className = "step-entry";
            div.innerHTML = `<strong>Step ${ev.step} thought:</strong> ${escapeHtml(ev.data.content)}`;
            stepsLog.appendChild(div);
          } else if (ev.type === "tool_call") {
            const div = document.createElement("div");
            div.className = "step-entry";
            div.innerHTML = `<strong>Step ${ev.step} tool call:</strong> <code>${escapeHtml(ev.data.name)}</code><pre>${escapeHtml(JSON.stringify(ev.data.arguments, null, 2))}</pre>`;
            stepsLog.appendChild(div);
          } else if (ev.type === "tool_result") {
            const div = document.createElement("div");
            div.className = "step-entry";
            const label = ev.data.ok ? "ok" : "error";
            const out = ev.data.ok ? ev.data.output : ev.data.error || ev.data.output;
            div.innerHTML = `<strong>Tool result (${label}, ${ev.data.latency_ms}ms):</strong><pre>${escapeHtml(out)}</pre>`;
            stepsLog.appendChild(div);
          } else if (ev.type === "final_answer") {
            const d = ev.data;
            bodyEl.textContent = d.answer;
            metaEl.textContent = `${d.provider}/${d.model} | ${d.total_latency_ms}ms | ${d.tool_calls_count} tool call(s)`;
            if (!stepsLog.children.length) {
              stepsPanel.remove();
            } else {
              stepsPanel.open = false;
            }
            if (d.answer) {
              const actions = document.createElement("div");
              actions.className = "msg-actions";
              const playBtn = document.createElement("button");
              playBtn.type = "button";
              playBtn.className = "btn btn-secondary btn-sm";
              playBtn.textContent = "Dengarkan";
              playBtn.addEventListener("click", () => speakText(d.answer));
              actions.appendChild(playBtn);
              assistantCard.appendChild(actions);

              if (els.autoSpeakToggle.checked || state.voiceDialogMode) {
                speakText(d.answer);
              }
            }
          } else if (ev.type === "error") {
            assistantCard.classList.add("is-error");
            metaEl.textContent = "Engine error";
            bodyEl.textContent = ev.data.error;
            if (!stepsLog.children.length) stepsPanel.remove();
          }

          els.chatMessages.scrollTop = els.chatMessages.scrollHeight;
        }
      }

      await loadSessions();
    } catch (err) {
      if (err.name === "AbortError") {
        metaEl.textContent = "Cancelled";
        bodyEl.textContent = "Request stopped by user.";
      } else {
        assistantCard.classList.add("is-error");
        metaEl.textContent = "Request failed";
        bodyEl.textContent = err.message;
      }
      if (!stepsLog.children.length) stepsPanel.remove();
    } finally {
      state.abortController = null;
      els.sendBtn.disabled = false;
      els.stopBtn.hidden = true;
    }
  }

  // ---- Personal RAG ----
  async function loadRagItems() {
    els.ragItemsList.innerHTML = '<p class="muted-note">Memuat data Personal RAG...</p>';
    try {
      const data = await apiJson("/api/rag/items");
      const items = data.items || [];
      if (!items.length) {
        els.ragItemsList.innerHTML =
          '<p class="muted-note">Belum ada data pribadi. Tambah jadwal makan/obat lewat form di atas atau klik "Isi Contoh Jadwal".</p>';
        return;
      }
      els.ragItemsList.innerHTML = "";
      items.forEach((item) => {
        const card = document.createElement("div");
        card.className = "rag-item-card";
        const sched = item.schedule_time ? ` | Jam: ${escapeHtml(item.schedule_time)}` : "";
        card.innerHTML = `
          <div>
            <div class="rag-item-meta">[${escapeHtml(item.category)}]${sched}</div>
            <div class="rag-item-title">${escapeHtml(item.title)}</div>
            <p class="rag-item-content">${escapeHtml(item.content)}</p>
          </div>
          <button type="button" class="btn btn-secondary btn-sm rag-del-btn" data-id="${escapeHtml(item.id)}">Hapus</button>
        `;
        card.querySelector(".rag-del-btn").addEventListener("click", async () => {
          await apiJson(`/api/rag/items/${item.id}`, { method: "DELETE" });
          await loadRagItems();
        });
        els.ragItemsList.appendChild(card);
      });
    } catch (err) {
      els.ragItemsList.innerHTML = `<p class="feedback-msg is-error">Gagal memuat RAG: ${escapeHtml(err.message)}</p>`;
    }
  }

  els.ragForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    els.ragFeedback.textContent = "Menyimpan...";
    els.ragFeedback.classList.remove("is-error");
    try {
      await apiJson("/api/rag/items", {
        method: "POST",
        body: JSON.stringify({
          title: els.ragTitle.value.trim(),
          category: els.ragCategory.value,
          schedule_time: els.ragTime.value.trim(),
          tags: els.ragTags.value.trim(),
          content: els.ragContent.value.trim(),
        }),
      });
      els.ragTitle.value = "";
      els.ragTime.value = "";
      els.ragTags.value = "";
      els.ragContent.value = "";
      els.ragFeedback.textContent = "Tersimpan di Personal RAG.";
      await loadRagItems();
    } catch (err) {
      els.ragFeedback.textContent = `Gagal menyimpan: ${err.message}`;
      els.ragFeedback.classList.add("is-error");
    }
  });

  els.seedRagBtn.addEventListener("click", async () => {
    els.seedRagBtn.disabled = true;
    try {
      await apiJson("/api/rag/seed", { method: "POST" });
      await loadRagItems();
    } finally {
      els.seedRagBtn.disabled = false;
    }
  });

  els.ragSearchForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    const q = els.ragSearchInput.value.trim();
    if (!q) return;
    els.ragSearchResults.innerHTML = '<p class="muted-note">Mencari...</p>';
    try {
      const data = await apiJson("/api/rag/search", {
        method: "POST",
        body: JSON.stringify({ query: q, top_k: 5 }),
      });
      const matches = data.matches || [];
      if (!matches.length) {
        els.ragSearchResults.innerHTML = '<p class="muted-note">Tidak ada catatan yang cocok.</p>';
        return;
      }
      els.ragSearchResults.innerHTML = matches
        .map(
          (m) => `
          <div class="rag-item-card">
            <div>
              <div class="rag-item-meta">[${escapeHtml(m.category)}] skor ${m.score}${m.schedule_time ? ` | ${escapeHtml(m.schedule_time)}` : ""}</div>
              <div class="rag-item-title">${escapeHtml(m.title)}</div>
              <p class="rag-item-content">${escapeHtml(m.content)}</p>
            </div>
          </div>`
        )
        .join("");
    } catch (err) {
      els.ragSearchResults.innerHTML = `<p class="feedback-msg is-error">${escapeHtml(err.message)}</p>`;
    }
  });

  // ---- Traces ----
  async function loadTraces() {
    els.tracesContainer.innerHTML = '<p class="muted-note">Loading traces...</p>';
    try {
      const data = await apiJson("/api/traces?limit=30");
      const traces = data.traces || [];
      if (!traces.length) {
        els.tracesContainer.innerHTML =
          '<div class="card"><p class="muted-note">No execution traces recorded yet. Send a message in Chat to record your first trace.</p></div>';
        return;
      }
      els.tracesContainer.innerHTML = traces
        .map((t) => {
          const errLine = t.error ? `<p class="feedback-msg is-error">${escapeHtml(t.error)}</p>` : "";
          return `
            <article class="trace-card">
              <div class="trace-meta">
                <strong>${escapeHtml(t.provider)}/${escapeHtml(t.model)}</strong>
                <span>Status: ${escapeHtml(t.status)}</span>
                <span>Latency: ${t.total_latency_ms} ms</span>
                <span>Steps: ${t.steps_count}</span>
                <span>Tool calls: ${t.tool_calls_count}</span>
                <span>Tokens: ${t.prompt_tokens} in / ${t.completion_tokens} out</span>
              </div>
              ${errLine}
              <details>
                <summary>Inspect raw step trace (${t.steps.length} step(s))</summary>
                <pre>${escapeHtml(JSON.stringify(t.steps, null, 2))}</pre>
              </details>
            </article>
          `;
        })
        .join("");
    } catch (err) {
      els.tracesContainer.innerHTML = `<div class="card"><p class="feedback-msg is-error">Failed to load traces: ${escapeHtml(err.message)}</p></div>`;
    }
  }

  // ---- Event Wiring ----
  els.themeToggle.addEventListener("click", () => {
    const current = document.documentElement.getAttribute("data-theme");
    applyTheme(current === "dark" ? "light" : "dark");
  });

  els.navTabs.forEach((btn) => {
    btn.addEventListener("click", () => switchView(btn.dataset.view));
  });

  els.sidebarToggle.addEventListener("click", () => {
    if (els.sidebar.classList.contains("is-open")) closeSidebar();
    else openSidebar();
  });
  els.sidebarBackdrop.addEventListener("click", closeSidebar);
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") closeSidebar();
  });

  els.newChatBtn.addEventListener("click", startNewChat);

  els.providerSelect.addEventListener("change", () => {
    const p = els.providerSelect.value;
    renderModelSuggestions(p);
    const first = state.models.find((m) => m.provider === p);
    if (first) els.modelSelect.value = first.id;
  });

  els.chatForm.addEventListener("submit", (e) => {
    e.preventDefault();
    sendMessage(els.chatInput.value);
  });

  els.chatInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      if (!els.sendBtn.disabled) sendMessage(els.chatInput.value);
    }
  });

  els.stopBtn.addEventListener("click", () => {
    if (state.abortController) state.abortController.abort();
  });

  els.micBtn.addEventListener("click", startListening);
  els.stopAudioBtn.addEventListener("click", stopSpeaking);

  els.voiceDialogToggle.addEventListener("click", () => {
    state.voiceDialogMode = !state.voiceDialogMode;
    els.voiceDialogToggle.setAttribute("aria-pressed", String(state.voiceDialogMode));
    els.voiceDialogToggle.classList.toggle("btn-voice-active", state.voiceDialogMode);
    els.voiceDialogToggle.textContent = state.voiceDialogMode
      ? "Dialog Suara: ON"
      : "Dialog Suara: OFF";
    if (state.voiceDialogMode) {
      els.autoSpeakToggle.checked = true;
      startListening();
    } else {
      stopListening();
      stopSpeaking();
    }
  });

  document.querySelectorAll(".starter-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      sendMessage(btn.dataset.prompt || "");
    });
  });

  els.refreshTracesBtn.addEventListener("click", loadTraces);

  els.settingsForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    els.settingsFeedback.textContent = "Saving...";
    els.settingsFeedback.classList.remove("is-error");

    const fbProvider = els.cfgFallbackProvider.value || null;
    const fbModel = els.cfgFallbackModel.value.trim() || null;

    try {
      await apiJson("/api/config", {
        method: "PUT",
        body: JSON.stringify({
          provider: els.cfgProvider.value,
          model: els.cfgModel.value.trim(),
          fallback_provider: fbProvider,
          fallback_model: fbModel,
          clear_fallback: !fbProvider,
          temperature: parseFloat(els.cfgTemperature.value),
          max_steps: parseInt(els.cfgMaxSteps.value, 10),
          workspace_dir: els.cfgWorkspace.value.trim(),
          allow_file_write: els.cfgAllowWrite.checked,
          allow_terminal: els.cfgAllowTerminal.checked,
          allow_web_search: els.cfgAllowWeb.checked,
        }),
      });
      els.settingsFeedback.textContent = "Saved to config.toml";
      await Promise.all([loadHealth(), loadModels(), loadTools()]);
    } catch (err) {
      els.settingsFeedback.textContent = `Save failed: ${err.message}`;
      els.settingsFeedback.classList.add("is-error");
    }
  });

  if (els.apiKeyForm) {
    els.apiKeyForm.addEventListener("submit", async (e) => {
      e.preventDefault();
      const key = els.cfgGeminiKey.value.trim();
      if (!key) return;
      els.apiKeyFeedback.textContent = "Menyimpan...";
      els.apiKeyFeedback.classList.remove("is-error");
      try {
        await apiJson("/api/config", {
          method: "PUT",
          body: JSON.stringify({ gemini_api_key: key }),
        });
        els.cfgGeminiKey.value = "";
        els.apiKeyFeedback.textContent = "GEMINI_API_KEY tersimpan dan aktif!";
        await Promise.all([loadHealth(), loadConfig()]);
      } catch (err) {
        els.apiKeyFeedback.textContent = `Gagal: ${err.message}`;
        els.apiKeyFeedback.classList.add("is-error");
      }
    });
  }

  // ---- Init ----
  initTheme();
  Promise.all([loadHealth(), loadModels(), loadSessions()]);
})();
