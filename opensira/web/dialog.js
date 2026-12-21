(() => {
  const VOICE_ID = "id-ID-GadisNeural";

  const btnTalk = document.getElementById("btn-talk");
  const btnMute = document.getElementById("btn-mute");
  const btnStop = document.getElementById("btn-stop");
  const btnReset = document.getElementById("btn-reset");
  const btnToggleKeyboard = document.getElementById("btn-toggle-keyboard");
  const fallbackForm = document.getElementById("fallback-text-form");
  const fallbackInput = document.getElementById("fallback-input");
  const muteIcon = document.getElementById("mute-icon");
  const orbHalo = document.getElementById("orb-halo");
  const waveform = document.getElementById("waveform");
  const statusLabel = document.getElementById("status-label");
  const statusTimer = document.getElementById("status-timer");
  const userCaption = document.getElementById("user-caption");
  const aiSubtitle = document.getElementById("ai-subtitle");
  const talkInstruction = document.getElementById("talk-instruction");
  const siraAvatar = document.getElementById("sira-avatar");

  const state = {
    mode: "idle", // 'idle' | 'listening' | 'thinking' | 'speaking'
    isMuted: false,
    sessionId: null,
    seconds: 0,
    timerHandle: null,
    recognition: null,
    useRecorderFallback: false,
    mediaRecorder: null,
    mediaStream: null,
    audioChunks: [],
    currentAudio: null,
    abortController: null,
    subtitleTimer: null,
    happyTimer: null,
  };

  function setExpression(expr) {
    if (siraAvatar) {
      siraAvatar.setAttribute("data-expression", expr);
    }
  }

  function formatTime(sec) {
    const m = String(Math.floor(sec / 60)).padStart(2, "0");
    const s = String(sec % 60).padStart(2, "0");
    return `${m}:${s}`;
  }

  function ensureTimerRunning() {
    if (state.timerHandle) return;
    state.timerHandle = setInterval(() => {
      state.seconds += 1;
      statusTimer.textContent = formatTime(state.seconds);
    }, 1000);
  }

  function resetTimer() {
    if (state.timerHandle) {
      clearInterval(state.timerHandle);
      state.timerHandle = null;
    }
    state.seconds = 0;
    statusTimer.textContent = "00:00";
  }

  function setVisualState(nextMode, expressionOverride = null) {
    clearTimeout(state.happyTimer);
    state.mode = nextMode;
    if (nextMode === "idle") {
      statusLabel.textContent = "Siap mendengarkan";
      talkInstruction.textContent = "Tekan Sira atau tombol Spasi untuk bicara";
      orbHalo.classList.remove("is-active-halo");
      waveform.classList.add("opacity-0");
      siraAvatar?.classList.remove("scale-105");
      setExpression(expressionOverride || (state.isMuted ? "muted" : "idle"));
    } else if (nextMode === "listening") {
      statusLabel.textContent = "Sedang mendengarkan...";
      talkInstruction.textContent = "Silakan bicara, atau tekan Sira lagi untuk kirim";
      orbHalo.classList.add("is-active-halo");
      waveform.classList.remove("opacity-0");
      siraAvatar?.classList.add("scale-105");
      setExpression(expressionOverride || "listening");
    } else if (nextMode === "thinking") {
      statusLabel.textContent = "Sira sedang berpikir...";
      talkInstruction.textContent = "Menyiapkan jawaban untukmu...";
      orbHalo.classList.add("is-active-halo");
      waveform.classList.add("opacity-0");
      siraAvatar?.classList.remove("scale-105");
      setExpression(expressionOverride || "thinking");
    } else if (nextMode === "speaking") {
      statusLabel.textContent = "Sira sedang berbicara";
      talkInstruction.textContent = "Tekan Sira untuk giliranmu bicara";
      orbHalo.classList.add("is-active-halo");
      waveform.classList.remove("opacity-0");
      siraAvatar?.classList.add("scale-105");
      setExpression(expressionOverride || "speaking");
    }
  }

  function stopSpeaking() {
    clearInterval(state.subtitleTimer);
    if (state.currentAudio) {
      state.currentAudio.pause();
      state.currentAudio.currentTime = 0;
      state.currentAudio = null;
    }
    if ("speechSynthesis" in window) {
      window.speechSynthesis.cancel();
    }
  }

  function stopListening(discard = false) {
    if (state.recognition) {
      const rec = state.recognition;
      state.recognition = null;
      if (discard) {
        rec.onend = null;
        rec.onerror = null;
        try {
          rec.abort();
        } catch (_) {}
      } else {
        try {
          rec.stop();
        } catch (_) {}
      }
    }

    if (state.mediaRecorder) {
      const mr = state.mediaRecorder;
      state.mediaRecorder = null;
      if (discard) {
        mr.onstop = null;
      }
      if (mr.state !== "inactive") {
        try {
          mr.stop();
        } catch (_) {}
      }
    }

    if (discard && state.mediaStream) {
      state.mediaStream.getTracks().forEach((t) => t.stop());
      state.mediaStream = null;
    }
  }

  function cleanSubtitleText(text) {
    return String(text || "")
      .replace(/```[\s\S]*?```/g, "")
      .replace(/\[([^\]]+)\]\((https?:\/\/[^\)]+)\)/g, "$1")
      .replace(/\*\*([^*]+)\*\*/g, "$1")
      .replace(/__([^_]+)__/g, "$1")
      .replace(/(^|\s)\*([^*\n]+)\*(?=\s|[.,!?;:]|$)/g, "$1$2")
      .replace(/(^|\s)_([^_\n]+)_(?=\s|[.,!?;:]|$)/g, "$1$2")
      .replace(/`([^`]+)`/g, "$1")
      .replace(/^\s{0,3}#{1,6}\s+/gm, "")
      .replace(/^\s*[-*•]\s+/gm, "")
      .replace(/[*_~`#>|]/g, "")
      .replace(/\s+/g, " ")
      .trim();
  }

  function cleanForSpeech(text) {
    return cleanSubtitleText(text)
      .replace(/https?:\/\/\S+/g, "")
      .replace(/\s+/g, " ")
      .trim();
  }

  function streamSubtitle(text, durationSec = 0) {
    clearInterval(state.subtitleTimer);
    const words = text.split(/\s+/).filter(Boolean);
    if (!words.length) {
      aiSubtitle.textContent = "";
      return;
    }
    const msPerWord =
      durationSec && Number.isFinite(durationSec) && durationSec > 0
        ? Math.max(45, Math.min(360, Math.floor((durationSec * 920) / words.length)))
        : 180;

    let idx = 0;
    aiSubtitle.textContent = "";
    state.subtitleTimer = setInterval(() => {
      if (idx < words.length) {
        aiSubtitle.textContent += (idx === 0 ? "" : " ") + words[idx];
        idx += 1;
      } else {
        clearInterval(state.subtitleTimer);
      }
    }, msPerWord);
  }

  async function speakAsGadis(text) {
    const cleanText = cleanSubtitleText(text);
    const spoken = cleanForSpeech(text);
    stopSpeaking();

    if (!spoken) {
      aiSubtitle.textContent = cleanText;
      setVisualState("idle");
      return;
    }

    const onDone = () => {
      clearInterval(state.subtitleTimer);
      aiSubtitle.textContent = cleanText;
      if (state.mode === "speaking") {
        setVisualState("idle", "happy");
        state.happyTimer = setTimeout(() => {
          if (state.mode === "idle") setExpression(state.isMuted ? "muted" : "idle");
        }, 1800);
      }
    };

    try {
      const resp = await fetch("/api/voice/tts", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text: spoken, voice: VOICE_ID }),
      });
      if (resp.ok) {
        const blob = await resp.blob();
        const url = URL.createObjectURL(blob);
        const audio = new Audio(url);
        state.currentAudio = audio;

        let startedSubtitle = false;
        const startSyncedSubtitle = () => {
          if (startedSubtitle) return;
          startedSubtitle = true;
          setVisualState("speaking");
          streamSubtitle(cleanText, audio.duration);
        };

        audio.onplaying = startSyncedSubtitle;
        audio.onended = () => {
          URL.revokeObjectURL(url);
          state.currentAudio = null;
          onDone();
        };
        audio.onerror = () => {
          URL.revokeObjectURL(url);
          state.currentAudio = null;
          speakBrowserFallback(cleanText, spoken, onDone);
        };

        await audio.play();
        startSyncedSubtitle();
        return;
      }
    } catch (_) {
      // Fallback to browser SpeechSynthesis
    }

    speakBrowserFallback(cleanText, spoken, onDone);
  }

  function speakBrowserFallback(cleanText, spoken, onDone) {
    if (!("speechSynthesis" in window)) {
      aiSubtitle.textContent = cleanText;
      onDone();
      return;
    }
    const utter = new SpeechSynthesisUtterance(spoken);
    utter.lang = "id-ID";
    utter.onstart = () => {
      setVisualState("speaking");
      streamSubtitle(cleanText);
    };
    utter.onend = onDone;
    utter.onerror = onDone;
    window.speechSynthesis.speak(utter);
  }

  async function sendToSira(prompt) {
    const text = prompt.trim();
    if (!text) return;

    ensureTimerRunning();
    stopListening(true);
    stopSpeaking();
    if (state.abortController) state.abortController.abort();

    userCaption.hidden = false;
    userCaption.textContent = `Anda: "${text}"`;
    aiSubtitle.textContent = "Sebentar ya, Sira sedang memproses...";
    setVisualState("thinking");

    state.abortController = new AbortController();

    try {
      const resp = await fetch("/api/chat/stream", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        signal: state.abortController.signal,
        body: JSON.stringify({
          message: text,
          session_id: state.sessionId,
        }),
      });

      if (!resp.ok) {
        throw new Error(`Server mengembalikan HTTP ${resp.status}`);
      }

      const reader = resp.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const chunks = buffer.split("\n\n");
        buffer = chunks.pop() || "";

        for (const chunk of chunks) {
          const line = chunk.trim();
          if (!line.startsWith("data:")) continue;
          const ev = JSON.parse(line.slice(5).trim());

          if (ev.type === "session") {
            state.sessionId = ev.session_id;
          } else if (ev.type === "final_answer") {
            const answer = ev.data.answer || "Maaf, aku belum mendapat jawaban.";
            await speakAsGadis(answer);
            return;
          } else if (ev.type === "error") {
            throw new Error(ev.data.error || "Terjadi kesalahan pada engine AI.");
          }
        }
      }

      setVisualState("idle");
    } catch (err) {
      if (err.name === "AbortError") {
        setVisualState("idle");
        return;
      }
      setVisualState("idle", "error");
      aiSubtitle.textContent = err.message || "Gagal terhubung ke Sira.";
    } finally {
      state.abortController = null;
    }
  }

  // ---- Fallback: MediaRecorder + Gemini Audio STT ----
  function blobToBase64(blob) {
    return new Promise((resolve, reject) => {
      const reader = new FileReader();
      reader.onloadend = () => {
        const res = String(reader.result || "");
        const idx = res.indexOf(",");
        resolve(idx >= 0 ? res.slice(idx + 1) : res);
      };
      reader.onerror = reject;
      reader.readAsDataURL(blob);
    });
  }

  async function transcribeAndSend(blob, mimeType) {
    if (!blob || blob.size < 200) {
      setVisualState("idle");
      aiSubtitle.textContent = "Suara terlalu singkat. Tekan Sira lalu bicara dengan jelas.";
      return;
    }

    setVisualState("thinking");
    aiSubtitle.textContent = "Mengenali suaramu...";

    try {
      const audioBase64 = await blobToBase64(blob);
      const resp = await fetch("/api/voice/stt", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          audio_base64: audioBase64,
          mime_type: mimeType || "audio/webm",
        }),
      });
      if (!resp.ok) {
        let detail = `HTTP ${resp.status}`;
        try {
          const err = await resp.json();
          detail = err.detail || detail;
        } catch (_) {}
        throw new Error(detail);
      }
      const data = await resp.json();
      const text = (data.text || "").trim();
      if (!text) {
        setVisualState("idle");
        aiSubtitle.textContent = "Tidak ada ucapan yang terdeteksi. Tekan Sira untuk mencoba lagi.";
        return;
      }
      await sendToSira(text);
    } catch (err) {
      setVisualState("idle");
      aiSubtitle.textContent = `Gagal mengenali suara: ${err.message}`;
    }
  }

  async function startMediaRecorder() {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      setVisualState("idle");
      aiSubtitle.textContent = "Browser ini tidak mendukung mikrofon. Gunakan tombol Ketik di bawah.";
      fallbackForm.hidden = false;
      btnToggleKeyboard.setAttribute("aria-expanded", "true");
      return;
    }

    try {
      statusLabel.textContent = "Membuka mikrofon...";
      aiSubtitle.textContent = "Izinkan akses mikrofon jika diminta browser...";

      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      state.mediaStream = stream;
      state.audioChunks = [];

      const preferred = ["audio/webm;codecs=opus", "audio/webm", "audio/ogg;codecs=opus", "audio/mp4"];
      const mimeType = preferred.find((t) => window.MediaRecorder?.isTypeSupported?.(t)) || "";
      const recorder = mimeType ? new MediaRecorder(stream, { mimeType }) : new MediaRecorder(stream);
      state.mediaRecorder = recorder;

      recorder.ondataavailable = (e) => {
        if (e.data && e.data.size > 0) state.audioChunks.push(e.data);
      };

      recorder.onstop = () => {
        const finalType = recorder.mimeType || mimeType || "audio/webm";
        const blob = new Blob(state.audioChunks, { type: finalType });
        state.audioChunks = [];
        if (state.mediaStream) {
          state.mediaStream.getTracks().forEach((t) => t.stop());
          state.mediaStream = null;
        }
        transcribeAndSend(blob, finalType);
      };

      recorder.start(250);
      setVisualState("listening");
      aiSubtitle.textContent = "Mendengarkan... bicara sekarang, lalu tekan Sira lagi untuk kirim.";
    } catch (err) {
      stopListening(true);
      setVisualState("idle");
      const msg =
        err?.name === "NotAllowedError"
          ? "Izin mikrofon ditolak browser. Klik ikon gembok di address bar, izinkan mikrofon, lalu coba lagi."
          : err?.name === "NotFoundError"
            ? "Mikrofon tidak ditemukan di perangkat ini. Kamu bisa pakai tombol Ketik di bawah."
            : `Gagal mengakses mikrofon: ${err?.message || err}`;
      aiSubtitle.textContent = msg;
      fallbackForm.hidden = false;
      btnToggleKeyboard.setAttribute("aria-expanded", "true");
    }
  }

  // ---- Primary: Web Speech API (instant live transcript) with auto-fallback to MediaRecorder ----
  function startListening() {
    ensureTimerRunning();
    stopSpeaking();
    stopListening(true);

    if (state.isMuted) {
      state.isMuted = false;
      muteIcon.textContent = "mic";
      btnMute.setAttribute("aria-pressed", "false");
    }

    const SpeechRec = window.SpeechRecognition || window.webkitSpeechRecognition;
    if (!SpeechRec || state.useRecorderFallback) {
      startMediaRecorder();
      return;
    }

    const rec = new SpeechRec();
    rec.lang = "id-ID";
    rec.interimResults = true;
    rec.continuous = false;

    let finalTranscript = "";
    let lastPreview = "";
    let switchedToFallback = false;

    rec.onstart = () => {
      setVisualState("listening");
      aiSubtitle.textContent = "Mendengarkan suaramu... silakan bicara.";
    };

    rec.onresult = (event) => {
      let interim = "";
      for (let i = event.resultIndex; i < event.results.length; i++) {
        const t = event.results[i][0].transcript;
        if (event.results[i].isFinal) finalTranscript += t;
        else interim += t;
      }
      const preview = (finalTranscript + " " + interim).trim();
      if (preview) {
        lastPreview = preview;
        userCaption.hidden = false;
        userCaption.textContent = `Anda: "${preview}"`;
      }
    };

    rec.onerror = (event) => {
      state.recognition = null;
      if (event.error === "network" || event.error === "service-not-allowed") {
        switchedToFallback = true;
        state.useRecorderFallback = true;
        startMediaRecorder();
        return;
      }
      if (event.error === "not-allowed") {
        setVisualState("idle");
        aiSubtitle.textContent = "Izin mikrofon ditolak browser. Izinkan mikrofon di address bar lalu coba lagi.";
        fallbackForm.hidden = false;
        btnToggleKeyboard.setAttribute("aria-expanded", "true");
        return;
      }
      if (event.error !== "aborted") {
        setVisualState("idle");
        aiSubtitle.textContent =
          event.error === "no-speech"
            ? "Tidak ada suara yang terdengar. Tekan Sira untuk mencoba lagi."
            : `Mikrofon bermasalah (${event.error}). Kamu bisa pakai tombol Ketik di bawah.`;
      }
    };

    rec.onend = () => {
      state.recognition = null;
      if (switchedToFallback) return;
      const spoken = (finalTranscript || lastPreview).trim();
      if (spoken) {
        sendToSira(spoken);
      } else if (state.mode === "listening") {
        setVisualState("idle");
        aiSubtitle.textContent = "Tidak ada ucapan yang tertangkap. Tekan Sira untuk mencoba lagi.";
      }
    };

    state.recognition = rec;
    setVisualState("listening");
    aiSubtitle.textContent = "Mendengarkan suaramu... silakan bicara.";
    try {
      rec.start();
    } catch (_) {
      state.recognition = null;
      state.useRecorderFallback = true;
      startMediaRecorder();
    }
  }

  // ---- Event Wiring ----
  btnTalk.addEventListener("click", () => {
    if (state.mode === "listening") {
      stopListening(false);
    } else {
      startListening();
    }
  });

  btnMute.addEventListener("click", () => {
    state.isMuted = !state.isMuted;
    muteIcon.textContent = state.isMuted ? "mic_off" : "mic";
    btnMute.setAttribute("aria-pressed", String(state.isMuted));
    if (state.isMuted) {
      if (state.mode === "listening") {
        stopListening(true);
        aiSubtitle.textContent = "Mikrofon dibisukan. Nyalakan mikrofon untuk berbicara.";
      }
      setVisualState("idle", "muted");
    } else if (state.mode === "idle") {
      setExpression("idle");
    }
  });

  btnStop.addEventListener("click", () => {
    if (state.abortController) state.abortController.abort();
    stopListening(true);
    stopSpeaking();
    setVisualState("idle");
  });

  btnReset.addEventListener("click", () => {
    if (state.abortController) state.abortController.abort();
    stopListening(true);
    stopSpeaking();
    resetTimer();
    state.sessionId = null;
    userCaption.hidden = true;
    userCaption.textContent = "";
    aiSubtitle.textContent = "Tekan Sira atau Spasi untuk mulai berbicara.";
    setVisualState("idle");
  });

  btnToggleKeyboard.addEventListener("click", () => {
    const show = fallbackForm.hidden;
    fallbackForm.hidden = !show;
    btnToggleKeyboard.setAttribute("aria-expanded", String(show));
    if (show) fallbackInput.focus();
  });

  fallbackForm.addEventListener("submit", (e) => {
    e.preventDefault();
    const val = fallbackInput.value.trim();
    if (!val) return;
    fallbackInput.value = "";
    sendToSira(val);
  });

  document.addEventListener("keydown", (e) => {
    const tag = document.activeElement?.tagName;
    if (e.code === "Space" && tag !== "BUTTON" && tag !== "INPUT" && tag !== "TEXTAREA") {
      e.preventDefault();
      btnTalk.click();
    }
  });
})();
