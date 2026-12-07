/**
 * Samvaad — Accessibility Web Client Application
 * Real-time WebSocket telemetry, camera streaming, and two-way multimodal chat.
 * Supports same-origin FastAPI hosting as well as static GitHub Pages + remote backend URL.
 */

const STORAGE_BACKEND_KEY = "samvaad_backend_url";

let ws = null;
let reconnectTimer = null;
let currentLanguage = "ENGLISH";
let isHighContrast = false;
let isCameraActive = false;
let videoStream = null;
let localTurns = [];

// DOM Elements
const webcamVideo = document.getElementById("webcamVideo");
const cameraFps = document.getElementById("cameraFps");
const handsCountBadge = document.getElementById("handsCountBadge");
const faceCountBadge = document.getElementById("faceCountBadge");
const cameraToggleBtn = document.getElementById("cameraToggleBtn");

const recognizedSignText = document.getElementById("recognizedSignText");
const signConfidenceBar = document.getElementById("signConfidenceBar");
const signMetaText = document.getElementById("signMetaText");

const expressionText = document.getElementById("expressionText");
const expressionConfidenceBar = document.getElementById("expressionConfidenceBar");
const expressionMetaText = document.getElementById("expressionMetaText");

const fusedCard = document.getElementById("fusedCard");
const fusedMoodBadge = document.getElementById("fusedMoodBadge");
const fusedIntentText = document.getElementById("fusedIntentText");
const fusedSubText = document.getElementById("fusedSubText");

const speechOutputText = document.getElementById("speechOutputText");
const rawSentenceText = document.getElementById("rawSentenceText");
const speakNowBtn = document.getElementById("speakNowBtn");

const activeTopicText = document.getElementById("activeTopicText");
const ttsStatusBadge = document.getElementById("ttsStatusBadge");
const ttsStatusText = document.getElementById("ttsStatusText");
const backendStatusBadge = document.getElementById("backendStatusBadge");
const backendStatusText = document.getElementById("backendStatusText");

const backendConnectBar = document.getElementById("backendConnectBar");
const backendUrlInput = document.getElementById("backendUrlInput");
const connectBackendBtn = document.getElementById("connectBackendBtn");
const disconnectBackendBtn = document.getElementById("disconnectBackendBtn");
const backendConnectHint = document.getElementById("backendConnectHint");

const transcriptLog = document.getElementById("transcriptLog");
const clearTranscriptBtn = document.getElementById("clearTranscriptBtn");

const partnerInput = document.getElementById("partnerInput");
const sendPartnerBtn = document.getElementById("sendPartnerBtn");
const langSwitchBtn = document.getElementById("langSwitchBtn");
const langBtnText = document.getElementById("langBtnText");
const themeToggleBtn = document.getElementById("themeToggleBtn");

function isStaticHost() {
  const host = window.location.hostname || "";
  return host.endsWith("github.io") || window.location.protocol === "file:";
}

function normalizeBackendUrl(rawUrl) {
  const trimmed = (rawUrl || "").trim().replace(/\/+$/, "");
  if (!trimmed) return "";
  if (/^https?:\/\//i.test(trimmed)) return trimmed;
  return `https://${trimmed}`;
}

function getInitialBackendUrl() {
  const params = new URLSearchParams(window.location.search);
  const queryUrl = normalizeBackendUrl(params.get("backend"));
  if (queryUrl) {
    localStorage.setItem(STORAGE_BACKEND_KEY, queryUrl);
    return queryUrl;
  }
  const savedUrl = normalizeBackendUrl(localStorage.getItem(STORAGE_BACKEND_KEY));
  if (savedUrl) return savedUrl;
  return "";
}

let backendBaseUrl = getInitialBackendUrl();

function buildApiUrl(path) {
  return backendBaseUrl ? `${backendBaseUrl}${path}` : path;
}

function buildWsUrl() {
  if (backendBaseUrl) {
    const parsed = new URL(backendBaseUrl);
    const protocol = parsed.protocol === "https:" ? "wss:" : "ws:";
    return `${protocol}//${parsed.host}/ws/telemetry`;
  }
  const protocol = window.location.protocol === "https:" ? "wss:" : "ws:";
  return `${protocol}//${window.location.host}/ws/telemetry`;
}

function updateBackendUI(state, detail) {
  if (!backendStatusText || !backendStatusBadge) return;
  if (state === "connected") {
    backendStatusText.textContent = "BACKEND: LIVE";
    backendStatusBadge.style.color = "var(--accent-green)";
    if (backendConnectHint) {
      backendConnectHint.textContent = detail || `Connected to ${backendBaseUrl || window.location.origin}`;
    }
    if (backendConnectBar && !isStaticHost() && !backendBaseUrl) {
      backendConnectBar.classList.add("hidden");
    }
  } else if (state === "connecting") {
    backendStatusText.textContent = "BACKEND: CONNECTING";
    backendStatusBadge.style.color = "var(--accent-orange)";
    if (backendConnectHint) {
      backendConnectHint.textContent = detail || "Connecting to Samvaad FastAPI server...";
    }
  } else {
    backendStatusText.textContent = "BACKEND: STANDALONE";
    backendStatusBadge.style.color = "var(--text-secondary)";
    if (backendConnectBar && isStaticHost()) {
      backendConnectBar.classList.remove("hidden");
    }
    if (backendConnectHint) {
      backendConnectHint.textContent =
        detail ||
        "Running in browser standalone mode. Paste a hosted FastAPI backend URL (e.g. Render/Railway) to stream live telemetry.";
    }
  }
}

// 1. WebSocket Telemetry Connection
function connectWebSocket() {
  if (reconnectTimer) {
    clearTimeout(reconnectTimer);
    reconnectTimer = null;
  }
  if (ws) {
    ws.onclose = null;
    ws.close();
    ws = null;
  }

  // On static hosts (like GitHub Pages), wait until user configures a backend URL
  if (isStaticHost() && !backendBaseUrl) {
    updateBackendUI("standalone");
    return;
  }

  const wsUrl = buildWsUrl();
  updateBackendUI("connecting", `Connecting to ${wsUrl}...`);

  try {
    ws = new WebSocket(wsUrl);
  } catch (err) {
    console.error("[WS] Invalid WebSocket URL:", err);
    updateBackendUI("standalone", "Invalid backend URL. Please check the server address.");
    return;
  }

  ws.onopen = () => {
    console.log("[WS] Connected to Samvaad Telemetry Server.");
    updateBackendUI("connected");
  };

  ws.onmessage = (event) => {
    try {
      const data = JSON.parse(event.data);
      updateTelemetryUI(data);
    } catch (e) {
      console.error("[WS] Error parsing message:", e);
    }
  };

  ws.onclose = () => {
    if (isStaticHost() && !backendBaseUrl) {
      updateBackendUI("standalone");
      return;
    }
    updateBackendUI("standalone", `Backend unreachable (${backendBaseUrl || window.location.host}). Retrying in 5s...`);
    reconnectTimer = setTimeout(connectWebSocket, 5000);
  };

  ws.onerror = (err) => {
    console.error("[WS] Error:", err);
  };
}

// 2. Update UI with Telemetry State
function updateTelemetryUI(data) {
  if (!data) return;

  // Header & Status
  if (data.active_topic) {
    activeTopicText.textContent = `TOPIC: ${data.active_topic}`;
  }

  if (data.tts_speaking) {
    ttsStatusText.textContent = "TTS: SPEAKING";
    ttsStatusBadge.style.color = "var(--accent-cyan)";
  } else if (data.tts_active) {
    ttsStatusText.textContent = "TTS: READY";
    ttsStatusBadge.style.color = "var(--accent-green)";
  } else {
    ttsStatusText.textContent = "TTS: MUTED";
    ttsStatusBadge.style.color = "var(--text-muted)";
  }

  // Camera & Stats
  if (data.camera_fps !== undefined) {
    cameraFps.textContent = `${data.camera_fps.toFixed(1)} FPS`;
  }
  if (data.detected_hands !== undefined) {
    handsCountBadge.textContent = `Hands: ${data.detected_hands}`;
  }
  if (data.detected_faces !== undefined) {
    faceCountBadge.textContent = data.detected_faces > 0 ? "Face: Active" : "Face: None";
  }

  // Sign Hero Card
  if (data.stable_sign) {
    recognizedSignText.textContent = data.stable_sign;
    const confPct = Math.round((data.sign_confidence || 0) * 100);
    signConfidenceBar.style.width = `${confPct}%`;
    signMetaText.textContent = `Confidence: ${confPct}%`;
  }

  // Expression Hero Card
  if (data.facial_expression) {
    expressionText.textContent = data.facial_expression.toUpperCase();
    const exprConf = Math.round((data.expression_confidence || 0.95) * 100);
    expressionConfidenceBar.style.width = `${exprConf}%`;
    expressionMetaText.textContent = `Confidence: ${exprConf}%`;
  }

  // Fused Intent Card
  if (data.fused_text) {
    fusedIntentText.textContent = data.fused_text;
    fusedMoodBadge.textContent = data.fused_mood || "DECLARATIVE";
    fusedSubText.textContent = `[${data.fused_intent || "INTENT"}] Urgency: ${data.urgency_level || "NORMAL"}`;

    if (data.urgency_level === "EMERGENCY") {
      fusedCard.style.borderColor = "var(--accent-red)";
    } else {
      fusedCard.style.borderColor = "var(--border-highlight)";
    }
  }

  // Speech Output & Sentence
  if (data.translated_speech || data.active_sentence) {
    speechOutputText.textContent = `"${data.translated_speech || data.active_sentence}"`;
    rawSentenceText.textContent = `Raw Gloss: ${data.active_sentence || "—"}`;
  }

  // Dialogue History Transcript
  if (data.dialogue_history && Array.isArray(data.dialogue_history)) {
    renderDialogueHistory(data.dialogue_history);
  }
}

function renderDialogueHistory(history) {
  if (!history || history.length === 0) return;

  transcriptLog.innerHTML = "";
  history.forEach((turnStr) => {
    const item = document.createElement("div");
    item.className = "turn-item";

    if (turnStr.startsWith("[Signer]")) {
      item.classList.add("turn-signer");
    } else if (turnStr.startsWith("[Partner]")) {
      item.classList.add("turn-partner");
    } else {
      item.classList.add("turn-system");
    }

    item.textContent = turnStr;
    transcriptLog.appendChild(item);
  });

  transcriptLog.scrollTop = transcriptLog.scrollHeight;
}

function speakWithBrowserTTS(text) {
  if (!("speechSynthesis" in window)) return;
  window.speechSynthesis.cancel();
  const utterance = new SpeechSynthesisUtterance(text);
  utterance.lang = currentLanguage === "HINDI" ? "hi-IN" : "en-US";
  window.speechSynthesis.speak(utterance);
}

// 3. User Controls & Actions
async function sendPartnerReply(text) {
  if (!text || !text.trim()) return;
  const cleanText = text.trim();

  if (!isStaticHost() || backendBaseUrl) {
    try {
      const res = await fetch(buildApiUrl("/api/partner_turn"), {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text: cleanText, is_question: cleanText.includes("?") }),
      });

      if (res.ok) {
        partnerInput.value = "";
        return;
      }
    } catch (err) {
      console.error("Failed to send partner turn to backend:", err);
    }
  }

  // Standalone browser fallback when no backend is connected
  localTurns.push(`[Partner] ${cleanText}`);
  renderDialogueHistory(localTurns);
  speechOutputText.textContent = `"${cleanText}"`;
  rawSentenceText.textContent = "Mode: Browser Standalone";
  partnerInput.value = "";
}

async function triggerSpeak() {
  const currentText = speechOutputText.textContent.replace(/^"|"$/g, "").trim();
  if (!currentText || currentText.startsWith("(")) return;

  speakWithBrowserTTS(currentText);

  if (!isStaticHost() || backendBaseUrl) {
    try {
      await fetch(buildApiUrl("/api/speak"), {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text: currentText }),
      });
    } catch (err) {
      console.error("Failed to trigger backend TTS:", err);
    }
  }
}

function toggleTheme() {
  isHighContrast = !isHighContrast;
  if (isHighContrast) {
    document.body.classList.remove("theme-dark");
    document.body.classList.add("theme-high-contrast");
  } else {
    document.body.classList.remove("theme-high-contrast");
    document.body.classList.add("theme-dark");
  }
}

function switchLanguage() {
  currentLanguage = currentLanguage === "ENGLISH" ? "HINDI" : "ENGLISH";
  langBtnText.textContent = `LANG: ${currentLanguage}`;

  if (ws && ws.readyState === WebSocket.OPEN) {
    ws.send(JSON.stringify({
      action: "CHANGE_LANG",
      payload: { language: currentLanguage },
    }));
  }
}

async function toggleWebcam() {
  if (isCameraActive) {
    if (videoStream) {
      videoStream.getTracks().forEach(track => track.stop());
    }
    webcamVideo.srcObject = null;
    isCameraActive = false;
    cameraToggleBtn.textContent = "Camera Off";
  } else {
    try {
      videoStream = await navigator.mediaDevices.getUserMedia({
        video: { width: 1280, height: 720 },
        audio: false,
      });
      webcamVideo.srcObject = videoStream;
      isCameraActive = true;
      cameraToggleBtn.textContent = "Camera On";
    } catch (err) {
      console.warn("Local camera access notice:", err);
      cameraToggleBtn.textContent = "Camera Unavailable";
    }
  }
}

async function applyBackendUrl() {
  const normalized = normalizeBackendUrl(backendUrlInput ? backendUrlInput.value : "");
  if (!normalized) return;

  backendBaseUrl = normalized;
  localStorage.setItem(STORAGE_BACKEND_KEY, backendBaseUrl);

  try {
    const res = await fetch(buildApiUrl("/api/status"));
    if (res.ok) {
      const status = await res.json();
      if (status.active_topic) {
        activeTopicText.textContent = `TOPIC: ${status.active_topic}`;
      }
    }
  } catch (err) {
    console.warn("Could not fetch /api/status from remote backend:", err);
  }

  connectWebSocket();
}

function disconnectBackend() {
  backendBaseUrl = "";
  localStorage.removeItem(STORAGE_BACKEND_KEY);
  if (backendUrlInput) backendUrlInput.value = "";
  connectWebSocket();
}

// Event Listeners
sendPartnerBtn.addEventListener("click", () => sendPartnerReply(partnerInput.value));
partnerInput.addEventListener("keydown", (e) => {
  if (e.key === "Enter") {
    sendPartnerReply(partnerInput.value);
  }
});

document.querySelectorAll(".btn-chip").forEach((chip) => {
  chip.addEventListener("click", () => {
    const replyText = chip.getAttribute("data-text");
    sendPartnerReply(replyText);
  });
});

speakNowBtn.addEventListener("click", triggerSpeak);
themeToggleBtn.addEventListener("click", toggleTheme);
langSwitchBtn.addEventListener("click", switchLanguage);
cameraToggleBtn.addEventListener("click", toggleWebcam);

if (backendStatusBadge && backendConnectBar) {
  backendStatusBadge.addEventListener("click", () => {
    backendConnectBar.classList.toggle("hidden");
  });
}
if (connectBackendBtn) {
  connectBackendBtn.addEventListener("click", applyBackendUrl);
}
if (disconnectBackendBtn) {
  disconnectBackendBtn.addEventListener("click", disconnectBackend);
}
if (backendUrlInput) {
  backendUrlInput.value = backendBaseUrl;
  backendUrlInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter") {
      applyBackendUrl();
    }
  });
}

clearTranscriptBtn.addEventListener("click", () => {
  localTurns = [];
  transcriptLog.innerHTML = `<div class="turn-item turn-system">Transcript cleared.</div>`;
});

// Initialize on page load
window.addEventListener("DOMContentLoaded", () => {
  if (backendConnectBar && !isStaticHost() && !backendBaseUrl) {
    backendConnectBar.classList.add("hidden");
  }
  connectWebSocket();
  toggleWebcam(); // Auto start camera
});
