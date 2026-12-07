/**
 * Samvaad — Accessibility Web Client Application
 * Real-time WebSocket telemetry, camera streaming, and two-way multimodal chat.
 */

let ws = null;
let currentLanguage = "ENGLISH";
let isHighContrast = false;
let isCameraActive = false;
let videoStream = null;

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

const transcriptLog = document.getElementById("transcriptLog");
const clearTranscriptBtn = document.getElementById("clearTranscriptBtn");

const partnerInput = document.getElementById("partnerInput");
const sendPartnerBtn = document.getElementById("sendPartnerBtn");
const langSwitchBtn = document.getElementById("langSwitchBtn");
const langBtnText = document.getElementById("langBtnText");
const themeToggleBtn = document.getElementById("themeToggleBtn");

// 1. WebSocket Telemetry Connection
function connectWebSocket() {
  const protocol = window.location.protocol === "https:" ? "wss:" : "ws:";
  const wsUrl = `${protocol}//${window.location.host}/ws/telemetry`;

  ws = new WebSocket(wsUrl);

  ws.onopen = () => {
    console.log("[WS] Connected to Samvaad Telemetry Server.");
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
    console.warn("[WS] Disconnected. Reconnecting in 2 seconds...");
    setTimeout(connectWebSocket, 2000);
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

// 3. User Controls & Actions
async function sendPartnerReply(text) {
  if (!text || !text.trim()) return;

  try {
    const res = await fetch("/api/partner_turn", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text: text.trim(), is_question: text.includes("?") }),
    });

    if (res.ok) {
      partnerInput.value = "";
    }
  } catch (err) {
    console.error("Failed to send partner turn:", err);
  }
}

async function triggerSpeak() {
  const currentText = speechOutputText.textContent.replace(/^"|"$/g, "").trim();
  if (!currentText || currentText.startsWith("(")) return;

  try {
    await fetch("/api/speak", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text: currentText }),
    });
  } catch (err) {
    console.error("Failed to trigger TTS:", err);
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
    }
  }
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

clearTranscriptBtn.addEventListener("click", () => {
  transcriptLog.innerHTML = `<div class="turn-item turn-system">Transcript cleared.</div>`;
});

// Initialize on page load
window.addEventListener("DOMContentLoaded", () => {
  connectWebSocket();
  toggleWebcam(); // Auto start camera
});
