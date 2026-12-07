"""
FastAPI Server and WebSocket Hub for Samvaad Accessibility Web UI.
"""

import json
import logging
import sys
from pathlib import Path
from typing import Dict, List, Optional, Set

# Ensure project root is on Python module search path
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse

from backend.config.settings import Settings
from backend.vocabulary.registry import VocabularyRegistry
from backend.conversation.context_manager import ConversationContextManager
from backend.translation.translator import GlossTranslator
from backend.translation.models import TargetLanguage
from backend.tts.audio_player import AsyncSpeechPlayer
from backend.server.models import (
    ClientActionMessage,
    PartnerReplyRequest,
    TTSVoiceRequest,
    TelemetryBroadcast,
)

logger = logging.getLogger(__name__)

app = FastAPI(
    title="Samvaad — Multimodal Sign Language Communication Platform",
    description="Real-time web application and accessibility dashboard for multimodal sign communication.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global runtime services for web API
app_settings = Settings()
vocabulary_registry = VocabularyRegistry()
context_manager = ConversationContextManager(config=app_settings.conversation)
translator = GlossTranslator(config=app_settings.translation)
speech_player = AsyncSpeechPlayer(config=app_settings.tts)

# Active WebSocket connections
active_connections: Set[WebSocket] = set()

# Latest broadcast state
latest_telemetry = TelemetryBroadcast()

static_dir = Path(__file__).parent / "static"
static_dir.mkdir(parents=True, exist_ok=True)
app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")


@app.get("/")
async def get_index():
    """Serve main accessibility web dashboard."""
    index_file = static_dir / "index.html"
    if index_file.exists():
        return FileResponse(str(index_file))
    return JSONResponse({"message": "Samvaad Web API Running. Static UI not yet created."})


@app.get("/api/status")
async def get_system_status():
    """Return runtime system health and telemetry."""
    return {
        "app_name": app_settings.app_name,
        "phase": app_settings.phase,
        "tts_enabled": speech_player.config.enabled,
        "target_language": app_settings.translation.target_language,
        "active_topic": context_manager.active_topic.value,
        "total_dialogue_turns": len(context_manager.memory.state.turns),
        "vocabulary_count": vocabulary_registry.word_count,
    }


@app.get("/api/vocabulary")
async def get_vocabulary():
    """Return registered sign language dictionary profile."""
    words = [w.to_dict() for w in vocabulary_registry.get_all_words()]
    return {
        "profile_name": vocabulary_registry.profile.language_name if vocabulary_registry.profile else "Default ISL",
        "total_words": len(words),
        "words": words,
    }


@app.get("/api/transcript")
async def get_transcript():
    """Return full multi-turn conversation dialogue history."""
    return context_manager.memory.state.to_dict()


@app.post("/api/partner_turn")
async def post_partner_turn(req: PartnerReplyRequest):
    """Log a hearing partner spoken or typed reply into dialogue context."""
    if not req.text.strip():
        raise HTTPException(status_code=400, detail="Text cannot be empty.")

    turn = context_manager.add_partner_turn(text=req.text.strip(), is_question=req.is_question)
    await broadcast_telemetry()
    return turn.to_dict()


@app.post("/api/speak")
async def post_speak(req: TTSVoiceRequest):
    """Synthesize speech audio asynchronously."""
    if not req.text.strip():
        raise HTTPException(status_code=400, detail="Text cannot be empty.")

    req_id = speech_player.speak(req.text.strip(), rate=req.rate, volume=req.volume)
    return {"status": "enqueued", "request_id": req_id, "text": req.text}


@app.websocket("/ws/telemetry")
async def websocket_telemetry_endpoint(websocket: WebSocket):
    """Bidirectional WebSocket for live 30 FPS telemetry and interactive control."""
    await websocket.accept()
    active_connections.add(websocket)
    try:
        # Send initial state
        await websocket.send_text(latest_telemetry.model_dump_json())
        while True:
            data_text = await websocket.receive_text()
            try:
                msg_dict = json.loads(data_text)
                action = msg_dict.get("action")
                payload = msg_dict.get("payload", {})

                if action == "PARTNER_REPLY":
                    text = payload.get("text", "")
                    if text:
                        context_manager.add_partner_turn(text=text)
                elif action == "TOGGLE_TTS":
                    speech_player.config.enabled = not speech_player.config.enabled
                elif action == "CHANGE_LANG":
                    new_lang = payload.get("language", "ENGLISH")
                    app_settings.translation.target_language = new_lang
                elif action == "SPEAK_TEXT":
                    text = payload.get("text", "")
                    if text:
                        speech_player.speak(text)

                await broadcast_telemetry()
            except Exception as e:
                logger.error("Error processing websocket client message: %s", e)
    except WebSocketDisconnect:
        active_connections.remove(websocket)


async def broadcast_telemetry(update: Optional[TelemetryBroadcast] = None):
    """Broadcast latest telemetry update to all connected web clients."""
    global latest_telemetry
    if update is not None:
        latest_telemetry = update

    if not active_connections:
        return

    msg_json = latest_telemetry.model_dump_json()
    disconnected = set()
    for ws in active_connections:
        try:
            await ws.send_text(msg_json)
        except Exception:
            disconnected.add(ws)

    for ws in disconnected:
        active_connections.discard(ws)
