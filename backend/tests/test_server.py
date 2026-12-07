"""
Unit and Integration Tests for Samvaad Web Server and API (Phase 16).
"""

from fastapi.testclient import TestClient
import pytest

from backend.server.app import app
from backend.server.models import TelemetryBroadcast, PartnerReplyRequest, TTSVoiceRequest

client = TestClient(app)


class TestWebServerEndpoints:
    """Test REST API endpoints."""

    def test_get_index_page(self):
        response = client.get("/")
        assert response.status_code == 200

    def test_get_system_status(self):
        response = client.get("/api/status")
        assert response.status_code == 200
        data = response.json()
        assert "app_name" in data
        assert "target_language" in data
        assert "active_topic" in data

    def test_get_vocabulary(self):
        response = client.get("/api/vocabulary")
        assert response.status_code == 200
        data = response.json()
        assert "total_words" in data
        assert "words" in data
        assert len(data["words"]) >= 15

    def test_get_transcript(self):
        response = client.get("/api/transcript")
        assert response.status_code == 200
        data = response.json()
        assert "turns" in data
        assert "session_id" in data

    def test_post_partner_turn(self):
        payload = {"text": "How can I help you?", "is_question": True}
        response = client.post("/api/partner_turn", json=payload)
        assert response.status_code == 200
        data = response.json()
        assert data["speaker"] == "PARTNER"
        assert data["text"] == "How can I help you?"

    def test_post_speak(self):
        payload = {"text": "Thank you."}
        response = client.post("/api/speak", json=payload)
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "enqueued"


class TestServerModels:
    """Test telemetry broadcast model serialization."""

    def test_telemetry_broadcast_model(self):
        broadcast = TelemetryBroadcast(
            camera_fps=29.8,
            detected_hands=1,
            detected_faces=1,
            stable_sign="WATER",
            sign_confidence=0.94,
            fused_text="Water?",
            active_topic="NEEDS_REQUEST",
            translated_speech="Could I please have some water?",
        )
        d = broadcast.model_dump()
        assert d["camera_fps"] == 29.8
        assert d["stable_sign"] == "WATER"
        assert d["active_topic"] == "NEEDS_REQUEST"
