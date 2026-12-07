"""
Unit and Integration Tests for Samvaad Multimodal Sign + Expression Fusion Engine (Phase 12).
"""

import pytest

from backend.config.settings import FusionSettings
from backend.expression_recognition.models import FacialExpression, SmoothedExpression
from backend.gesture_recognition.models import SmoothedPrediction
from backend.sentence_formation.models import BufferedWord
from backend.multimodal_fusion.models import (
    FusedSemanticToken,
    FusedSentence,
    SemanticMood,
    UrgencyLevel,
)
from backend.multimodal_fusion.rules import apply_fusion_rule
from backend.multimodal_fusion.engine import MultimodalFusionEngine


class TestMultimodalDataModels:
    """Test data models for fused tokens and sentences."""

    def test_fused_semantic_token_model(self):
        token = FusedSemanticToken(
            sign_gloss="WATER",
            expression=FacialExpression.QUESTIONING,
            sign_confidence=0.95,
            expression_confidence=0.88,
            fused_text="Water?",
            intent_label="ASK_FOR_WATER",
            semantic_mood=SemanticMood.INTERROGATIVE,
            urgency_level=UrgencyLevel.NORMAL,
            punctuation="?",
        )
        assert token.sign_gloss == "WATER"
        assert token.semantic_mood == SemanticMood.INTERROGATIVE
        d = token.to_dict()
        assert d["sign_gloss"] == "WATER"
        assert d["expression"] == "QUESTIONING"
        assert d["fused_text"] == "Water?"
        assert d["intent_label"] == "ASK_FOR_WATER"

    def test_fused_sentence_model(self):
        token1 = FusedSemanticToken(
            sign_gloss="HELLO",
            expression=FacialExpression.POLITE_SMILING,
            sign_confidence=0.90,
            expression_confidence=0.90,
            fused_text="Hello!",
            intent_label="WARM_GREETING",
        )
        sentence = FusedSentence(
            tokens=[token1],
            formatted_sentence="Hello!",
            dominant_intent="WARM_GREETING",
        )
        assert sentence.token_count == 1
        assert sentence.is_empty is False
        d = sentence.to_dict()
        assert d["formatted_sentence"] == "Hello!"
        assert d["token_count"] == 1


class TestFusionRulesMatrix:
    """Test multimodal sign + expression rule matrix and modifier resolution."""

    def test_interrogative_question_fusion(self):
        # WATER + QUESTIONING -> "Water?"
        token_water = apply_fusion_rule("WATER", FacialExpression.QUESTIONING)
        assert token_water.fused_text == "Water?"
        assert token_water.intent_label == "ASK_FOR_WATER"
        assert token_water.semantic_mood == SemanticMood.INTERROGATIVE
        assert token_water.punctuation == "?"

        # YOU + QUESTIONING -> "You?"
        token_you = apply_fusion_rule("YOU", FacialExpression.QUESTIONING)
        assert token_you.fused_text == "You?"
        assert token_you.intent_label == "QUESTION_YOU"
        assert token_you.semantic_mood == SemanticMood.INTERROGATIVE

    def test_emergency_urgency_fusion(self):
        # HELP + INTENSE_CONFUSED -> "URGENT HELP!"
        token_help = apply_fusion_rule("HELP", FacialExpression.INTENSE_CONFUSED)
        assert token_help.fused_text == "URGENT HELP!"
        assert token_help.intent_label == "EMERGENCY_HELP"
        assert token_help.urgency_level == UrgencyLevel.EMERGENCY
        assert token_help.punctuation == "!"

        # STOP + INTENSE_CONFUSED -> "STOP IMMEDIATELY!"
        token_stop = apply_fusion_rule("STOP", FacialExpression.INTENSE_CONFUSED)
        assert token_stop.fused_text == "STOP IMMEDIATELY!"
        assert token_stop.urgency_level == UrgencyLevel.EMERGENCY

    def test_polite_enthusiastic_fusion(self):
        # THANK_YOU + POLITE_SMILING -> "Thank you very much!"
        token_thanks = apply_fusion_rule("THANK_YOU", FacialExpression.POLITE_SMILING)
        assert token_thanks.fused_text == "Thank you very much!"
        assert token_thanks.intent_label == "ENTHUSIASTIC_GRATITUDE"
        assert token_thanks.semantic_mood == SemanticMood.ENTHUSIASTIC

        # YES + POLITE_SMILING -> "Yes, absolutely!"
        token_yes = apply_fusion_rule("YES", FacialExpression.POLITE_SMILING)
        assert token_yes.fused_text == "Yes, absolutely!"
        assert token_yes.semantic_mood == SemanticMood.ENTHUSIASTIC

    def test_negation_shake_fusion(self):
        # NO + NEGATION_SHAKE -> "No, definitely not."
        token_no = apply_fusion_rule("NO", FacialExpression.NEGATION_SHAKE)
        assert token_no.fused_text == "No, definitely not."
        assert token_no.intent_label == "STRONG_NEGATION"
        assert token_no.semantic_mood == SemanticMood.NEGATED

    def test_neutral_baseline_passthrough(self):
        # HELLO + NEUTRAL -> "Hello"
        token_hello = apply_fusion_rule("HELLO", FacialExpression.NEUTRAL)
        assert token_hello.fused_text == "Hello"
        assert token_hello.semantic_mood == SemanticMood.DECLARATIVE
        assert token_hello.urgency_level == UrgencyLevel.NORMAL


class TestMultimodalFusionEngine:
    """Test stream synchronization, word fusion, and sentence construction."""

    def test_fuse_instant_predictions(self):
        engine = MultimodalFusionEngine()
        sign = SmoothedPrediction(stable_label="WATER", stable_confidence=0.92)
        expr = SmoothedExpression(
            stable_expression=FacialExpression.QUESTIONING,
            stable_confidence=0.85,
            cautious_description="Appears questioning (Eyebrows raised)",
        )

        fused = engine.fuse_instant(sign, expr)
        assert fused.sign_gloss == "WATER"
        assert fused.expression == FacialExpression.QUESTIONING
        assert fused.fused_text == "Water?"
        assert fused.semantic_mood == SemanticMood.INTERROGATIVE

    def test_fuse_buffered_word_and_sentence_formatting(self):
        engine = MultimodalFusionEngine()
        word1 = BufferedWord(gloss="I_ME", display_text="I", confidence=0.95)
        word2 = BufferedWord(gloss="WATER", display_text="Water", confidence=0.92)
        expr_question = SmoothedExpression(
            stable_expression=FacialExpression.QUESTIONING,
            stable_confidence=0.89,
        )

        t1 = engine.fuse_word(word1, expr_question)
        t2 = engine.fuse_word(word2, expr_question)

        sentence = engine.format_fused_sentence([t1, t2])
        assert sentence.token_count == 2
        assert sentence.dominant_intent == "INQUIRY_QUESTION"
        assert sentence.formatted_sentence.endswith("?")

    def test_empty_fused_sentence_formatting(self):
        engine = MultimodalFusionEngine()
        sentence = engine.format_fused_sentence([])
        assert sentence.is_empty is True
        assert sentence.formatted_sentence == ""
