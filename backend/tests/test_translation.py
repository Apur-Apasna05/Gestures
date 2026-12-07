"""
Unit and Integration Tests for Samvaad Natural Language Translation Engine (Phase 14).
"""

import pytest

from backend.config.settings import TranslationSettings
from backend.translation.models import TargetLanguage, TranslationResult
from backend.translation.translator import GlossTranslator
from backend.translation.grammar_rules import GLOSS_GRAMMAR_RULES, GLOSS_LEXICON


class TestTranslationModels:
    """Test translation data models and schemas."""

    def test_translation_result_model(self):
        res = TranslationResult(
            source_glosses=["WATER", "WANT"],
            raw_gloss_text="WATER WANT",
            target_language=TargetLanguage.ENGLISH,
            translated_text="I would like some water.",
            confidence=1.0,
            matched_rule="EXACT_GRAMMAR_MATCH",
        )
        assert res.target_language == TargetLanguage.ENGLISH
        assert res.translated_text == "I would like some water."
        d = res.to_dict()
        assert d["target_language"] == "ENGLISH"
        assert d["translated_text"] == "I would like some water."
        assert d["confidence"] == 1.0


class TestGlossTranslator:
    """Test rule-based grammar and lexicon-based translation."""

    def test_exact_grammar_translation_english(self):
        translator = GlossTranslator()
        res = translator.translate(["I_ME", "WATER", "WANT"], target_language=TargetLanguage.ENGLISH)
        assert res.translated_text == "I would like some water, please."
        assert res.matched_rule == "EXACT_GRAMMAR_MATCH"

    def test_exact_grammar_translation_hindi(self):
        translator = GlossTranslator()
        res = translator.translate(["I_ME", "WATER", "WANT"], target_language=TargetLanguage.HINDI)
        assert res.translated_text == "मुझे पानी चाहिए।"
        assert res.matched_rule == "EXACT_GRAMMAR_MATCH"

    def test_question_translation_english(self):
        translator = GlossTranslator()
        res = translator.translate(["YOU", "NAME", "WHAT"], target_language=TargetLanguage.ENGLISH)
        assert res.translated_text == "What is your name?"

    def test_question_translation_hindi(self):
        translator = GlossTranslator()
        res = translator.translate(["YOU", "NAME", "WHAT"], target_language=TargetLanguage.HINDI)
        assert res.translated_text == "आपका नाम क्या है?"

    def test_single_gloss_translation(self):
        translator = GlossTranslator()
        res_thanks = translator.translate(["THANK_YOU"], target_language=TargetLanguage.ENGLISH)
        assert res_thanks.translated_text == "Thank you very much."

        res_help = translator.translate(["HELP"], target_language=TargetLanguage.ENGLISH)
        assert res_help.translated_text == "I need help!"

    def test_fallback_lexicon_translation(self):
        translator = GlossTranslator()
        res = translator.translate(["FOOD", "MORE"], target_language=TargetLanguage.ENGLISH)
        assert "food" in res.translated_text.lower()
        assert "more" in res.translated_text.lower()

    def test_empty_gloss_translation(self):
        translator = GlossTranslator()
        res = translator.translate([], target_language=TargetLanguage.ENGLISH)
        assert res.translated_text == ""
