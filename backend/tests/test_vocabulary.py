"""
Unit and Integration Tests for Samvaad Word Vocabulary Registry (Phase 8).
"""

from pathlib import Path
import pytest

from backend.vocabulary.models import (
    SignType,
    HandRequirement,
    WordCategory,
    SignWord,
    VocabularyProfile,
)
from backend.vocabulary.loader import load_vocabulary_profile, save_vocabulary_profile
from backend.vocabulary.registry import VocabularyRegistry
from backend.config.vocabulary import VocabularyConfig


class TestSignWordModel:
    """Test SignWord dataclass and serialization."""

    def test_sign_word_creation_and_dict(self):
        word = SignWord(
            gloss="WATER",
            display_text="Water",
            sign_type=SignType.STATIC,
            hand_requirement=HandRequirement.ONE_HAND,
            category=WordCategory.NEEDS,
            description="'W' shape tapping chin",
            language="ISL",
            aliases=["DRINK"],
        )

        assert word.gloss == "WATER"
        assert word.display_text == "Water"
        assert word.sign_type == SignType.STATIC
        assert word.hand_requirement == HandRequirement.ONE_HAND
        assert word.category == WordCategory.NEEDS

        d = word.to_dict()
        assert d["gloss"] == "WATER"
        assert d["sign_type"] == "STATIC"
        assert d["category"] == "NEEDS"
        assert d["aliases"] == ["DRINK"]

        reconstructed = SignWord.from_dict(d)
        assert reconstructed.gloss == "WATER"
        assert reconstructed.sign_type == SignType.STATIC
        assert reconstructed.category == WordCategory.NEEDS


class TestVocabularyProfileIO:
    """Test profile loading, saving, and schema validation."""

    def test_profile_save_and_load(self, tmp_path):
        word1 = SignWord(gloss="HELLO", display_text="Hello", sign_type=SignType.STATIC, category=WordCategory.GREETINGS)
        word2 = SignWord(gloss="HELP", display_text="Help", sign_type=SignType.DYNAMIC, category=WordCategory.EMERGENCY)

        profile = VocabularyProfile(
            profile_id="test_profile",
            language_name="Test Sign Language",
            language_code="TSL",
            words={"HELLO": word1, "HELP": word2},
        )

        save_path = tmp_path / "vocab_test.json"
        save_vocabulary_profile(profile, save_path)
        assert save_path.exists()

        loaded = load_vocabulary_profile(save_path)
        assert loaded.profile_id == "test_profile"
        assert loaded.language_name == "Test Sign Language"
        assert len(loaded.words) == 2
        assert "HELLO" in loaded.words
        assert loaded.words["HELP"].sign_type == SignType.DYNAMIC

    def test_load_non_existent_raises_file_not_found(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            load_vocabulary_profile(tmp_path / "non_existent.json")


class TestVocabularyRegistry:
    """Test registry operations, filtering, and label map generation."""

    def test_load_default_isl_profile(self):
        registry = VocabularyRegistry()
        assert registry.word_count >= 15
        assert registry.has_word("HELLO") is True
        assert registry.has_word("WATER") is True
        assert registry.has_word("HELP") is True

    def test_alias_lookup(self):
        registry = VocabularyRegistry()
        # "DRINK" is an alias for "WATER"
        word = registry.get_word("DRINK")
        assert word is not None
        assert word.gloss == "WATER"

    def test_filtering_by_sign_type(self):
        registry = VocabularyRegistry()
        static_words = registry.get_static_words()
        dynamic_words = registry.get_dynamic_words()

        assert len(static_words) > 0
        assert len(dynamic_words) > 0

        for w in static_words:
            assert w.sign_type == SignType.STATIC
        for w in dynamic_words:
            assert w.sign_type == SignType.DYNAMIC

    def test_filtering_by_category(self):
        registry = VocabularyRegistry()
        emergency_words = registry.filter_by_category(WordCategory.EMERGENCY)
        needs_words = registry.filter_by_category(WordCategory.NEEDS)

        assert len(emergency_words) >= 2  # HELP, STOP
        assert any(w.gloss == "HELP" for w in emergency_words)
        assert any(w.gloss == "WATER" for w in needs_words)

    def test_filtering_by_hand_requirement(self):
        registry = VocabularyRegistry()
        two_hand_words = registry.filter_by_hand_requirement(HandRequirement.TWO_HANDS)
        assert len(two_hand_words) > 0
        assert any(w.gloss in ("HELP", "STOP", "NAME", "HOW", "MORE") for w in two_hand_words)

    def test_add_and_remove_word(self):
        registry = VocabularyRegistry()
        new_word = SignWord(
            gloss="DOCTOR",
            display_text="Doctor",
            sign_type=SignType.STATIC,
            category=WordCategory.EMERGENCY,
        )

        registry.add_word(new_word)
        assert registry.has_word("DOCTOR") is True
        assert registry.get_word("DOCTOR").category == WordCategory.EMERGENCY

        removed = registry.remove_word("DOCTOR")
        assert removed is True
        assert registry.has_word("DOCTOR") is False

    def test_to_label_maps(self):
        registry = VocabularyRegistry()
        static_map = registry.to_static_label_map()
        dynamic_map = registry.to_dynamic_label_map()

        assert "HELLO" in static_map
        assert isinstance(static_map["HELLO"], int)
        assert "HELLO_WAVE" in dynamic_map
        assert isinstance(dynamic_map["HELLO_WAVE"], int)


class TestConfigVocabularyAdapter:
    """Test backward compatibility with VocabularyConfig."""

    def test_adapter_methods(self):
        config = VocabularyConfig()
        assert len(config.static_classes) > 0
        assert len(config.dynamic_classes) > 0

        static_map = config.get_static_label_map()
        inv_map = config.get_inverse_static_label_map()

        assert "HELLO" in static_map
        first_label = config.static_classes[0]
        assert inv_map[0] == first_label

        config.add_label("HOSPITAL", is_dynamic=False, description="Medical facility")
        assert "HOSPITAL" in config.static_classes
        assert config.registry.has_word("HOSPITAL") is True
