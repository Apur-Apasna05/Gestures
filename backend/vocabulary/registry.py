"""
Vocabulary Registry and Management Engine for Samvaad.

Provides centralized querying, filtering, dynamic modification, and label mapping
generation for all sign language vocabulary words.
"""

import logging
from pathlib import Path
from typing import Dict, List, Optional, Union

from backend.vocabulary.models import (
    SignType,
    HandRequirement,
    WordCategory,
    SignWord,
    VocabularyProfile,
)
from backend.vocabulary.loader import load_vocabulary_profile, save_vocabulary_profile

logger = logging.getLogger(__name__)

DEFAULT_PROFILE_PATH = Path("config/vocabularies/isl_core.json")


class VocabularyRegistry:
    """
    Central manager for structured sign language vocabulary dictionaries.
    """

    def __init__(self, profile_path: Optional[Union[str, Path]] = None) -> None:
        self.profile_path = Path(profile_path or DEFAULT_PROFILE_PATH)
        self.profile: VocabularyProfile = self._init_profile()

    def _init_profile(self) -> VocabularyProfile:
        """Initialize profile from disk or fallback to built-in defaults."""
        if self.profile_path.exists():
            try:
                return load_vocabulary_profile(self.profile_path)
            except Exception as e:
                logger.error("Failed loading profile from %s: %s. Using default profile.", self.profile_path, e)

        # Fallback profile if file does not yet exist
        fallback = VocabularyProfile(
            profile_id="isl_core",
            language_name="Indian Sign Language (ISL)",
            language_code="ISL",
            version="1.0.0",
            description="Default built-in ISL profile",
        )
        return fallback

    @property
    def profile_id(self) -> str:
        return self.profile.profile_id

    @property
    def language_name(self) -> str:
        return self.profile.language_name

    @property
    def word_count(self) -> int:
        return len(self.profile.words)

    def get_word(self, gloss: str) -> Optional[SignWord]:
        """
        Lookup a SignWord by its gloss or alias (case-insensitive).
        """
        key = gloss.upper().strip()
        if key in self.profile.words:
            return self.profile.words[key]

        # Check aliases
        for word in self.profile.words.values():
            if key in [a.upper() for a in word.aliases]:
                return word

        return None

    def has_word(self, gloss: str) -> bool:
        """Check if a word exists in the active registry."""
        return self.get_word(gloss) is not None

    def add_word(self, word: SignWord) -> None:
        """
        Add or update a SignWord in the active registry.
        """
        gloss_key = word.gloss.upper().strip()
        self.profile.words[gloss_key] = word
        logger.info("Added vocabulary word '%s' (%s, %s)", gloss_key, word.sign_type.value, word.category.value)

    def remove_word(self, gloss: str) -> bool:
        """
        Remove a word from the active registry.
        """
        key = gloss.upper().strip()
        if key in self.profile.words:
            del self.profile.words[key]
            logger.info("Removed vocabulary word '%s'", key)
            return True
        return False

    def get_all_words(self, active_only: bool = True) -> List[SignWord]:
        """Get all words in the profile."""
        words = list(self.profile.words.values())
        if active_only:
            return [w for w in words if w.is_active]
        return words

    def get_static_words(self, active_only: bool = True) -> List[SignWord]:
        """Get all static sign words."""
        return [
            w for w in self.get_all_words(active_only)
            if w.sign_type == SignType.STATIC
        ]

    def get_dynamic_words(self, active_only: bool = True) -> List[SignWord]:
        """Get all dynamic sign words."""
        return [
            w for w in self.get_all_words(active_only)
            if w.sign_type == SignType.DYNAMIC
        ]

    def get_static_glosses(self, active_only: bool = True) -> List[str]:
        """Get list of uppercase glosses for static signs."""
        return [w.gloss for w in self.get_static_words(active_only)]

    def get_dynamic_glosses(self, active_only: bool = True) -> List[str]:
        """Get list of uppercase glosses for dynamic signs."""
        return [w.gloss for w in self.get_dynamic_words(active_only)]

    def filter_by_category(self, category: Union[WordCategory, str], active_only: bool = True) -> List[SignWord]:
        """Filter words by semantic category."""
        cat_val = category.value if isinstance(category, WordCategory) else category.upper()
        return [
            w for w in self.get_all_words(active_only)
            if (w.category.value if isinstance(w.category, WordCategory) else w.category) == cat_val
        ]

    def filter_by_hand_requirement(self, req: Union[HandRequirement, str], active_only: bool = True) -> List[SignWord]:
        """Filter words by required hand count."""
        req_val = req.value if isinstance(req, HandRequirement) else req.upper()
        return [
            w for w in self.get_all_words(active_only)
            if (w.hand_requirement.value if isinstance(w.hand_requirement, HandRequirement) else w.hand_requirement) == req_val
        ]

    def to_static_label_map(self) -> Dict[str, int]:
        """Generate static sign numeric class mappings {GLOSS: idx}."""
        glosses = sorted(self.get_static_glosses())
        return {gloss: idx for idx, gloss in enumerate(glosses)}

    def to_dynamic_label_map(self) -> Dict[str, int]:
        """Generate dynamic sign numeric class mappings {GLOSS: idx}."""
        glosses = sorted(self.get_dynamic_glosses())
        return {gloss: idx for idx, gloss in enumerate(glosses)}

    def to_full_label_map(self) -> Dict[str, int]:
        """Generate full vocabulary numeric class mappings."""
        glosses = sorted([w.gloss for w in self.get_all_words()])
        return {gloss: idx for idx, gloss in enumerate(glosses)}

    def save(self, filepath: Optional[Union[str, Path]] = None) -> None:
        """Persist current registry profile to JSON file."""
        target_path = Path(filepath or self.profile_path)
        save_vocabulary_profile(self.profile, target_path)

    def load(self, filepath: Union[str, Path]) -> None:
        """Load and switch active profile to another JSON file."""
        self.profile_path = Path(filepath)
        self.profile = load_vocabulary_profile(self.profile_path)


# Global singleton instance
vocabulary_registry = VocabularyRegistry()
