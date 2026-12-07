"""
Sign Language Vocabulary Configuration for Samvaad.

Maintains backward-compatible VocabularyConfig class while interfacing with
the structured VocabularyRegistry and JSON profiles.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional

from backend.vocabulary.registry import VocabularyRegistry, vocabulary_registry
from backend.vocabulary.models import SignWord, SignType, HandRequirement, WordCategory

# Default lists: ensure original core signs are preserved at standard indices
ORIGINAL_CORE_STATIC = ["HELLO", "YES", "NO", "WATER", "STOP"]
ORIGINAL_CORE_DYNAMIC = ["HELLO_WAVE", "COME_HERE", "THANK_YOU_DYNAMIC"]

_all_registry_static = [g for g in vocabulary_registry.get_static_glosses() if g not in ORIGINAL_CORE_STATIC]
DEFAULT_STATIC_VOCABULARY = ORIGINAL_CORE_STATIC + _all_registry_static

_all_registry_dynamic = [g for g in vocabulary_registry.get_dynamic_glosses() if g not in ORIGINAL_CORE_DYNAMIC]
DEFAULT_DYNAMIC_VOCABULARY = ORIGINAL_CORE_DYNAMIC + _all_registry_dynamic


@dataclass
class VocabularyConfig:
    """
    Backward-compatible adapter for sign language vocabulary management.
    """

    target_language: str = "ISL_Prototype"  # Target sign language dialect
    static_classes: List[str] = field(
        default_factory=lambda: list(DEFAULT_STATIC_VOCABULARY)
    )
    dynamic_classes: List[str] = field(
        default_factory=lambda: list(DEFAULT_DYNAMIC_VOCABULARY)
    )
    sequence_length_frames: int = 30  # Standard frame count for dynamic sequences (~1.0s at 30fps)
    samples_per_class_target: int = 30  # Default data collection target per class
    registry: VocabularyRegistry = field(default_factory=lambda: vocabulary_registry)

    @property
    def num_static_classes(self) -> int:
        """Total count of registered static sign classes."""
        return len(self.static_classes)

    @property
    def num_dynamic_classes(self) -> int:
        """Total count of registered dynamic sign classes."""
        return len(self.dynamic_classes)

    def get_static_label_map(self) -> Dict[str, int]:
        """Generate static label-to-index mapping."""
        return {label: idx for idx, label in enumerate(self.static_classes)}

    def get_dynamic_label_map(self) -> Dict[str, int]:
        """Generate dynamic label-to-index mapping."""
        return {label: idx for idx, label in enumerate(self.dynamic_classes)}

    def get_inverse_static_label_map(self) -> Dict[int, str]:
        """Generate index-to-static label mapping."""
        return {idx: label for idx, label in enumerate(self.static_classes)}

    def get_inverse_dynamic_label_map(self) -> Dict[int, str]:
        """Generate index-to-dynamic label mapping."""
        return {idx: label for idx, label in enumerate(self.dynamic_classes)}

    def add_static_label(self, label: str, description: str = "") -> bool:
        """Add a static sign label. Returns True if added, False if already present."""
        label_clean = label.upper().strip()
        if label_clean in self.static_classes:
            return False
        self.static_classes.append(label_clean)
        self.registry.add_word(
            SignWord(
                gloss=label_clean,
                display_text=label_clean.capitalize(),
                sign_type=SignType.STATIC,
                description=description,
            )
        )
        return True

    def add_dynamic_label(self, label: str, description: str = "") -> bool:
        """Add a dynamic sign label. Returns True if added, False if already present."""
        label_clean = label.upper().strip()
        if label_clean in self.dynamic_classes:
            return False
        self.dynamic_classes.append(label_clean)
        self.registry.add_word(
            SignWord(
                gloss=label_clean,
                display_text=label_clean.capitalize(),
                sign_type=SignType.DYNAMIC,
                description=description,
            )
        )
        return True

    def add_label(self, label: str, is_dynamic: bool = False, description: str = "") -> None:
        """Add a new gesture class to vocabulary and underlying registry."""
        if is_dynamic:
            self.add_dynamic_label(label, description=description)
        else:
            self.add_static_label(label, description=description)


# Global default configuration instance
vocabulary_config = VocabularyConfig()
