"""
Vocabulary Data Models and Taxonomy for Samvaad.

Defines structured representations for sign words, movement taxonomy,
handedness constraints, and multilingual vocabulary profiles.
"""

from dataclasses import dataclass, field, asdict
from enum import Enum
from typing import Dict, List, Optional


class SignType(str, Enum):
    """Classification of sign by temporal dynamics."""

    STATIC = "STATIC"  # Fixed hand shape held in a single pose
    DYNAMIC = "DYNAMIC"  # Sign characterized by movement over time
    COMPOUND = "COMPOUND"  # Multi-segment sign combining poses or words


class HandRequirement(str, Enum):
    """Handedness requirement for executing the sign."""

    ONE_HAND = "ONE_HAND"  # Dominant hand only
    TWO_HANDS = "TWO_HANDS"  # Symmetrical or asymmetrical two-hand sign
    EITHER = "EITHER"  # Can be performed with either left or right hand


class WordCategory(str, Enum):
    """Semantic domain of the vocabulary word."""

    GREETINGS = "GREETINGS"
    NEEDS = "NEEDS"
    RESPONSES = "RESPONSES"
    EMERGENCY = "EMERGENCY"
    PRONOUNS = "PRONOUNS"
    QUESTIONS = "QUESTIONS"
    COURTESY = "COURTESY"
    ACTIONS = "ACTIONS"
    NUMBERS = "NUMBERS"
    GENERAL = "GENERAL"


@dataclass
class SignWord:
    """
    Structured representation of an individual sign language word / gloss.
    """

    gloss: str  # Unique uppercase identifier (e.g., "HELLO", "THANK_YOU", "WATER")
    display_text: str  # Human-readable presentation (e.g., "Hello", "Thank You", "Water")
    sign_type: SignType = SignType.STATIC
    hand_requirement: HandRequirement = HandRequirement.ONE_HAND
    category: WordCategory = WordCategory.GENERAL
    description: str = ""
    language: str = "ISL"  # Language / dialect identifier (e.g., "ISL", "ASL", "BSL")
    aliases: List[str] = field(default_factory=list)
    is_active: bool = True
    metadata: Dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        """Serialize SignWord to dictionary."""
        return {
            "gloss": self.gloss.upper().strip(),
            "display_text": self.display_text,
            "sign_type": self.sign_type.value if isinstance(self.sign_type, SignType) else self.sign_type,
            "hand_requirement": (
                self.hand_requirement.value
                if isinstance(self.hand_requirement, HandRequirement)
                else self.hand_requirement
            ),
            "category": self.category.value if isinstance(self.category, WordCategory) else self.category,
            "description": self.description,
            "language": self.language,
            "aliases": self.aliases,
            "is_active": self.is_active,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "SignWord":
        """Deserialize dictionary into SignWord instance."""
        sign_type = SignType(data.get("sign_type", SignType.STATIC.value))
        hand_req = HandRequirement(data.get("hand_requirement", HandRequirement.ONE_HAND.value))
        cat = WordCategory(data.get("category", WordCategory.GENERAL.value))

        return cls(
            gloss=data["gloss"].upper().strip(),
            display_text=data.get("display_text", data["gloss"].capitalize()),
            sign_type=sign_type,
            hand_requirement=hand_req,
            category=cat,
            description=data.get("description", ""),
            language=data.get("language", "ISL"),
            aliases=data.get("aliases", []),
            is_active=data.get("is_active", True),
            metadata=data.get("metadata", {}),
        )


@dataclass
class VocabularyProfile:
    """
    Complete vocabulary dictionary container for a target sign language.
    """

    profile_id: str  # Unique profile identifier (e.g., "isl_core")
    language_name: str  # Full name (e.g., "Indian Sign Language")
    language_code: str = "ISL"
    version: str = "1.0.0"
    description: str = ""
    words: Dict[str, SignWord] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "profile_id": self.profile_id,
            "language_name": self.language_name,
            "language_code": self.language_code,
            "version": self.version,
            "description": self.description,
            "words": [w.to_dict() for w in self.words.values()],
        }

    @classmethod
    def from_dict(cls, data: dict) -> "VocabularyProfile":
        words_list = data.get("words", [])
        words_dict = {}
        for w_data in words_list:
            word = SignWord.from_dict(w_data)
            words_dict[word.gloss] = word

        return cls(
            profile_id=data.get("profile_id", "default_profile"),
            language_name=data.get("language_name", "Sign Language"),
            language_code=data.get("language_code", "ISL"),
            version=data.get("version", "1.0.0"),
            description=data.get("description", ""),
            words=words_dict,
        )
