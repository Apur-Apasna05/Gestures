"""
Vocabulary Profile Serialization and File Loader for Samvaad.

Handles reading and writing JSON-based sign language vocabulary profiles.
"""

import json
import logging
from pathlib import Path
from typing import Union
from backend.vocabulary.models import VocabularyProfile

logger = logging.getLogger(__name__)


def load_vocabulary_profile(filepath: Union[str, Path]) -> VocabularyProfile:
    """
    Load and parse a JSON vocabulary profile file.

    Args:
        filepath: Path to the JSON vocabulary profile.

    Returns:
        VocabularyProfile instance.

    Raises:
        FileNotFoundError: If the profile file does not exist.
        ValueError: If JSON formatting or schema is invalid.
    """
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"Vocabulary profile not found at: {path.resolve()}")

    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        profile = VocabularyProfile.from_dict(data)
        logger.info(
            "Loaded vocabulary profile '%s' (%s) with %d words from %s",
            profile.profile_id,
            profile.language_name,
            len(profile.words),
            path.resolve(),
        )
        return profile
    except json.JSONDecodeError as e:
        raise ValueError(f"Invalid JSON syntax in vocabulary profile {path}: {e}")
    except Exception as e:
        raise ValueError(f"Failed parsing vocabulary profile {path}: {e}")


def save_vocabulary_profile(profile: VocabularyProfile, filepath: Union[str, Path]) -> None:
    """
    Serialize a VocabularyProfile to a formatted JSON file.

    Args:
        profile: VocabularyProfile instance to save.
        filepath: Destination file path.
    """
    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)

    data = profile.to_dict()
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

    logger.info("Saved vocabulary profile '%s' to: %s", profile.profile_id, path.resolve())
