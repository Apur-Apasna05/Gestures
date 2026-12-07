"""
Sign Language Finger-Spelling Word & Acronym Assembler for Samvaad.

Leverages the Sign Language MNIST dataset CNN to accumulate stream of predicted
letters (A-Y), debounce letter transitions, auto-complete common meeting terms
and technical acronyms (e.g. API, UI, PR, TEAM, PLAN, CODE, BUG, YES, OK), and emit
completed words into the sentence formation pipeline.
"""

import logging
import time
from typing import Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

# Common meeting, tech, and conversational vocabulary dictionary for autocomplete
MEETING_SPELLING_DICTIONARY: List[str] = [
    "API", "UI", "UX", "PR", "DB", "AWS", "OK", "YES", "NO", "AI", "ML",
    "TEAM", "PLAN", "CODE", "BUG", "DEV", "TEST", "DEMO", "DATA", "SYNC",
    "NEXT", "HELP", "TIME", "CALL", "MEET", "USER", "WORK", "GOOD", "DONE",
    "CHAT", "LINK", "DOCS", "PROJ", "TASK", "NOTE", "GOAL", "FEED", "PASS"
]


class SpellingAssembler:
    """
    State machine that turns continuous letter predictions into debounced words.
    """

    def __init__(
        self,
        min_letter_hold_sec: float = 0.40,
        word_commit_pause_sec: float = 1.20,
    ) -> None:
        self.min_letter_hold_sec = min_letter_hold_sec
        self.word_commit_pause_sec = word_commit_pause_sec

        self._candidate_letter: Optional[str] = None
        self._candidate_start_time: float = 0.0
        self._candidate_conf_sum: float = 0.0
        self._candidate_count: int = 0
        self._is_letter_latched: bool = False

        self._assembled_letters: List[str] = []
        self._last_letter_time: float = 0.0

    @property
    def current_word(self) -> str:
        """Current accumulated letters string."""
        return "".join(self._assembled_letters)

    @property
    def suggestions(self) -> List[str]:
        """Prefix autocomplete suggestions based on accumulated letters."""
        prefix = self.current_word.upper()
        if not prefix:
            return []
        matches = [word for word in MEETING_SPELLING_DICTIONARY if word.startswith(prefix) and word != prefix]
        return matches[:4]

    def reset(self) -> None:
        """Reset the assembler."""
        self._candidate_letter = None
        self._candidate_start_time = 0.0
        self._candidate_conf_sum = 0.0
        self._candidate_count = 0
        self._is_letter_latched = False
        self._assembled_letters.clear()
        self._last_letter_time = 0.0

    def backspace(self) -> Optional[str]:
        """Remove the last assembled letter."""
        if self._assembled_letters:
            removed = self._assembled_letters.pop()
            return removed
        return None

    def commit_word(self) -> Optional[str]:
        """Manually or automatically commit the accumulated word."""
        if self._assembled_letters:
            word = "".join(self._assembled_letters)
            self._assembled_letters.clear()
            self._is_letter_latched = False
            self._candidate_letter = None
            return word
        return None

    def update(
        self,
        letter: str,
        confidence: float,
        is_recognized: bool,
        current_time: Optional[float] = None,
    ) -> Tuple[Optional[str], Optional[str]]:
        """
        Process single-frame letter prediction.

        Returns:
            Tuple[new_letter_emitted, completed_word_emitted]:
                - new_letter_emitted: Single char if a letter just latched, else None.
                - completed_word_emitted: Full word if pause timeout was reached, else None.
        """
        now = current_time if current_time is not None else time.time()
        emitted_letter: Optional[str] = None
        emitted_word: Optional[str] = None

        # Check for pause-based word completion
        if self._assembled_letters and (now - self._last_letter_time >= self.word_commit_pause_sec):
            emitted_word = self.commit_word()

        # Handle active letter
        if is_recognized and len(letter) == 1 and letter.isalpha():
            letter_upper = letter.upper()
            if letter_upper == self._candidate_letter:
                self._candidate_conf_sum += confidence
                self._candidate_count += 1
                hold_sec = now - self._candidate_start_time

                if not self._is_letter_latched and hold_sec >= self.min_letter_hold_sec:
                    self._assembled_letters.append(letter_upper)
                    self._is_letter_latched = True
                    self._last_letter_time = now
                    emitted_letter = letter_upper
                    logger.debug("Latched finger-spelled letter: '%s' (Word: '%s')", letter_upper, self.current_word)
            else:
                # Switched to a new letter
                self._candidate_letter = letter_upper
                self._candidate_start_time = now
                self._candidate_conf_sum = confidence
                self._candidate_count = 1
                self._is_letter_latched = False
        else:
            # No letter or hand moved away
            self._candidate_letter = None
            self._is_letter_latched = False

        return emitted_letter, emitted_word
