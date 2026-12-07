"""
Dialogue Context Disambiguation Engine for Samvaad.

Resolves elliptical and context-dependent sign utterances based on recent dialogue history,
preceding partner turns, and active conversation topics.
"""

from typing import Optional, Tuple
from backend.conversation.models import DialogueTurn, ConversationTopic, SpeakerRole


class ContextDisambiguator:
    """
    Applies conversational grounding to interpret signs in their dialogue context.
    """

    @staticmethod
    def disambiguate_sign(
        sign_gloss: str,
        active_topic: ConversationTopic,
        last_turn: Optional[DialogueTurn] = None,
    ) -> Tuple[str, str]:
        """
        Disambiguate a single sign using active conversational context.

        Args:
            sign_gloss: Uppercase sign gloss (e.g. "MORE", "YES", "NO").
            active_topic: Current conversation topic.
            last_turn: The most recent preceding dialogue turn.

        Returns:
            Tuple[str, str]: (disambiguated_text, disambiguated_intent)
        """
        clean_gloss = sign_gloss.upper().strip()
        prev_text = (last_turn.text.lower() if last_turn else "")

        # Case 1: Elliptical "MORE"
        if clean_gloss == "MORE":
            if "water" in prev_text or active_topic == ConversationTopic.NEEDS_REQUEST:
                return "More water, please.", "REQUEST_MORE_WATER"
            elif "food" in prev_text:
                return "More food, please.", "REQUEST_MORE_FOOD"
            return "More, please.", "REQUEST_MORE"

        # Case 2: Affirmative "YES" answering a question
        if clean_gloss == "YES" and last_turn and (last_turn.is_question or prev_text.endswith("?")):
            return "Yes, that is correct.", "AFFIRMATIVE_ANSWER"

        # Case 3: Negative "NO" answering a question
        if clean_gloss == "NO" and last_turn and (last_turn.is_question or prev_text.endswith("?")):
            return "No, that is not correct.", "NEGATIVE_ANSWER"

        # Case 4: Repeated "HELP" in an Emergency Topic
        if clean_gloss == "HELP" and active_topic == ConversationTopic.EMERGENCY_ASSISTANCE:
            return "I urgently need assistance!", "URGENT_EMERGENCY_HELP"

        # Default fallback
        display_word = clean_gloss.replace("_", " ").capitalize()
        return display_word, f"SIGN_{clean_gloss}"
