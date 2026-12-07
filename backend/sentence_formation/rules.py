"""
Linguistic Structuring and Gloss Formatting Rules for Samvaad.

Converts sequential sign language gloss tokens into natural, readable,
properly punctuated English phrases and sentences.
"""

from typing import Dict, List

GLOSS_TRANSLATION_MAP: Dict[str, str] = {
    "I_ME": "I",
    "YOU": "you",
    "HELLO": "hello",
    "HELLO_WAVE": "hello",
    "GOODBYE": "goodbye",
    "THANK_YOU": "thank you",
    "PLEASE": "please",
    "YES": "yes",
    "NO": "no",
    "HELP": "help",
    "WATER": "water",
    "FOOD": "food",
    "BATHROOM": "bathroom",
    "STOP": "stop",
    "MORE": "more",
    "NAME": "name",
    "HOW": "how",
    "COME_HERE": "come here",
}

QUESTION_GLOSSES = {"HOW", "WHAT", "WHERE", "WHEN", "WHY", "WHO"}
EMERGENCY_GLOSSES = {"HELP", "STOP", "DANGER", "EMERGENCY"}


def format_gloss_sequence(
    glosses: List[str],
    auto_capitalize: bool = True,
    auto_punctuate: bool = True,
) -> str:
    """
    Format a list of sign gloss tokens into a natural sentence.

    Args:
        glosses: List of uppercase gloss tokens (e.g., ["I_ME", "WANT", "WATER", "PLEASE"]).
        auto_capitalize: If True, capitalizes first letter and proper pronouns ("I").
        auto_punctuate: If True, appends appropriate terminal punctuation ('.', '?', '!').

    Returns:
        str: Formatted sentence string (e.g., "I want water please.").
    """
    if not glosses:
        return ""

    tokens: List[str] = []
    has_question = False
    has_emergency = False

    for g in glosses:
        clean_g = g.upper().strip()
        if clean_g in QUESTION_GLOSSES:
            has_question = True
        if clean_g in EMERGENCY_GLOSSES:
            has_emergency = True

        translated = GLOSS_TRANSLATION_MAP.get(clean_g, clean_g.lower())
        tokens.append(translated)

    # Join words
    text = " ".join(tokens).strip()

    if not text:
        return ""

    if auto_capitalize:
        # Capitalize first character
        text = text[0].upper() + text[1:]
        # Ensure pronoun 'i' is always capitalized when isolated
        words_list = text.split(" ")
        capitalized_words = []
        for w in words_list:
            if w.lower() == "i":
                capitalized_words.append("I")
            else:
                capitalized_words.append(w)
        text = " ".join(capitalized_words)

    if auto_punctuate:
        # Check if already has terminal punctuation
        if not text.endswith((".", "?", "!", ",")):
            if has_emergency:
                text += "!"
            elif has_question:
                text += "?"
            else:
                text += "."

    return text
