"""
Linguistic Fusion Rules Matrix for Samvaad.

Maps specific combinations of manual signs and facial expressions into enriched
semantic tokens with modified intent, mood, urgency, and punctuation.
"""

from typing import Dict, Optional, Tuple
from backend.expression_recognition.models import FacialExpression
from backend.multimodal_fusion.models import FusedSemanticToken, SemanticMood, UrgencyLevel

# Explicit Multimodal Fusion Rule Matrix
# Key: (SignGloss, FacialExpression) -> (fused_text, intent_label, mood, urgency, punctuation)
FUSION_RULE_MATRIX: Dict[Tuple[str, FacialExpression], Tuple[str, str, SemanticMood, UrgencyLevel, str]] = {
    ("WATER", FacialExpression.QUESTIONING): (
        "Water?",
        "ASK_FOR_WATER",
        SemanticMood.INTERROGATIVE,
        UrgencyLevel.NORMAL,
        "?",
    ),
    ("YOU", FacialExpression.QUESTIONING): (
        "You?",
        "QUESTION_YOU",
        SemanticMood.INTERROGATIVE,
        UrgencyLevel.NORMAL,
        "?",
    ),
    ("HOW", FacialExpression.QUESTIONING): (
        "How are you?",
        "INQUIRE_WELLBEING",
        SemanticMood.INTERROGATIVE,
        UrgencyLevel.NORMAL,
        "?",
    ),
    ("HELP", FacialExpression.INTENSE_CONFUSED): (
        "URGENT HELP!",
        "EMERGENCY_HELP",
        SemanticMood.EMPHATIC,
        UrgencyLevel.EMERGENCY,
        "!",
    ),
    ("STOP", FacialExpression.INTENSE_CONFUSED): (
        "STOP IMMEDIATELY!",
        "EMERGENCY_STOP",
        SemanticMood.EMPHATIC,
        UrgencyLevel.EMERGENCY,
        "!",
    ),
    ("THANK_YOU", FacialExpression.POLITE_SMILING): (
        "Thank you very much!",
        "ENTHUSIASTIC_GRATITUDE",
        SemanticMood.ENTHUSIASTIC,
        UrgencyLevel.NORMAL,
        "!",
    ),
    ("HELLO", FacialExpression.POLITE_SMILING): (
        "Hello! (Warm greeting)",
        "WARM_GREETING",
        SemanticMood.ENTHUSIASTIC,
        UrgencyLevel.NORMAL,
        "!",
    ),
    ("YES", FacialExpression.POLITE_SMILING): (
        "Yes, absolutely!",
        "ENTHUSIASTIC_AGREEMENT",
        SemanticMood.ENTHUSIASTIC,
        UrgencyLevel.NORMAL,
        "!",
    ),
    ("YES", FacialExpression.AFFIRMATIVE_NOD): (
        "Yes, definitely.",
        "CONFIRMED_AGREEMENT",
        SemanticMood.DECLARATIVE,
        UrgencyLevel.NORMAL,
        ".",
    ),
    ("NO", FacialExpression.NEGATION_SHAKE): (
        "No, definitely not.",
        "STRONG_NEGATION",
        SemanticMood.NEGATED,
        UrgencyLevel.NORMAL,
        ".",
    ),
}


def apply_fusion_rule(
    sign_gloss: str,
    expression: FacialExpression,
    sign_confidence: float = 1.0,
    expression_confidence: float = 1.0,
) -> FusedSemanticToken:
    """
    Synthesize manual sign and facial expression into a FusedSemanticToken.

    Args:
        sign_gloss: Uppercase sign label (e.g. "WATER").
        expression: Classified FacialExpression enum.
        sign_confidence: Confidence score of the manual sign.
        expression_confidence: Confidence score of the facial expression.

    Returns:
        FusedSemanticToken: Enriched multimodal token.
    """
    clean_gloss = sign_gloss.upper().strip()
    key = (clean_gloss, expression)

    # 1. Exact Match in Linguistic Rule Matrix
    if key in FUSION_RULE_MATRIX:
        fused_text, intent, mood, urgency, punct = FUSION_RULE_MATRIX[key]
        return FusedSemanticToken(
            sign_gloss=clean_gloss,
            expression=expression,
            sign_confidence=sign_confidence,
            expression_confidence=expression_confidence,
            fused_text=fused_text,
            intent_label=intent,
            semantic_mood=mood,
            urgency_level=urgency,
            punctuation=punct,
        )

    # 2. Generalized Rule: Interrogative Question (Raised Brows)
    if expression == FacialExpression.QUESTIONING:
        display_word = clean_gloss.capitalize()
        return FusedSemanticToken(
            sign_gloss=clean_gloss,
            expression=expression,
            sign_confidence=sign_confidence,
            expression_confidence=expression_confidence,
            fused_text=f"{display_word}?",
            intent_label=f"QUESTION_{clean_gloss}",
            semantic_mood=SemanticMood.INTERROGATIVE,
            urgency_level=UrgencyLevel.NORMAL,
            punctuation="?",
        )

    # 3. Generalized Rule: Emphatic / High Urgency (Furrowed Brows)
    if expression == FacialExpression.INTENSE_CONFUSED and clean_gloss in ("HELP", "STOP", "DANGER", "EMERGENCY"):
        return FusedSemanticToken(
            sign_gloss=clean_gloss,
            expression=expression,
            sign_confidence=sign_confidence,
            expression_confidence=expression_confidence,
            fused_text=f"{clean_gloss}!",
            intent_label=f"URGENT_{clean_gloss}",
            semantic_mood=SemanticMood.EMPHATIC,
            urgency_level=UrgencyLevel.HIGH,
            punctuation="!",
        )

    # 4. Generalized Rule: Enthusiastic / Polite (Smiling)
    if expression == FacialExpression.POLITE_SMILING and clean_gloss in ("THANK_YOU", "HELLO", "PLEASE", "YES"):
        display_word = clean_gloss.replace("_", " ").capitalize()
        return FusedSemanticToken(
            sign_gloss=clean_gloss,
            expression=expression,
            sign_confidence=sign_confidence,
            expression_confidence=expression_confidence,
            fused_text=f"{display_word}!",
            intent_label=f"POLITE_{clean_gloss}",
            semantic_mood=SemanticMood.ENTHUSIASTIC,
            urgency_level=UrgencyLevel.NORMAL,
            punctuation="!",
        )

    # 5. Default Baseline: Standard Declarative Sign
    display_word = clean_gloss.replace("_", " ").capitalize()
    return FusedSemanticToken(
        sign_gloss=clean_gloss,
        expression=expression,
        sign_confidence=sign_confidence,
        expression_confidence=expression_confidence,
        fused_text=display_word,
        intent_label=f"SIGN_{clean_gloss}",
        semantic_mood=SemanticMood.DECLARATIVE,
        urgency_level=UrgencyLevel.NORMAL,
        punctuation=".",
    )
