"""
Cautious Linguistic Phrasing and Accessible Text Formatting for Expressions.

Ensures that AI observations avoid psychological certainty (e.g. 'Is angry')
and instead use honest, objective perceptual language ('Appears serious / furrowed').
"""

from typing import Dict
from backend.expression_recognition.models import FacialExpression

CAUTIOUS_EXPRESSION_DESCRIPTIONS: Dict[FacialExpression, str] = {
    FacialExpression.NEUTRAL: "Neutral",
    FacialExpression.QUESTIONING: "Appears questioning (Eyebrows raised)",
    FacialExpression.INTENSE_CONFUSED: "Appears serious / intense (Brows furrowed)",
    FacialExpression.POLITE_SMILING: "Appears polite / smiling",
    FacialExpression.SURPRISED_MOUTHING: "Appears surprised / mouthing",
    FacialExpression.AFFIRMATIVE_NOD: "Appears affirming / nodding",
    FacialExpression.NEGATION_SHAKE: "Appears negating / shaking head",
    FacialExpression.UNCERTAIN: "Uncertain expression",
}


def get_cautious_description(
    expression: FacialExpression,
    confidence: float = 1.0,
    confidence_threshold: float = 0.60,
) -> str:
    """
    Format expression category into honest, cautious language.

    Args:
        expression: FacialExpression enum.
        confidence: Confidence score [0.0, 1.0].
        confidence_threshold: Minimum threshold below which expression is marked Uncertain.

    Returns:
        str: Cautious UI description.
    """
    if confidence < confidence_threshold:
        return "Uncertain expression"
    return CAUTIOUS_EXPRESSION_DESCRIPTIONS.get(expression, "Neutral")
