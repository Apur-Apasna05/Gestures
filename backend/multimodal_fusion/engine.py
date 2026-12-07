"""
Multimodal Fusion Engine for Samvaad.

Synchronizes and fuses continuous streams of hand sign predictions and facial expressions
into enriched semantic tokens and contextual sentences.
"""

import logging
from typing import List, Optional

from backend.config.settings import FusionSettings
from backend.expression_recognition.models import FacialExpression, SmoothedExpression
from backend.gesture_recognition.models import SmoothedPrediction
from backend.sentence_formation.models import BufferedWord
from backend.multimodal_fusion.models import (
    FusedSemanticToken,
    FusedSentence,
    SemanticMood,
    UrgencyLevel,
)
from backend.multimodal_fusion.rules import apply_fusion_rule

logger = logging.getLogger(__name__)


class MultimodalFusionEngine:
    """
    Coordinates simultaneous multimodal sign and expression streams.
    """

    def __init__(self, config: Optional[FusionSettings] = None) -> None:
        self.config = config or FusionSettings()
        self._fused_tokens: List[FusedSemanticToken] = []

    def reset(self) -> None:
        """Clear active fused tokens buffer."""
        self._fused_tokens.clear()

    def fuse_instant(
        self,
        sign_pred: SmoothedPrediction,
        expr_pred: SmoothedExpression,
    ) -> FusedSemanticToken:
        """
        Synthesize instant co-occurring sign and expression into a FusedSemanticToken.

        Args:
            sign_pred: Stabilized SmoothedPrediction from hand recognition.
            expr_pred: Stabilized SmoothedExpression from facial recognition.

        Returns:
            FusedSemanticToken.
        """
        if not self.config.enable_fusion:
            # Fallback to plain sign token
            label = sign_pred.stable_label
            return FusedSemanticToken(
                sign_gloss=label,
                expression=FacialExpression.NEUTRAL,
                sign_confidence=sign_pred.stable_confidence,
                expression_confidence=1.0,
                fused_text=label.capitalize(),
                intent_label=f"SIGN_{label}",
                semantic_mood=SemanticMood.DECLARATIVE,
                urgency_level=UrgencyLevel.NORMAL,
                punctuation=".",
            )

        sign_label = sign_pred.stable_label
        expr_label = expr_pred.stable_expression

        token = apply_fusion_rule(
            sign_gloss=sign_label,
            expression=expr_label,
            sign_confidence=sign_pred.stable_confidence,
            expression_confidence=expr_pred.stable_confidence,
        )

        logger.debug(
            "Fused: Sign '%s' + Expr '%s' -> '%s' [%s]",
            sign_label,
            expr_label.value,
            token.fused_text,
            token.intent_label,
        )
        return token

    def fuse_word(
        self,
        word: BufferedWord,
        expr_pred: SmoothedExpression,
    ) -> FusedSemanticToken:
        """
        Synthesize committed BufferedWord and co-occurring expression into a FusedSemanticToken.
        """
        token = apply_fusion_rule(
            sign_gloss=word.gloss,
            expression=expr_pred.stable_expression,
            sign_confidence=word.confidence,
            expression_confidence=expr_pred.stable_confidence,
        )
        self._fused_tokens.append(token)
        return token

    def format_fused_sentence(self, tokens: Optional[List[FusedSemanticToken]] = None) -> FusedSentence:
        """
        Synthesize a list of fused tokens into a complete formatted sentence.
        """
        active_tokens = tokens if tokens is not None else self._fused_tokens
        if not active_tokens:
            return FusedSentence()

        # Build sentence string
        words_text = [t.fused_text.rstrip(".?!") for t in active_tokens]
        sentence_str = " ".join(words_text).strip()

        # Determine terminal punctuation and overall mood from the tokens
        has_question = any(t.semantic_mood == SemanticMood.INTERROGATIVE for t in active_tokens)
        has_emergency = any(t.urgency_level == UrgencyLevel.EMERGENCY for t in active_tokens)
        has_enthusiastic = any(t.semantic_mood == SemanticMood.ENTHUSIASTIC for t in active_tokens)

        if has_emergency:
            terminal_punct = "!"
            dominant_intent = "EMERGENCY_ALERT"
            urgency = UrgencyLevel.EMERGENCY
        elif has_question:
            terminal_punct = "?"
            dominant_intent = "INQUIRY_QUESTION"
            urgency = UrgencyLevel.NORMAL
        elif has_enthusiastic:
            terminal_punct = "!"
            dominant_intent = "ENTHUSIASTIC_STATEMENT"
            urgency = UrgencyLevel.NORMAL
        else:
            terminal_punct = "."
            dominant_intent = "STATEMENT"
            urgency = UrgencyLevel.NORMAL

        if sentence_str:
            sentence_str = sentence_str[0].upper() + sentence_str[1:]
            if not sentence_str.endswith((".", "?", "!")):
                sentence_str += terminal_punct

        return FusedSentence(
            tokens=list(active_tokens),
            formatted_sentence=sentence_str,
            dominant_intent=dominant_intent,
            overall_urgency=urgency,
        )
