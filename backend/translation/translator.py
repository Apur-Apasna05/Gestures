"""
Natural Language Translation Engine for Samvaad.

Translates structured sign gloss sequences and multimodal facial expressions
into natural, grammatically fluent English and Hindi.
"""

import logging
from typing import List, Optional

from backend.config.settings import TranslationSettings
from backend.expression_recognition.models import FacialExpression
from backend.multimodal_fusion.models import FusedSemanticToken, SemanticMood, UrgencyLevel
from backend.translation.models import TargetLanguage, TranslationResult
from backend.translation.grammar_rules import GLOSS_GRAMMAR_RULES, GLOSS_LEXICON

logger = logging.getLogger(__name__)


class GlossTranslator:
    """
    Translates sequences of sign language glosses and multimodal expressions into fluent natural language.
    """

    def __init__(self, config: Optional[TranslationSettings] = None) -> None:
        self.config = config or TranslationSettings()

    def translate(
        self,
        glosses: List[str],
        target_language: Optional[TargetLanguage] = None,
        expression: Optional[FacialExpression] = None,
        semantic_mood: Optional[SemanticMood] = None,
        urgency_level: Optional[UrgencyLevel] = None,
        fused_token: Optional[FusedSemanticToken] = None,
    ) -> TranslationResult:
        """
        Translate a sequence of sign glosses into the target spoken language, modulated by facial expressions.

        Args:
            glosses: List of uppercase sign strings (e.g. ["WATER"]).
            target_language: Optional TargetLanguage override.
            expression: Optional FacialExpression modifier.
            semantic_mood: Optional SemanticMood modifier.
            urgency_level: Optional UrgencyLevel modifier.
            fused_token: Optional FusedSemanticToken combining sign + face.

        Returns:
            TranslationResult with natural translated text.
        """
        target = target_language or TargetLanguage(self.config.target_language)

        if not glosses:
            return TranslationResult(
                source_glosses=[],
                raw_gloss_text="",
                target_language=target,
                translated_text="",
                confidence=1.0,
                matched_rule="EMPTY_INPUT",
            )

        clean_glosses = tuple(g.upper().strip() for g in glosses if g.strip())
        raw_text = " ".join(clean_glosses)

        # Extract effective expression and mood
        eff_expr = expression or (fused_token.expression if fused_token else FacialExpression.NEUTRAL)
        eff_mood = semantic_mood or (fused_token.semantic_mood if fused_token else SemanticMood.DECLARATIVE)
        eff_urgency = urgency_level or (fused_token.urgency_level if fused_token else UrgencyLevel.NORMAL)

        # -----------------------------------------------------------------
        # 1. Multimodal Facial Expression Modulation Rules
        # -----------------------------------------------------------------
        # Case A: Questioning / Eyebrows Raised (Interrogative)
        if eff_expr == FacialExpression.QUESTIONING or eff_mood == SemanticMood.INTERROGATIVE:
            if clean_glosses in (("WATER",), ("WATER", "WANT")):
                text = "Would you like some water?" if target == TargetLanguage.ENGLISH else "क्या आपको पानी चाहिए?"
                return TranslationResult(list(clean_glosses), raw_text, target, text, 0.96, "MULTIMODAL_INTERROGATIVE")
            elif clean_glosses in (("HELP",), ("HELP", "NEED")):
                text = "Do you need any assistance?" if target == TargetLanguage.ENGLISH else "क्या आपको किसी मदद की ज़रूरत है?"
                return TranslationResult(list(clean_glosses), raw_text, target, text, 0.96, "MULTIMODAL_INTERROGATIVE")
            elif clean_glosses in (("FOOD",), ("FOOD", "WANT")):
                text = "Would you like something to eat?" if target == TargetLanguage.ENGLISH else "क्या आप कुछ खाना चाहेंगे?"
                return TranslationResult(list(clean_glosses), raw_text, target, text, 0.96, "MULTIMODAL_INTERROGATIVE")
            elif clean_glosses in (("AGREE",), ("YES",)):
                text = "Do you agree with this?" if target == TargetLanguage.ENGLISH else "क्या आप इससे सहमत हैं?"
                return TranslationResult(list(clean_glosses), raw_text, target, text, 0.96, "MULTIMODAL_INTERROGATIVE")
            elif clean_glosses in (("QUESTION",), ("I_ME", "QUESTION")):
                text = "Could I ask a quick question?" if target == TargetLanguage.ENGLISH else "क्या मैं एक छोटा सा प्रश्न पूछ सकता हूँ?"
                return TranslationResult(list(clean_glosses), raw_text, target, text, 0.96, "MULTIMODAL_INTERROGATIVE")
            elif clean_glosses in (("CAN_YOU_HEAR_ME",), ("AUDIO_CHECK",)):
                text = "Can everyone hear me clearly?" if target == TargetLanguage.ENGLISH else "क्या आप सभी मुझे साफ़ सुन पा रहे हैं?"
                return TranslationResult(list(clean_glosses), raw_text, target, text, 0.96, "MULTIMODAL_INTERROGATIVE")
            elif clean_glosses in (("YOU",),):
                text = "What about you?" if target == TargetLanguage.ENGLISH else "आपकी क्या राय है?"
                return TranslationResult(list(clean_glosses), raw_text, target, text, 0.96, "MULTIMODAL_INTERROGATIVE")

        # Case B: Intense / Emergency / Open Mouth / Furrowed Brow
        if eff_urgency == UrgencyLevel.EMERGENCY or eff_expr == FacialExpression.INTENSE_CONFUSED:
            if "HELP" in clean_glosses:
                text = "HELP! EMERGENCY ASSISTANCE NEEDED!" if target == TargetLanguage.ENGLISH else "मदद! आपातकालीन सहायता चाहिए!"
                return TranslationResult(list(clean_glosses), raw_text, target, text, 0.98, "MULTIMODAL_EMERGENCY")
            elif "STOP" in clean_glosses:
                text = "STOP IMMEDIATELY!" if target == TargetLanguage.ENGLISH else "तुरंत रुकिए!"
                return TranslationResult(list(clean_glosses), raw_text, target, text, 0.98, "MULTIMODAL_EMERGENCY")
            elif "DOCTOR" in clean_glosses:
                text = "URGENT! WE NEED A DOCTOR RIGHT NOW!" if target == TargetLanguage.ENGLISH else "आपातकालीन! तुरंत डॉक्टर की आवश्यकता है!"
                return TranslationResult(list(clean_glosses), raw_text, target, text, 0.98, "MULTIMODAL_EMERGENCY")

        # Case C: Polite / Smiling / Warm Enthusiastic
        if eff_expr == FacialExpression.POLITE_SMILING or eff_mood == SemanticMood.ENTHUSIASTIC:
            if clean_glosses in (("HELLO",), ("GOOD_MORNING",)):
                text = "Hello! Wonderful to see you! 😊" if target == TargetLanguage.ENGLISH else "नमस्ते! आपसे मिलकर बहुत प्रसन्नता हुई! 😊"
                return TranslationResult(list(clean_glosses), raw_text, target, text, 0.96, "MULTIMODAL_ENTHUSIASTIC")
            elif clean_glosses in (("THANK_YOU",),):
                text = "Thank you so very much! 😊" if target == TargetLanguage.ENGLISH else "आपका बहुत-बहुत हार्दिक धन्यवाद! 😊"
                return TranslationResult(list(clean_glosses), raw_text, target, text, 0.96, "MULTIMODAL_ENTHUSIASTIC")
            elif clean_glosses in (("YES",), ("AGREE",)):
                text = "Yes, absolutely! 😊" if target == TargetLanguage.ENGLISH else "हाँ, बिल्कुल! 😊"
                return TranslationResult(list(clean_glosses), raw_text, target, text, 0.96, "MULTIMODAL_ENTHUSIASTIC")
            elif clean_glosses in (("GREAT_IDEA",),):
                text = "That sounds like a fantastic idea! 😊" if target == TargetLanguage.ENGLISH else "यह बहुत ही शानदार विचार है! 😊"
                return TranslationResult(list(clean_glosses), raw_text, target, text, 0.96, "MULTIMODAL_ENTHUSIASTIC")

        # -----------------------------------------------------------------
        # 2. Exact Match in Linguistic Grammar Rules Matrix
        # -----------------------------------------------------------------
        if clean_glosses in GLOSS_GRAMMAR_RULES:
            lang_dict = GLOSS_GRAMMAR_RULES[clean_glosses]
            if target in lang_dict:
                translated = lang_dict[target]
                logger.debug("Grammar Match: %s -> '%s'", clean_glosses, translated)
                return TranslationResult(
                    source_glosses=list(clean_glosses),
                    raw_gloss_text=raw_text,
                    target_language=target,
                    translated_text=translated,
                    confidence=1.0,
                    matched_rule="EXACT_GRAMMAR_MATCH",
                )

        # -----------------------------------------------------------------
        # 3. Subsequence / Lexicon-Based Synthesizer Fallback
        # -----------------------------------------------------------------
        translated_words = []
        for g in clean_glosses:
            if g in GLOSS_LEXICON and target in GLOSS_LEXICON[g]:
                translated_words.append(GLOSS_LEXICON[g][target])
            else:
                translated_words.append(g.replace("_", " ").lower())

        if target == TargetLanguage.ENGLISH:
            sent_str = " ".join(translated_words).strip()
            if sent_str:
                sent_str = sent_str[0].upper() + sent_str[1:]
                if not sent_str.endswith((".", "?", "!")):
                    sent_str += "."
        elif target == TargetLanguage.HINDI:
            sent_str = " ".join(translated_words).strip()
            if sent_str and not sent_str.endswith("।") and not sent_str.endswith("?"):
                sent_str += "।"
        else:
            sent_str = " ".join(translated_words)

        logger.debug("Lexicon Fallback: %s -> '%s'", clean_glosses, sent_str)
        return TranslationResult(
            source_glosses=list(clean_glosses),
            raw_gloss_text=raw_text,
            target_language=target,
            translated_text=sent_str,
            confidence=0.85,
            matched_rule="LEXICON_SYNTHESIS",
        )
