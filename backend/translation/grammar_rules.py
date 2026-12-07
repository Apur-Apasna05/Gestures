"""
Linguistic Grammar Transformation Rules for Sign-to-Language Generation.

Maps Sign Language gloss sequences (SOV / topic-comment / meeting phrases) into
fluent, natural, professional spoken language in English and Hindi.
"""

from typing import Dict, List, Optional, Tuple
from backend.translation.models import TargetLanguage, LinguisticStyle

# Pattern Rules Matrix
# Key: Tuple of normalized uppercase glosses -> Dict[TargetLanguage, translation_string]
GLOSS_GRAMMAR_RULES: Dict[Tuple[str, ...], Dict[TargetLanguage, str]] = {
    # -------------------------------------------------------------
    # 1. MEETING & PROFESSIONAL CONVERSATION PHRASES
    # -------------------------------------------------------------
    ("START_MEETING",): {
        TargetLanguage.ENGLISH: "Let's begin today's meeting agenda.",
        TargetLanguage.HINDI: "आइए आज की बैठक का एजेंडा शुरू करें।",
    },
    ("GOOD_MORNING", "TEAM"): {
        TargetLanguage.ENGLISH: "Good morning team, let's begin the meeting.",
        TargetLanguage.HINDI: "शुभ प्रभात टीम, आइए बैठक शुरू करें।",
    },
    ("GOOD_MORNING",): {
        TargetLanguage.ENGLISH: "Good morning everyone, hope you're having a productive day.",
        TargetLanguage.HINDI: "शुभ प्रभात आप सभी को, आशा है आपका दिन अच्छा जा रहा है।",
    },
    ("CAN_YOU_HEAR_ME",): {
        TargetLanguage.ENGLISH: "Can everyone hear me clearly?",
        TargetLanguage.HINDI: "क्या आप सभी मुझे साफ़ सुन पा रहे हैं?",
    },
    ("AUDIO_CHECK",): {
        TargetLanguage.ENGLISH: "Doing a quick audio check, can you hear me?",
        TargetLanguage.HINDI: "एक त्वरित ऑडियो जाँच, क्या आप मुझे सुन पा रहे हैं?",
    },
    ("I_ME", "AGREE"): {
        TargetLanguage.ENGLISH: "I completely agree with this proposal.",
        TargetLanguage.HINDI: "मैं इस प्रस्ताव से पूरी तरह सहमत हूँ।",
    },
    ("AGREE",): {
        TargetLanguage.ENGLISH: "I agree with this point.",
        TargetLanguage.HINDI: "मैं इस बात से सहमत हूँ।",
    },
    ("I_ME", "DISAGREE"): {
        TargetLanguage.ENGLISH: "I have a different perspective on this point.",
        TargetLanguage.HINDI: "इस बिंदु पर मेरा दृष्टिकोण अलग है।",
    },
    ("DISAGREE",): {
        TargetLanguage.ENGLISH: "I disagree with this approach.",
        TargetLanguage.HINDI: "मैं इस दृष्टिकोण से असहमत हूँ।",
    },
    ("I_ME", "QUESTION"): {
        TargetLanguage.ENGLISH: "I have a question regarding this item.",
        TargetLanguage.HINDI: "मेरा इस विषय पर एक प्रश्न है।",
    },
    ("QUESTION",): {
        TargetLanguage.ENGLISH: "I have a quick question.",
        TargetLanguage.HINDI: "मेरा एक प्रश्न है।",
    },
    ("PLEASE", "REPEAT"): {
        TargetLanguage.ENGLISH: "Could you please repeat that last point?",
        TargetLanguage.HINDI: "क्या आप कृपया अंतिम बिंदु को दोहरा सकते हैं?",
    },
    ("REPEAT",): {
        TargetLanguage.ENGLISH: "Could you please repeat that?",
        TargetLanguage.HINDI: "कृपया इसे फिर से दोहराएं।",
    },
    ("GREAT_IDEA",): {
        TargetLanguage.ENGLISH: "That sounds like a great idea, let's proceed.",
        TargetLanguage.HINDI: "यह बहुत बढ़िया विचार है, आइए आगे बढ़ें।",
    },
    ("UNDERSTOOD",): {
        TargetLanguage.ENGLISH: "Understood, that makes complete sense.",
        TargetLanguage.HINDI: "समझ गया, यह बिल्कुल स्पष्ट है।",
    },
    ("WHAT_DO_YOU_THINK",): {
        TargetLanguage.ENGLISH: "What do you think about this suggestion?",
        TargetLanguage.HINDI: "इस सुझाव के बारे में आपकी क्या राय है?",
    },
    ("NEXT_TOPIC",): {
        TargetLanguage.ENGLISH: "Let's move on to the next topic on the agenda.",
        TargetLanguage.HINDI: "आइए एजेंडे के अगले विषय पर आगे बढ़ें।",
    },
    ("NEXT",): {
        TargetLanguage.ENGLISH: "Let's move to the next item.",
        TargetLanguage.HINDI: "आइए अगले बिंदु पर चलें।",
    },
    ("SHARE_SCREEN",): {
        TargetLanguage.ENGLISH: "Allow me to share my screen to show the presentation.",
        TargetLanguage.HINDI: "प्रस्तुति दिखाने के लिए मुझे अपनी स्क्रीन साझा करने दें।",
    },
    ("WAIT_MOMENT",): {
        TargetLanguage.ENGLISH: "Please give me a brief moment.",
        TargetLanguage.HINDI: "कृपया मुझे एक संक्षिप्त क्षण का समय दें।",
    },
    ("PROBLEM_ISSUE",): {
        TargetLanguage.ENGLISH: "We have identified a potential blocker that needs attention.",
        TargetLanguage.HINDI: "हमने एक संभावित समस्या की पहचान की है जिस पर ध्यान देने की आवश्यकता है।",
    },
    ("SOLUTION",): {
        TargetLanguage.ENGLISH: "I have a proposed solution for this issue.",
        TargetLanguage.HINDI: "मेरे पास इस समस्या का एक प्रस्तावित समाधान है।",
    },
    ("SCHEDULE_CALL",): {
        TargetLanguage.ENGLISH: "Let's schedule a follow-up discussion on this.",
        TargetLanguage.HINDI: "आइए इस पर एक आगामी चर्चा निर्धारित करें।",
    },
    ("IMPORTANT",): {
        TargetLanguage.ENGLISH: "This is an important point for the team to note.",
        TargetLanguage.HINDI: "यह टीम के लिए ध्यान देने योग्य एक महत्वपूर्ण बिंदु है।",
    },
    ("FINISH_MEETING",): {
        TargetLanguage.ENGLISH: "Thank you everyone for joining today's meeting. Have a great day!",
        TargetLanguage.HINDI: "आज की बैठक में शामिल होने के लिए आप सभी का धन्यवाद। आपका दिन शुभ हो!",
    },

    # -------------------------------------------------------------
    # 2. CORE EVERYDAY & CONVERSATIONAL PHRASES
    # -------------------------------------------------------------
    ("I_ME", "WATER", "WANT"): {
        TargetLanguage.ENGLISH: "I would like some water, please.",
        TargetLanguage.HINDI: "मुझे पानी चाहिए।",
    },
    ("WATER", "WANT"): {
        TargetLanguage.ENGLISH: "I would like some water.",
        TargetLanguage.HINDI: "मुझे पानी चाहिए।",
    },
    ("WATER", "PLEASE"): {
        TargetLanguage.ENGLISH: "Could I please have some water?",
        TargetLanguage.HINDI: "कृपया मुझे पानी दीजिए।",
    },
    ("HOW", "YOU"): {
        TargetLanguage.ENGLISH: "How are you doing today?",
        TargetLanguage.HINDI: "आप कैसे हैं?",
    },
    ("YOU", "NAME", "WHAT"): {
        TargetLanguage.ENGLISH: "What is your name?",
        TargetLanguage.HINDI: "आपका नाम क्या है?",
    },
    ("DOCTOR", "WHERE"): {
        TargetLanguage.ENGLISH: "Where is the doctor?",
        TargetLanguage.HINDI: "डॉक्टर कहाँ हैं?",
    },
    ("HELP", "PLEASE"): {
        TargetLanguage.ENGLISH: "Could you please help me?",
        TargetLanguage.HINDI: "कृपया मेरी सहायता करें।",
    },
    ("I_ME", "HELP", "NEED"): {
        TargetLanguage.ENGLISH: "I need some assistance.",
        TargetLanguage.HINDI: "मुझे मदद की ज़रूरत है।",
    },
    ("THANK_YOU",): {
        TargetLanguage.ENGLISH: "Thank you very much.",
        TargetLanguage.HINDI: "आपका बहुत-बहुत धन्यवाद।",
    },
    ("HELLO",): {
        TargetLanguage.ENGLISH: "Hello, nice to meet you.",
        TargetLanguage.HINDI: "नमस्ते, आपसे मिलकर खुशी हुई।",
    },
    ("GOODBYE",): {
        TargetLanguage.ENGLISH: "Goodbye, have a wonderful day!",
        TargetLanguage.HINDI: "अलविदा, आपका दिन शुभ हो!",
    },
    ("HELP",): {
        TargetLanguage.ENGLISH: "I need help!",
        TargetLanguage.HINDI: "मुझे मदद चाहिए!",
    },
    ("WATER",): {
        TargetLanguage.ENGLISH: "Water, please.",
        TargetLanguage.HINDI: "पानी, कृपया।",
    },
    ("YES",): {
        TargetLanguage.ENGLISH: "Yes, that is correct.",
        TargetLanguage.HINDI: "हाँ, यह सही है।",
    },
    ("NO",): {
        TargetLanguage.ENGLISH: "No, that is not correct.",
        TargetLanguage.HINDI: "नहीं, यह सही नहीं है।",
    },
    ("OK",): {
        TargetLanguage.ENGLISH: "Okay, sounds good.",
        TargetLanguage.HINDI: "ठीक है, बहुत अच्छा।",
    },
    ("NAMASTE",): {
        TargetLanguage.ENGLISH: "Namaste, greetings to everyone.",
        TargetLanguage.HINDI: "नमस्ते, आप सभी का अभिवादन।",
    },
    ("HOUSE",): {
        TargetLanguage.ENGLISH: "House / Office building.",
        TargetLanguage.HINDI: "घर / कार्यालय भवन।",
    },
    ("BOOK",): {
        TargetLanguage.ENGLISH: "Documentation / Reference book.",
        TargetLanguage.HINDI: "दस्तावेज़ / संदर्भ पुस्तक।",
    },
}

# Word-level translation lexicon for fallback synthesis
GLOSS_LEXICON: Dict[str, Dict[TargetLanguage, str]] = {
    # Meeting & Professional
    "START_MEETING": {TargetLanguage.ENGLISH: "start meeting", TargetLanguage.HINDI: "बैठक शुरू"},
    "FINISH_MEETING": {TargetLanguage.ENGLISH: "finish meeting", TargetLanguage.HINDI: "बैठक समाप्त"},
    "GOOD_MORNING": {TargetLanguage.ENGLISH: "good morning", TargetLanguage.HINDI: "शुभ प्रभात"},
    "CAN_YOU_HEAR_ME": {TargetLanguage.ENGLISH: "can you hear me", TargetLanguage.HINDI: "क्या आप मुझे सुन सकते हैं"},
    "AGREE": {TargetLanguage.ENGLISH: "agree", TargetLanguage.HINDI: "सहमत"},
    "DISAGREE": {TargetLanguage.ENGLISH: "disagree", TargetLanguage.HINDI: "असहमत"},
    "QUESTION": {TargetLanguage.ENGLISH: "question", TargetLanguage.HINDI: "प्रश्न"},
    "REPEAT": {TargetLanguage.ENGLISH: "repeat", TargetLanguage.HINDI: "दोहराएं"},
    "GREAT_IDEA": {TargetLanguage.ENGLISH: "great idea", TargetLanguage.HINDI: "बढ़िया विचार"},
    "UNDERSTOOD": {TargetLanguage.ENGLISH: "understood", TargetLanguage.HINDI: "समझ गया"},
    "WHAT_DO_YOU_THINK": {TargetLanguage.ENGLISH: "what do you think", TargetLanguage.HINDI: "आपकी क्या राय है"},
    "NEXT_TOPIC": {TargetLanguage.ENGLISH: "next topic", TargetLanguage.HINDI: "अगला विषय"},
    "SHARE_SCREEN": {TargetLanguage.ENGLISH: "share screen", TargetLanguage.HINDI: "स्क्रीन साझा"},
    "WAIT_MOMENT": {TargetLanguage.ENGLISH: "wait a moment", TargetLanguage.HINDI: "एक पल रुकिए"},
    "PROBLEM_ISSUE": {TargetLanguage.ENGLISH: "issue", TargetLanguage.HINDI: "समस्या"},
    "SOLUTION": {TargetLanguage.ENGLISH: "solution", TargetLanguage.HINDI: "समाधान"},
    "SCHEDULE_CALL": {TargetLanguage.ENGLISH: "schedule call", TargetLanguage.HINDI: "कॉल तय करें"},
    "IMPORTANT": {TargetLanguage.ENGLISH: "important", TargetLanguage.HINDI: "महत्वपूर्ण"},
    "TEAM": {TargetLanguage.ENGLISH: "team", TargetLanguage.HINDI: "टीम"},
    "PROJECT": {TargetLanguage.ENGLISH: "project", TargetLanguage.HINDI: "परियोजना"},
    "PLAN": {TargetLanguage.ENGLISH: "plan", TargetLanguage.HINDI: "योजना"},
    "TIME": {TargetLanguage.ENGLISH: "time", TargetLanguage.HINDI: "समय"},

    # Core & Everyday
    "I_ME": {TargetLanguage.ENGLISH: "I", TargetLanguage.HINDI: "मैं"},
    "YOU": {TargetLanguage.ENGLISH: "you", TargetLanguage.HINDI: "आप"},
    "HELLO": {TargetLanguage.ENGLISH: "hello", TargetLanguage.HINDI: "नमस्ते"},
    "GOODBYE": {TargetLanguage.ENGLISH: "goodbye", TargetLanguage.HINDI: "अलविदा"},
    "THANK_YOU": {TargetLanguage.ENGLISH: "thank you", TargetLanguage.HINDI: "धन्यवाद"},
    "PLEASE": {TargetLanguage.ENGLISH: "please", TargetLanguage.HINDI: "कृपया"},
    "YES": {TargetLanguage.ENGLISH: "yes", TargetLanguage.HINDI: "हाँ"},
    "NO": {TargetLanguage.ENGLISH: "no", TargetLanguage.HINDI: "नहीं"},
    "OK": {TargetLanguage.ENGLISH: "okay", TargetLanguage.HINDI: "ठीक है"},
    "HELP": {TargetLanguage.ENGLISH: "help", TargetLanguage.HINDI: "मदद"},
    "WATER": {TargetLanguage.ENGLISH: "water", TargetLanguage.HINDI: "पानी"},
    "FOOD": {TargetLanguage.ENGLISH: "food", TargetLanguage.HINDI: "खाना"},
    "MORE": {TargetLanguage.ENGLISH: "more", TargetLanguage.HINDI: "और"},
    "STOP": {TargetLanguage.ENGLISH: "stop", TargetLanguage.HINDI: "रुकिए"},
    "WANT": {TargetLanguage.ENGLISH: "want", TargetLanguage.HINDI: "चाहिए"},
    "NEED": {TargetLanguage.ENGLISH: "need", TargetLanguage.HINDI: "ज़रूरत"},
    "DOCTOR": {TargetLanguage.ENGLISH: "doctor", TargetLanguage.HINDI: "डॉक्टर"},
    "HOW": {TargetLanguage.ENGLISH: "how", TargetLanguage.HINDI: "कैसे"},
    "WHAT": {TargetLanguage.ENGLISH: "what", TargetLanguage.HINDI: "क्या"},
    "WHERE": {TargetLanguage.ENGLISH: "where", TargetLanguage.HINDI: "कहाँ"},
    "BATHROOM": {TargetLanguage.ENGLISH: "restroom", TargetLanguage.HINDI: "शौचालय"},
    "NAMASTE": {TargetLanguage.ENGLISH: "namaste", TargetLanguage.HINDI: "नमस्ते"},
    "HOUSE": {TargetLanguage.ENGLISH: "house", TargetLanguage.HINDI: "घर"},
    "BOOK": {TargetLanguage.ENGLISH: "book", TargetLanguage.HINDI: "किताब"},
}
