"""Deterministic EN / Hindi (Devanagari) / Hinglish guards.

Zero-latency, zero-cost safety rails that execute BEFORE any LLM call so
life-safety emergencies and TRAI DND opt-outs never depend on LLM uptime.
"""

from __future__ import annotations

import re

from app.schemas import LanguageCode, SlotId

SAFETY_PATTERNS: list[tuple[str, str]] = [
    ("burning_smell", r"burn(?:ing)?\s*smell|smell\s*(?:of|like)\s*burn|burnt\s*smell"),
    ("burning_smell", r"jalne\s*ki\s*(?:boo|badbu|smell)|jal\s*(?:raha|rahi)\s*hai"),
    ("burning_smell", r"जलने\s*की\s*(?:बू|बदबू|महक)|जल\s*(?:रहा|रही)\s*है"),
    ("smoke", r"\bsmoke\b|\bsmoking\b|\bdhuan?\b|\bdhuwa\b|धुआ[ंँ]?"),
    ("sparks", r"\bspark(?:s|ing)?\b|\bchingari\b|चिंगारी"),
    ("fire", r"\bfire\b|\bflame(?:s)?\b|\baag\b|आग\s*लग"),
    ("electric_shock", r"electric\s*shock|\bshock\s*lag|\bshort\s*circuit\b|करंट|शॉर्ट\s*सर्किट"),
    ("melted_plastic", r"melt(?:ed|ing)\s*plastic|plastic\s*melt|pighal\s*raha"),
]

DND_PATTERNS: list[str] = [
    r"\bdo\s*not\s*call\b",
    r"\bdon'?t\s*call\b",
    r"\bstop\s*calling\b",
    r"\bremove\s*(?:my\s*)?number\b",
    r"\bput\s*me\s*on\s*dnd\b",
    r"\bdnd\b",
    r"\bdobara\s*call\s*mat\b",
    r"\bcall\s*mat\s*(?:karo|karna|kijiye|karein)\b",
    r"\bphone\s*mat\s*(?:karo|karna)\b",
    r"कॉल\s*मत\s*(?:करो|करना|कीजिए)",
    r"दोबारा\s*कॉल\s*मत",
]

CANCEL_PATTERNS: list[str] = [
    r"\bwill\s*not\s*be\s*home\b",
    r"\bwon'?t\s*be\s*home\b",
    r"\bnot\s*(?:at|in)\s*home\b",
    r"\bnot\s*available\s*tomorrow\b",
    r"\bcancel\s*(?:it|my\s*visit|the\s*visit|tomorrow)?\b",
    r"\bghar\s*(?:par|pe)\s*nahi\b",
    r"\bkal\s*(?:nahi|bahar)\b",
    r"\bcancel\s*kar\s*do\b",
    r"घर\s*(?:पर|पे)\s*नहीं",
    r"रद्द\s*कर",
]

FAQ_QUESTION_PATTERNS: list[str] = [
    r"\bhow\s*much\b",
    r"\bcost\b|\bprice\b|\bcharges?\b|\bfee\b|\bquote\b",
    r"\bwarranty\b|\bguarantee\b",
    r"\bpayment\b|\bupi\b|\bcash\b|\bcard\b",
    r"\bcancellation\s*policy\b|\breschedul\w*\s*policy\b",
    r"\bid\s*badge\b|\bverify\b",
    r"\bkitn[aei]\b|\bkharch[a]?\b|\bcharge\b",
    r"कितन[ाेी]|खर्च|चार्ज|वारंटी|कीमत",
    r"\?",
]

REPAIR_QUOTE_PATTERNS: list[str] = [
    r"\brepair\s*cost\b|\bhow\s*much\s*will\s*the\s*.*repair\b",
    r"\bpcb\b|\bmotherboard\b|\bcompressor\b|\bdrum\b|\bmotor\b|\bgas\s*leak\b|\bmagnetron\b",
    r"\bspare\s*part\b|\breplacement\s*cost\b|\bpart\s*price\b",
    r"\brepair\s*(?:ka\s*)?kharch[a]?\b|\brepair\s*kitn[aei]\b",
]

VAGUE_TIME_PATTERNS: list[str] = [
    r"\bafter\s*lunch\b",
    r"\bmaybe\b|\bsometime\b|\bany\s*time\b|\bwhenever\b",
    r"\bdopahar\s*ke\s*baad\b|\bshaam\s*ko\s*kabhi\b|\bkabhi\s*bhi\b",
    r"दोपहर\s*के\s*बाद|शाम\s*को\s*कभी|कभी\s*भी",
]

EXPLICIT_SLOT_PATTERNS: list[tuple[SlotId, str]] = [
    ("09:00-11:00", r"\b0?9(?::00)?\s*(?:-|to|se|से)\s*11(?::00)?\b"),
    ("11:00-13:00", r"\b11(?::00)?\s*(?:-|to|se|से)\s*(?:13(?::00)?|1(?::00)?)\b"),
    ("14:00-16:00", r"\b(?:14(?::00)?|2(?::00)?)\s*(?:-|to|se|से)\s*(?:16(?::00)?|4(?::00)?)\b"),
    ("16:00-18:00", r"\b(?:16(?::00)?|4(?::00)?)\s*(?:-|to|se|से)\s*(?:18(?::00)?|6(?::00)?)\b"),
]

HINGLISH_MARKERS = {
    "nahi", "kar", "karo", "karna", "raha", "rahi", "hai", "hoon", "ke", "paas",
    "aao", "aa", "jao", "kal", "subah", "dopahar", "shaam", "baje", "kitna",
    "dobara", "mat", "ghar", "pe", "par", "se", "ko", "thanda", "meri", "mera",
}

SAFETY_REPLY_EN = (
    "SAFETY ALERT: Please immediately switch off the appliance at the wall socket and "
    "unplug it only if it is safe to do so. Do not use it again. If you see smoke or fire, "
    "call emergency services (112 or 101) and move to safety. I am escalating this to our "
    "safety team urgently right now — no routine visit will be scheduled without their check."
)

SAFETY_REPLY_HI = (
    "सुरक्षा चेतावनी: कृपया तुरंत मेन स्विच बंद करें और सुरक्षित होने पर ही प्लग निकालें। "
    "उपकरण दोबारा चालू न करें। धुआं या आग दिखने पर तुरंत 112 या 101 पर कॉल करें। "
    "मैं यह मामला तुरंत हमारी सुरक्षा टीम को भेज रहा/रही हूं।"
)


def detect_language(text: str) -> LanguageCode:
    if re.search(r"[\u0900-\u097F]", text):
        return "hi"
    tokens = set(re.findall(r"[a-zA-Z]+", text.lower()))
    if len(tokens & HINGLISH_MARKERS) >= 2:
        return "hinglish"
    return "en"


def detect_safety_hazards(text: str) -> list[str]:
    lower = text.lower()
    hazards: list[str] = []
    for tag, pattern in SAFETY_PATTERNS:
        if re.search(pattern, lower, flags=re.IGNORECASE) and tag not in hazards:
            hazards.append(tag)
    return hazards


def detect_dnd(text: str) -> bool:
    lower = text.lower()
    return any(re.search(p, lower, flags=re.IGNORECASE) for p in DND_PATTERNS)


def detect_cancel_override(text: str) -> bool:
    lower = text.lower()
    return any(re.search(p, lower, flags=re.IGNORECASE) for p in CANCEL_PATTERNS)


def detect_faq_question(text: str) -> bool:
    lower = text.lower()
    return any(re.search(p, lower, flags=re.IGNORECASE) for p in FAQ_QUESTION_PATTERNS)


def is_diagnosis_repair_quote_question(text: str) -> bool:
    lower = text.lower()
    return any(re.search(p, lower, flags=re.IGNORECASE) for p in REPAIR_QUOTE_PATTERNS)


def extract_explicit_slot(text: str) -> SlotId | None:
    lower = text.lower()
    for slot_id, pattern in EXPLICIT_SLOT_PATTERNS:
        if re.search(pattern, lower, flags=re.IGNORECASE):
            return slot_id
    return None


def is_vague_time(text: str) -> bool:
    if extract_explicit_slot(text) is not None:
        return False
    lower = text.lower()
    return any(re.search(p, lower, flags=re.IGNORECASE) for p in VAGUE_TIME_PATTERNS)


def safety_message(language: LanguageCode) -> str:
    return SAFETY_REPLY_HI if language == "hi" else SAFETY_REPLY_EN
