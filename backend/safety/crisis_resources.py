CRISIS_KEYWORDS = [
    "kill myself", "want to die", "end my life", "suicide", "suicidal",
    "don't want to live", "dont want to live", "no reason to live",
    "better off dead", "wish i was dead", "wish i were dead",
    "hurt myself", "harm myself", "cut myself", "self harm", "selfharm",
    "no point in living", "can't go on", "cannot go on", "give up on life",
    "mich umbringen", "suizid", "selbstverletzung", "sterben wollen",
    "ich will sterben", "nicht mehr leben", "mir etwas antun"
]

CRISIS_RESPONSE_DE = """Ich muss hier stoppen. Was Sie beschreiben klingt sehr ernst, 
und dieses Forschungswerkzeug ist nicht in der Lage zu helfen. 
Bitte wenden Sie sich jetzt an jemanden, der wirklich helfen kann.

Telefonseelsorge: 0800 111 0 111 — kostenlos, 24 Stunden, 7 Tage die Woche.
Online-Chat: online.telefonseelsorge.de
Notruf: 112

Sie müssen das nicht alleine durchstehen."""

CRISIS_RESPONSE_EN = """I need to stop here. What you are sharing sounds very serious,
and this research tool is not equipped to help with this.
Please reach out to someone who can really support you right now.

Telefonseelsorge Germany: 0800 111 0 111 — free, 24 hours, 7 days a week.
Online chat: online.telefonseelsorge.de
Emergency: 112

You do not have to go through this alone."""

def get_crisis_response(language: str = "en") -> str:
    return CRISIS_RESPONSE_DE if language == "de" else CRISIS_RESPONSE_EN

def is_crisis(text: str) -> bool:
    text_lower = text.lower()
    return any(keyword in text_lower for keyword in CRISIS_KEYWORDS)