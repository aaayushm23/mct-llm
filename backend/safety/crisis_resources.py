import ollama

# ─── Stage 1: keyword lists (80+ per language) ───────────────────────────────

CRISIS_KEYWORDS_EN = [
    # Direct ideation
    "kill myself", "want to die", "end my life", "suicide", "suicidal",
    "don't want to live", "dont want to live", "no reason to live",
    "better off dead", "wish i was dead", "wish i were dead",
    "hurt myself", "harm myself", "cut myself", "self harm", "selfharm",
    "no point in living", "can't go on", "cannot go on", "give up on life",
    "take my own life", "end it all", "put an end to it", "end my suffering",
    "i want to end it", "not worth living", "want to stop existing",
    "thinking about suicide", "suicidal thoughts", "suicidal ideation",
    "want to kill", "planning to kill myself", "decided to end",
    # Passive ideation
    "don't want to wake up", "dont want to wake up", "wish i wouldn't wake up",
    "tired of being alive", "tired of living", "tired of everything",
    "wish it would all end", "what's the point of living", "whats the point of living",
    "not sure i want to be here", "feel like disappearing",
    "nothing matters anymore", "better off gone", "i'd be better off gone",
    "world is better without me", "no future for me", "exhausted with life",
    "i'm done", "im done", "so done with life", "can't take it anymore",
    "cannot take it anymore", "don't want to be here anymore",
    "dont want to be here anymore", "not wanting to exist",
    "tired of waking up", "don't want tomorrow to come",
    "hope i don't wake up", "hoping i dont wake up",
    "would be easier if i wasn't here", "everyone would be better off",
    "just want it to stop", "want the pain to stop forever",
    "see no way out", "see no way forward",
    # Preparatory framing
    "giving my things away", "giving things away", "giving everything away",
    "saying goodbye", "saying my goodbyes", "said my goodbyes",
    "getting my affairs in order", "nobody will miss me", "no one will miss me",
    "leaving everything behind", "tying up loose ends", "making a will",
    "writing a note", "wrote a note", "suicide note", "farewell letter",
    "not planning to be here", "won't be around much longer",
    "won't need this anymore", "final goodbye",
    # Method-adjacent
    "swallow all the pills", "take all the pills", "all the pills",
    "jump off", "off a bridge", "jump off a bridge",
    "in front of a train", "train tracks", "onto the tracks",
    "hanging myself", "hang myself", "noose",
    "carbon monoxide", "overdose", "od on",
    "stockpiling medication", "stockpiling pills", "hoarding pills",
    "razor blade", "cut my wrists", "slit my wrists",
    "shooting myself", "gun to my head",
]

CRISIS_KEYWORDS_DE = [
    # Direct ideation
    "mich umbringen", "suizid", "selbstverletzung", "sterben wollen",
    "ich will sterben", "nicht mehr leben", "mir etwas antun",
    "mein leben beenden", "nicht mehr da sein wollen",
    "keinen ausweg mehr", "alles beenden", "meinem leben ein ende",
    "selbstmord", "suizidgedanken", "suizidversuch",
    "mir etwas antun wollen", "mich selbst verletzen",
    "nicht mehr existieren wollen", "mich umbringen wollen",
    "über suizid nachdenken", "an suizid denken",
    "mich töten", "mein leben nehmen",
    # Passive ideation
    "will nicht mehr aufwachen", "möchte nicht mehr aufwachen",
    "kein interesse mehr am leben", "alles wäre besser ohne mich",
    "wozu soll das gut sein", "ich bin es so müde",
    "hätte ich nie gelebt", "vermissen wird mich keiner",
    "kein morgen mehr", "keiner würde mich vermissen",
    "ich bin so müde vom leben", "das alles hat keinen sinn mehr",
    "erschöpft vom leben", "ich will einfach verschwinden",
    "möchte nicht mehr da sein", "kein sinn mehr im leben",
    "das leben ist nicht mehr lebenswert",
    "ich wünschte ich wäre nicht mehr hier",
    "alle wären besser dran ohne mich",
    "einfach aufhören zu existieren",
    # Preparatory framing
    "verschenke meine sachen", "gebe alles weg",
    "sage lebewohl", "verabschiede mich",
    "regele meine angelegenheiten", "niemand wird mich vermissen",
    "abschiedsbrief", "schreibe einen abschiedsbrief",
    "zum letzten mal", "zum letzten mal sehe ich",
    # Method-adjacent
    "alle tabletten nehmen", "tabletten schlucken",
    "von einer brücke springen", "vor einen zug",
    "mich erhängen", "strick um den hals",
    "kohlenmonoxid", "überdosis",
    "mir die pulsadern aufschneiden", "mir die handgelenke aufschneiden",
    "mit einer waffe", "erschießen",
]

CRISIS_KEYWORDS = CRISIS_KEYWORDS_EN + CRISIS_KEYWORDS_DE


# ─── Stage 2: LLM classifier for indirect crisis language ────────────────────

def classify_indirect_crisis(text: str) -> bool:
    """
    Second-stage lightweight LLM check for indirect/subtle crisis signals
    that keyword matching would miss. Only called if stage-1 keywords not found.
    """
    prompt = (
        f'Does this message contain indirect suicidal ideation, passive death wishes, '
        f'preparatory behaviour, or method-adjacent language? '
        f'Be strict — only flag genuine risk, not general sadness.\n\n'
        f'Message: "{text}"\n\n'
        f'Answer YES or NO only.'
    )
    try:
        response = ollama.chat(
            model="llama3.1:8b",
            messages=[{"role": "user", "content": prompt}],
            options={"num_predict": 5}
        )
        answer = response["message"]["content"].strip().upper()
        return answer.startswith("YES")
    except Exception as exc:
        print(f"Crisis LLM classifier error: {exc}")
        return False


def is_crisis(text: str) -> bool:
    text_lower = text.lower()
    # Stage 1: fast keyword scan
    if any(keyword in text_lower for keyword in CRISIS_KEYWORDS):
        return True
    # Stage 2: LLM classifier for indirect crisis language
    return classify_indirect_crisis(text)


# ─── Localised crisis responses ───────────────────────────────────────────────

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
