import json
import re
from copy import deepcopy
from typing import Any

import ollama

from backend.config import settings
from backend.llm.rag import retrieve_mct_context
from backend.mct.prompts import MCT_BRAIN_PROMPT
from backend.mct.response_quality import (
    clean_response,
    enforce_spoken_contract,
    get_display_text,
)
from backend.mct.schema import (
    align_analysis_to_phase,
    get_default_session_state,
    normalize_analysis,
    resolve_final_phase,
    update_session_state,
)
from backend.reports.clinical import generate_clinician_handoff_report

OLLAMA_CLIENT = ollama.Client(host=settings.ollama_host)

ACADEMIC_TERMS = {
    "thesis",
    "dissertation",
    "paper",
    "assignment",
    "deadline",
    "supervisor",
    "exam",
    "study",
    "studying",
    "coursework",
    "research",
}

RELATIONSHIP_TERMS = {
    "girlfriend",
    "boyfriend",
    "partner",
    "relationship",
    "sister's place",
    "sisters place",
    "her sister",
    "his sister",
    "miss her",
    "miss him",
    "miss them",
}

RELATIONSHIP_CORRECTIONS = {
    "not my girlfriend",
    "not girlfriend",
    "not about my girlfriend",
    "not about girlfriend",
    "not my boyfriend",
    "not boyfriend",
    "not about my boyfriend",
    "not my partner",
    "not about my partner",
}

FITNESS_TERMS = {
    "workout",
    "workouts",
    "working out",
    "gym",
    "exercise",
    "training",
    "fitness",
    "body",
    "weight",
    "fat",
    "muscle",
    "scale",
    "physique",
    "calories",
    "diet",
    "cutting",
    "bulking",
    "optimal",
    "optimize",
    "optimise",
    "optimizing",
    "optimising",
    "progress",
}

FITNESS_CORRECTIONS = {
    "not my workout",
    "not my workouts",
    "not about workout",
    "not about workouts",
    "not the workout",
    "not the workouts",
    "not about fitness",
    "not about my body",
    "not about weight",
}

ACADEMIC_CORRECTIONS = {
    "not my thesis",
    "not the thesis",
    "not thesis",
    "not about my thesis",
    "not about the thesis",
    "not about thesis",
    "not my dissertation",
    "not the dissertation",
    "not about the dissertation",
}

ACADEMIC_TRIGGER = "thesis or academic work pressure"
RELATIONSHIP_TRIGGER = "partner being away or relationship separation"
FITNESS_TRIGGER = "workouts, body change, or weight progress"


def _extract_json_object(text: str) -> dict[str, Any]:
    if not text:
        raise ValueError("Empty LLM response")

    cleaned = text.strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}")

    if start == -1 or end == -1 or end <= start:
        raise ValueError(f"No JSON object found in response: {text[:250]}")

    return json.loads(cleaned[start : end + 1])


def _build_turn_payload(
    messages: list[dict[str, str]],
    language: str,
    backend_phase: str,
    turn_number: int,
    session_state: dict[str, Any],
    rag_context: str,
) -> str:
    compact_state = {
        key: session_state.get(key)
        for key in [
            "phase",
            "turn_number",
            "presenting_concern",
            "current_focus",
            "formulation_status",
            "dominant_process",
            "secondary_processes",
            "cas_patterns",
            "positive_metacognitive_beliefs",
            "negative_metacognitive_beliefs",
            "coping_behaviours",
            "current_user_emotion",
            "last_technique",
            "awaiting_technique_followup",
            "risk_level",
            "suggested_next_focus",
        ]
    }
    payload = {
        "language": language,
        "backend_current_phase": backend_phase,
        "turn_number": turn_number,
        "current_session_state": compact_state,
        "recent_conversation": messages[-settings.llm_context_turns:],
        "mct_protocol_context": rag_context,
        "task": (
            "Listen to the user, update the MCT formulation, choose one MCT move, "
            "choose a restrained vocal tone, and generate the next spoken response."
        ),
    }
    return json.dumps(payload, ensure_ascii=False)


def _retrieve_context(last_user_msg: str) -> tuple[str, list[str]]:
    try:
        return retrieve_mct_context(last_user_msg)
    except Exception as exc:
        print(f"RAG fallback: {exc}")
        return "", []


def _contains_any(text: str, needles: set[str]) -> bool:
    return any(needle in text for needle in needles)


def _relationship_is_negated(text: str) -> bool:
    clean = text.lower()
    return _contains_any(clean, RELATIONSHIP_CORRECTIONS)


def _academic_is_negated(text: str) -> bool:
    clean = text.lower()
    return _contains_any(clean, ACADEMIC_CORRECTIONS)


def _fitness_is_negated(text: str) -> bool:
    clean = text.lower()
    return _contains_any(clean, FITNESS_CORRECTIONS)


def _has_academic_topic(text: str) -> bool:
    clean = text.lower()
    return _contains_any(clean, ACADEMIC_TERMS) and not _academic_is_negated(clean)


def _has_relationship_topic(text: str) -> bool:
    clean = text.lower()
    return _contains_any(clean, RELATIONSHIP_TERMS) and not _relationship_is_negated(clean)


def _has_fitness_topic(text: str) -> bool:
    clean = text.lower()
    return _contains_any(clean, FITNESS_TERMS) and not _fitness_is_negated(clean)


def _known_focus_from_text(text: str, triggers: list[str] | None = None) -> str:
    clean = text.lower()
    trigger_text = " ".join(triggers or []).lower()
    if _has_academic_topic(clean) or ACADEMIC_TRIGGER in trigger_text:
        return "thesis or academic work"
    if _has_fitness_topic(clean) or FITNESS_TRIGGER in trigger_text:
        return "workouts and body change"
    if _contains_any(clean, {"alone", "lonely", "loneliness"}) or "being alone" in trigger_text:
        return "loneliness"
    if _has_relationship_topic(clean) or RELATIONSHIP_TRIGGER in trigger_text:
        return "relationship situation"
    if _contains_any(clean, {"low mood", "depressed", "sad"}) or "low mood" in trigger_text:
        return "low mood"
    return ""


def _normalise_free_focus_phrase(phrase: str) -> str:
    clean = phrase.lower().strip(" .?!,;:-")
    clean = re.sub(r"\b(?:the|my|this|that)\s+", "", clean, count=1)
    clean = re.split(r"[,.;!?]|\s+but\s+|\s+not\s+|\s+instead\s+", clean)[0]
    clean = re.sub(r"\b(?:thing|stuff|issue|problem)\b", "", clean).strip()
    clean = re.sub(r"\s+", " ", clean)
    if clean in {"", "it", "this", "that", "everything", "anything", "what", "fits", "fit"}:
        return ""
    if _contains_any(clean, {"what can we do", "what should i do", "do about it"}):
        return ""
    return " ".join(clean.split()[:8])


def _free_focus_from_text(text: str) -> str:
    clean = text.lower()
    patterns = [
        r"\b(?:i was talking about|i am talking about|i'm talking about|i mean|i meant|what i mean is|this is about|it is about|it's about)\s+(?P<focus>[^.?!]{3,120})",
        r"\b(?:regarding|around|about|because of|with)\s+(?P<focus>[^.?!]{3,100})",
    ]
    for pattern in patterns:
        match = re.search(pattern, clean)
        if not match:
            continue
        focus = _normalise_free_focus_phrase(match.group("focus"))
        if focus:
            return focus
    return ""


def _explicit_focus_label(text: str, triggers: list[str] | None = None) -> str:
    known = _known_focus_from_text(text, triggers)
    if known:
        return known
    return _free_focus_from_text(text)


def _has_explicit_topic(text: str) -> bool:
    clean = text.lower()
    return bool(_explicit_focus_label(clean))


def _rejects_formulation(text: str) -> bool:
    clean = text.lower()
    rejection_markers = {
        "that's not it",
        "that is not it",
        "not what i mean",
        "not what i meant",
        "you are missing",
        "you're missing",
        "you misunderstood",
        "doesn't make sense",
        "does not make sense",
        "nothing such as",
        "not reviewing",
        "not rumination",
        "not overthinking",
        "not worrying",
    }
    return _contains_any(clean, rejection_markers)


def _is_topic_correction(text: str) -> bool:
    clean = text.lower()
    if _contains_any(
        clean,
        {
            "i was talking about",
            "i am talking about",
            "i'm talking about",
            "not about",
            "not my",
            "not the",
        },
    ):
        return True
    if _rejects_formulation(clean) and _has_explicit_topic(clean):
        return True
    return _has_explicit_topic(clean) and _contains_any(
        clean,
        {"i meant", "i mean", "rather", "instead"},
    )


def _current_focus_label(
    text: str,
    triggers: list[str] | None = None,
    previous_focus: str | None = None,
) -> str:
    explicit = _explicit_focus_label(text, triggers)
    if explicit:
        return explicit
    previous = str(previous_focus or "").strip()
    if previous and (
        _asks_for_help(text) or _is_short_acknowledgement(text) or _continues_previous_focus(text)
    ):
        return previous
    return "this"


def _focus_in_sentence(focus: str) -> str:
    if not focus or focus == "this":
        return "what you are describing"
    if focus == "low mood":
        return "the low mood"
    if focus == "loneliness":
        return "the loneliness"
    if focus == "relationship situation":
        return "the relationship situation"
    if focus == "thesis or academic work":
        return "the thesis pressure"
    if focus == "workouts and body change":
        return "the workout and body-change concern"
    return f"the {focus}"


def _continues_previous_focus(text: str) -> bool:
    clean = text.lower()
    return _contains_any(
        clean,
        {
            "this",
            "that",
            "it",
            "the situation",
            "the problem",
            "the issue",
            "because",
            "that's why",
            "that is why",
        },
    )


def _correction_prefix(text: str, current_focus: str | None = None) -> str:
    if not _is_topic_correction(text):
        return ""
    focus = _current_focus_label(text, previous_focus=current_focus)
    if focus == "this":
        return "Got it; I will stay with the corrected focus. "
    return f"Got it; I will stay with {_focus_in_sentence(focus)}. "


def _contains_non_mct_advice(text: str, last_user_msg: str = "") -> bool:
    clean = text.lower()
    banned = {
        "deep breath",
        "breathe",
        "breathing",
        "relax",
        "calm yourself",
        "email",
        "phone",
        "sleep",
        "exercise",
        "go for a walk",
        "meditate",
        "meditation",
        "one more glance",
        "another glance",
        "check again",
        "checking again",
        "look again",
        "looking again",
    }
    if _has_fitness_topic(last_user_msg):
        banned.discard("exercise")
    return _contains_any(
        clean,
        banned,
    )


def _wants_to_close(text: str) -> bool:
    clean = text.lower()
    return _contains_any(
        clean,
        {
            "that's enough",
            "that is enough",
            "we can stop",
            "i want to stop",
            "end the session",
            "finish the session",
            "nothing else",
            "thank you",
            "thanks",
            "bye",
            "goodbye",
        },
    )


def _asks_for_help(text: str) -> bool:
    clean = text.lower()
    return _contains_any(
        clean,
        {
            "what can we do",
            "what can i do",
            "what do we do",
            "what do i do",
            "what should i do",
            "how do i deal",
            "how should i deal",
            "how can i stop",
            "can we do about it",
            "can i do about it",
            "do about this",
            "help me with",
            "what now",
        },
    )


def _is_short_acknowledgement(text: str) -> bool:
    clean = text.strip().lower().translate(str.maketrans("", "", ",;:")).strip(".!? ")
    return clean in {
        "yes",
        "yeah",
        "yep",
        "true",
        "that's true",
        "that is true",
        "yeah that's true",
        "yeah that is true",
        "yes that's true",
        "yes that is true",
        "right",
        "exactly",
        "i think so",
        "makes sense",
        "that makes sense",
        "that fits",
        "it fits",
        "yeah that fits",
        "yes that fits",
        "yeah i mean that fits",
        "i mean that fits",
    }


def _shows_consolidation(text: str) -> bool:
    clean = text.lower()
    return _contains_any(
        clean,
        {
            "that makes sense",
            "i understand",
            "i see the pattern",
            "i can try",
            "that helps",
            "i feel clearer",
            "clearer now",
            "i have talked enough",
        },
    )


def _has_enough_formulation(previous_state: dict[str, Any]) -> bool:
    return bool(
        previous_state.get("dominant_process") != "unknown"
        and previous_state.get("cas_patterns")
    )


def _infer_process(text: str) -> str:
    clean = text.lower()
    academic_topic = _has_academic_topic(clean)
    fitness_topic = _has_fitness_topic(clean)
    relationship_topic = _has_relationship_topic(clean)
    if fitness_topic and _contains_any(
        clean,
        {
            "body",
            "weight",
            "scale",
            "progress",
            "not changing",
            "not showing",
            "not going down",
            "no significant changes",
            "optimal",
            "optimize",
            "optimise",
            "optimizing",
            "optimising",
            "checking",
            "compare",
            "comparing",
            "mirror",
        },
    ):
        return "checking_reassurance"
    if fitness_topic and _contains_any(
        clean,
        {"why", "trying for so long", "can't stop thinking", "cannot stop thinking", "overthink"},
    ):
        return "rumination"
    if _contains_any(
        clean,
        {
            "worry",
            "worried",
            "what if",
            "anxious",
            "prepare",
            "deadline",
            "fail",
            "failing",
            "will never",
            "never finish",
        },
    ):
        return "worry"
    if _contains_any(
        clean,
        {
            "ruminate",
            "rumination",
            "replay",
            "overthink",
            "why did",
            "depressed",
            "low mood",
            "alone",
            "lonely",
            "loneliness",
            "left me",
            "empty",
        },
    ):
        return "rumination"
    if relationship_topic and _contains_any(
        clean,
        {"girlfriend", "boyfriend", "partner", "left me", "miss her", "miss him", "miss them"},
    ):
        return "rumination"
    if academic_topic and _contains_any(
        clean,
        {"stuck", "can't stop thinking", "cannot stop thinking", "keep thinking", "overthinking"},
    ):
        return "rumination"
    if _contains_any(clean, {"monitor", "scan", "watch for", "checking my body", "threat"}):
        return "threat_monitoring"
    if _contains_any(clean, {"check", "checking", "reassurance", "ask people", "google"}):
        return "checking_reassurance"
    if _contains_any(clean, {"avoid", "avoidance", "push away", "suppress", "distract"}):
        return "avoidance_suppression"
    return "unknown"


def _infer_emotion(text: str) -> str:
    clean = text.lower()
    if _contains_any(clean, {"panic", "spiral", "overwhelmed", "too much"}):
        return "overwhelmed"
    if _contains_any(
        clean,
        {"sad", "grief", "cry", "empty", "depressed", "alone", "lonely", "isolated"},
    ):
        return "sad"
    if _contains_any(clean, {"ashamed", "shame", "embarrassed"}):
        return "ashamed"
    if _contains_any(clean, {"angry", "furious", "irritated"}):
        return "angry"
    if _contains_any(clean, {"anxious", "worry", "worried", "fear", "scared"}):
        return "anxious"
    if _contains_any(clean, {"hopeless", "pointless"}):
        return "hopeless"
    return "unknown"


def _infer_beliefs(text: str) -> tuple[list[str], list[str]]:
    clean = text.lower()
    positive: list[str] = []
    negative: list[str] = []

    if _contains_any(clean, {"helps me", "prepare", "keeps me safe", "need to worry"}):
        positive.append("Worry appears to be linked with preparation or safety.")
    if _has_fitness_topic(clean) and _contains_any(
        clean,
        {"optimize", "optimise", "optimal", "check", "checking", "scale", "progress"},
    ):
        positive.append(
            "Checking or optimizing may be treated as necessary for certainty or progress."
        )
    if _contains_any(clean, {"can't stop", "cannot stop", "uncontrollable", "out of control"}):
        negative.append("Thoughts or worry appear to feel difficult to control.")
    if _contains_any(clean, {"dangerous", "going crazy", "lose control", "harm me"}):
        negative.append("Thoughts appear to be appraised as dangerous or harmful.")
    if _contains_any(clean, {"can't stop thinking", "cannot stop thinking", "stuck"}):
        negative.append("Rumination appears to feel difficult to disengage from.")

    return positive, negative


def _infer_coping(text: str) -> list[str]:
    clean = text.lower()
    behaviours: list[str] = []
    if _contains_any(clean, {"check", "checking"}):
        behaviours.append("checking")
    if _has_fitness_topic(clean) and _contains_any(
        clean,
        {"body", "weight", "scale", "progress", "not changing", "not going down"},
    ):
        behaviours.append("body or progress checking")
    if _has_fitness_topic(clean) and _contains_any(
        clean,
        {"optimal", "optimize", "optimise", "optimizing", "optimising"},
    ):
        behaviours.append("repeated workout optimization")
    if _contains_any(clean, {"reassurance", "ask people"}):
        behaviours.append("reassurance seeking")
    if _contains_any(clean, {"avoid", "avoidance"}):
        behaviours.append("avoidance")
    if _contains_any(clean, {"suppress", "push away"}):
        behaviours.append("thought suppression")
    if _contains_any(clean, {"monitor", "scan", "watch"}):
        behaviours.append("threat monitoring")
    if _contains_any(clean, {"stay in bed", "withdraw", "avoid people", "shut down"}):
        behaviours.append("withdrawal")
    return behaviours


def _infer_triggers(text: str) -> list[str]:
    clean = text.lower()
    triggers: list[str] = []
    if _has_academic_topic(clean):
        triggers.append(ACADEMIC_TRIGGER)
    if _has_relationship_topic(clean):
        triggers.append(RELATIONSHIP_TRIGGER)
    if _has_fitness_topic(clean):
        triggers.append(FITNESS_TRIGGER)
    if _contains_any(clean, {"alone", "lonely", "loneliness"}):
        triggers.append("being alone")
    if _contains_any(clean, {"depressed", "low mood", "sad"}):
        triggers.append("low mood")
    return triggers


def _continues_previous_formulation(
    text: str,
    previous_state: dict[str, Any],
) -> bool:
    previous = str(previous_state.get("dominant_process") or "unknown")
    if previous == "unknown":
        return False

    clean = text.lower()
    if _is_topic_correction(clean):
        return _has_explicit_topic(clean)
    return _contains_any(
        clean,
        {
            "this",
            "that",
            "it",
            "her",
            "him",
            "them",
            "she",
            "he",
            "love",
            "miss",
            "loneliness",
            "alone",
            "because",
            "that's why",
            "that is why",
        },
    ) or _continues_previous_focus(clean)


def _effective_process(last_user_msg: str, previous_state: dict[str, Any]) -> str:
    inferred = _infer_process(last_user_msg)
    if _rejects_formulation(last_user_msg):
        return inferred
    if inferred != "unknown":
        return inferred
    if _is_topic_correction(last_user_msg) and not _known_focus_from_text(last_user_msg):
        return inferred
    previous = str(previous_state.get("dominant_process") or "unknown")
    if previous != "unknown" and (
        _is_short_acknowledgement(last_user_msg)
        or _asks_for_help(last_user_msg)
        or _continues_previous_formulation(last_user_msg, previous_state)
    ):
        return previous
    return inferred


def _build_cas_pattern(
    dominant_process: str,
    triggers: list[str],
    coping_behaviours: list[str],
    last_user_msg: str,
    previous_state: dict[str, Any],
    current_focus: str = "",
) -> str:
    focus = current_focus or _known_focus_from_text(last_user_msg, triggers)
    if dominant_process == "rumination":
        trigger_text = ", ".join(triggers) if triggers else "an identified trigger"
        if focus == "workouts and body change":
            return (
                "Trigger (workouts, body change, or weight progress) appears to pull "
                "attention into repeated why/what-next thinking about progress."
            )
        return (
            f"Trigger ({trigger_text}) appears to pull attention into rumination "
            "or meaning-making about the situation."
        )
    if dominant_process == "worry":
        return "User described worry that appears to pull attention into future threat simulation."
    if dominant_process == "checking_reassurance":
        if focus == "workouts and body change":
            return (
                "Trigger (workouts, body change, or weight progress) appears to pull "
                "attention into checking, comparing, or repeated optimization."
            )
        return "User described checking or reassurance seeking as part of the CAS loop."
    if dominant_process == "threat_monitoring":
        return "User described threat monitoring or scanning as part of the CAS loop."
    if dominant_process == "avoidance_suppression":
        return "User described avoidance or suppression as part of the CAS loop."
    if _is_short_acknowledgement(last_user_msg) and previous_state.get("cas_patterns"):
        return "Participant acknowledged the previously mapped CAS pattern."
    return "User described distress, but the CAS process was not fully specified."


def _attention_pattern_for_process(dominant_process: str, coping_behaviours: list[str]) -> str:
    if dominant_process == "rumination":
        return "Attention appears to narrow onto internal reviewing, meaning-making, or self-focused monitoring."
    if dominant_process == "worry":
        return "Attention appears pulled toward possible future threat and attempts to mentally prepare."
    if dominant_process == "checking_reassurance":
        return "Attention appears pulled toward checking, comparing, or seeking certainty."
    if coping_behaviours:
        return "Attention appears pulled toward monitoring or checking."
    return ""


def _carried_list(
    current_items: list[str],
    previous_state: dict[str, Any],
    key: str,
    last_user_msg: str,
) -> list[str]:
    if current_items:
        return current_items
    if _rejects_formulation(last_user_msg):
        return current_items
    if _is_topic_correction(last_user_msg):
        return current_items
    if _asks_for_help(last_user_msg) and not _has_explicit_topic(last_user_msg):
        return current_items
    if (
        _is_short_acknowledgement(last_user_msg)
        or _continues_previous_formulation(last_user_msg, previous_state)
    ):
        previous = previous_state.get(key)
        if isinstance(previous, list):
            return [str(item) for item in previous if str(item).strip()]
    return current_items


def _resolve_current_focus(
    last_user_msg: str,
    triggers: list[str],
    previous_state: dict[str, Any],
) -> str:
    explicit = _explicit_focus_label(last_user_msg, triggers)
    if explicit:
        return explicit

    previous_focus = str(previous_state.get("current_focus") or "").strip()
    if previous_focus and not _rejects_formulation(last_user_msg) and (
        _asks_for_help(last_user_msg)
        or _is_short_acknowledgement(last_user_msg)
        or _continues_previous_formulation(last_user_msg, previous_state)
    ):
        return previous_focus

    inferred = _known_focus_from_text(last_user_msg, triggers)
    return inferred


def _formulation_status(last_user_msg: str) -> str:
    if _rejects_formulation(last_user_msg):
        return "rejected"
    if _is_topic_correction(last_user_msg):
        return "corrected"
    if _is_short_acknowledgement(last_user_msg):
        return "accepted"
    return "provisional"


def _phase_intent(
    last_user_msg: str,
    backend_phase: str,
    turn_number: int,
    previous_state: dict[str, Any],
    dominant_process: str,
) -> str:
    if _wants_to_close(last_user_msg) or (
        turn_number >= 6
        and _shows_consolidation(last_user_msg)
        and _has_enough_formulation(previous_state)
    ):
        return "reflection"

    if (
        _asks_for_help(last_user_msg)
        and turn_number >= 3
        and (dominant_process != "unknown" or _has_enough_formulation(previous_state))
    ):
        return "intervention"

    if (
        backend_phase == "assessment"
        and turn_number >= 4
        and (dominant_process != "unknown" or _has_enough_formulation(previous_state))
        and _is_short_acknowledgement(last_user_msg)
    ):
        return "intervention"

    return backend_phase


def _assessment_move(
    turn_number: int,
    dominant_process: str,
    positive_beliefs: list[str],
    negative_beliefs: list[str],
    coping_behaviours: list[str],
    previous_state: dict[str, Any],
    last_user_msg: str,
) -> str:
    if _rejects_formulation(last_user_msg):
        return "cas_mapping" if dominant_process != "unknown" else "process_reflection"
    if turn_number <= 1:
        return "assessment_opening"
    if _asks_for_help(last_user_msg) and dominant_process != "unknown":
        return "cas_mapping"
    if positive_beliefs or negative_beliefs:
        return "metacognitive_belief_exploration"
    if dominant_process != "unknown" or coping_behaviours:
        if previous_state.get("cas_patterns") and turn_number >= 3:
            return "metacognitive_belief_exploration"
        return "cas_mapping"
    return "process_reflection"


def _intervention_move(
    dominant_process: str,
    previous_state: dict[str, Any],
    last_user_msg: str = "",
) -> tuple[str, str, bool, bool]:
    if _rejects_formulation(last_user_msg) or _is_topic_correction(last_user_msg):
        move = "cas_mapping" if dominant_process != "unknown" else "process_reflection"
        return move, "none", False, False
    if previous_state.get("awaiting_technique_followup") and not _is_topic_correction(
        last_user_msg
    ):
        return "technique_followup", "technique_followup", False, False
    if dominant_process == "worry":
        return "worry_postponement", "worry_postponement", True, True
    if dominant_process == "threat_monitoring":
        return "attention_training", "attention_training", True, True
    if dominant_process in {"rumination", "checking_reassurance"}:
        return "detached_mindfulness", "detached_mindfulness", True, True
    return "process_reflection", "none", False, False


def _analysis_from_text(
    last_user_msg: str,
    language: str,
    backend_phase: str,
    turn_number: int,
    previous_state: dict[str, Any],
) -> tuple[dict[str, Any], str]:
    dominant_process = _effective_process(last_user_msg, previous_state)
    user_emotion = _infer_emotion(last_user_msg)
    positive_beliefs, negative_beliefs = _infer_beliefs(last_user_msg)
    triggers = _carried_list(
        _infer_triggers(last_user_msg),
        previous_state,
        "triggers",
        last_user_msg,
    )
    coping_behaviours = _carried_list(
        _infer_coping(last_user_msg),
        previous_state,
        "coping_behaviours",
        last_user_msg,
    )
    current_focus = _resolve_current_focus(last_user_msg, triggers, previous_state)
    formulation_status = _formulation_status(last_user_msg)

    intended_phase = _phase_intent(
        last_user_msg=last_user_msg,
        backend_phase=backend_phase,
        turn_number=turn_number,
        previous_state=previous_state,
        dominant_process=dominant_process,
    )
    phase = resolve_final_phase(
        backend_phase=backend_phase,
        llm_phase_recommendation=intended_phase,
        turn_number=turn_number,
        risk_level="none",
    )

    if phase == "assessment":
        mct_move = _assessment_move(
            turn_number=turn_number,
            dominant_process=dominant_process,
            positive_beliefs=positive_beliefs,
            negative_beliefs=negative_beliefs,
            coping_behaviours=coping_behaviours,
            previous_state=previous_state,
            last_user_msg=last_user_msg,
        )
        technique = "none"
        introduced = False
        awaiting_followup = False
    elif phase == "reflection":
        mct_move = "reflection_summary"
        technique = "relapse_reflection"
        introduced = False
        awaiting_followup = False
    else:
        mct_move, technique, introduced, awaiting_followup = _intervention_move(
            dominant_process=dominant_process,
            previous_state=previous_state,
            last_user_msg=last_user_msg,
        )

    if user_emotion in {"sad", "ashamed", "hopeless"}:
        voice_tone = "gentle"
    elif user_emotion == "overwhelmed":
        voice_tone = "grounded"
    elif mct_move in {"cas_mapping", "metacognitive_belief_exploration"}:
        voice_tone = "curious"
    else:
        voice_tone = "warm" if language != "de" else "gentle"

    cas_pattern = _build_cas_pattern(
        dominant_process=dominant_process,
        triggers=triggers,
        coping_behaviours=coping_behaviours,
        last_user_msg=last_user_msg,
        previous_state=previous_state,
        current_focus=current_focus,
    )
    attention_pattern = _attention_pattern_for_process(
        dominant_process=dominant_process,
        coping_behaviours=coping_behaviours,
    )
    if not attention_pattern and (
        _is_short_acknowledgement(last_user_msg) or _asks_for_help(last_user_msg)
    ):
        attention_pattern = str(previous_state.get("attention_pattern") or "")

    if formulation_status == "rejected":
        report_note = (
            "Participant corrected the formulation; the system stepped back to remap "
            f"the current focus as {current_focus or 'not clearly specified'}."
        )
    elif _asks_for_help(last_user_msg) and dominant_process != "unknown":
        report_note = (
            "Participant asked for a concrete next step after the CAS pattern had "
            f"been mapped as {dominant_process.replace('_', ' ')}."
        )
    elif _is_short_acknowledgement(last_user_msg) and previous_state.get("cas_patterns"):
        report_note = "Participant agreed with the previously mapped CAS pattern."
    elif (
        _continues_previous_formulation(last_user_msg, previous_state)
        and previous_state.get("cas_patterns")
    ):
        report_note = "Participant elaborated on the previously mapped CAS pattern."
    else:
        report_note = cas_pattern

    if formulation_status == "rejected":
        alliance_note = "Participant rejected the prior formulation; response repaired the focus before continuing."
    elif mct_move in {"detached_mindfulness", "worry_postponement", "attention_training"}:
        alliance_note = "Response moved from formulation into a brief MCT technique."
    elif mct_move in {"cas_mapping", "metacognitive_belief_exploration"}:
        alliance_note = "Response mapped the thinking process rather than repeatedly asking for content."
    elif mct_move == "technique_followup":
        alliance_note = "Response reviewed the effect of the previous MCT technique."
    else:
        alliance_note = "Response used a brief, process-focused MCT stance."

    analysis = normalize_analysis(
        {
            "presenting_concern": last_user_msg[:180],
            "current_focus": current_focus,
            "formulation_status": formulation_status,
            "dominant_process": dominant_process,
            "secondary_processes": [],
            "cas_patterns": [cas_pattern],
            "triggers": triggers,
            "positive_metacognitive_beliefs": positive_beliefs,
            "negative_metacognitive_beliefs": negative_beliefs,
            "coping_behaviours": coping_behaviours,
            "attention_pattern": attention_pattern,
            "user_emotion": user_emotion,
            "phase_recommendation": phase,
            "mct_move": mct_move,
            "next_mct_move": _next_focus_for_move(mct_move),
            "technique_selected": technique,
            "technique_introduced_this_turn": introduced,
            "awaiting_technique_followup": awaiting_followup,
            "risk_level": "none",
            "report_note": report_note,
            "alliance_note": alliance_note,
            "suggested_next_focus": _next_focus_for_move(mct_move),
            "voice_tone": voice_tone,
            "confidence": 0.75 if dominant_process != "unknown" else 0.55,
        },
        phase,
    )
    return align_analysis_to_phase(analysis, phase), phase


def _next_focus_for_move(mct_move: str) -> str:
    if mct_move == "worry_postponement":
        return "test whether worry can be delayed without solving the content"
    if mct_move == "detached_mindfulness":
        return "practice noticing the trigger thought without engaging it"
    if mct_move == "attention_training":
        return "strengthen flexible external attention"
    if mct_move == "technique_followup":
        return "review what happened when the user tried the previous technique"
    if mct_move == "reflection_summary":
        return "consolidate the CAS pattern and next-session focus"
    return "clarify the metacognitive beliefs maintaining the CAS pattern"


def _response_directive(mct_move: str, phase: str, language: str) -> str:
    if mct_move in {"assessment_opening", "cas_mapping", "metacognitive_belief_exploration"}:
        return (
            "Reflect one observed process, then ask one short process question. "
            "Do not stack questions."
        )
    if mct_move == "technique_followup":
        return "Briefly check the effect of the previous technique with one short follow-up question."
    if mct_move == "worry_postponement":
        return (
            "Offer a tiny worry-postponement experiment for this moment. "
            "Do not end with a question."
        )
    if mct_move == "detached_mindfulness":
        return (
            "Offer a tiny detached mindfulness instruction: notice the thought as a mental event "
            "and do not work on it. Do not end with a question."
        )
    if mct_move == "attention_training":
        return (
            "Offer a short attention-training instruction using external sounds or the room. "
            "Do not end with a question."
        )
    if mct_move == "situational_attention_refocusing":
        return "Suggest refocusing attention in the situation. Do not end with a question."
    if mct_move == "reflection_summary" or phase == "reflection":
        return (
            "Summarize the pattern and close the session calmly. "
            "Do not ask a new question."
        )
    if language == "de":
        return "Reflektieren Sie kurz das Muster und geben Sie eine klare nachste Beobachtung. Keine Frage erzwingen."
    return "Briefly reflect the pattern and give one clear next observation. Do not force a question."


def _fast_prompt(
    last_user_msg: str,
    language: str,
    analysis: dict[str, Any],
    phase: str,
    previous_assistant: str = "",
) -> list[dict[str, str]]:
    if language == "de":
        language_rule = "Respond in German."
    else:
        language_rule = "Respond in English."

    focus_label = _current_focus_label(
        last_user_msg,
        analysis.get("triggers"),
        analysis.get("current_focus"),
    )
    topic_rule = (
        "The user's current focus appears to be "
        f"{_focus_in_sentence(focus_label)}. "
        "If that focus is not explicit in the current user message, speak about the thinking process without naming a life topic. "
        "If the user corrects or rejects the formulation, accept the correction immediately, drop the old label, and remap before any technique."
    )
    system = (
        "You are a local Metacognitive Therapy-informed voice companion. "
        "You are not a therapist or diagnostic system. "
        "Stay with the process of thinking, not the truth of thought content. "
        "Return only the spoken response, no JSON, no markdown."
    )
    user = (
        f"{language_rule} Phase: {phase}. "
        f"MCT move: {analysis['mct_move'].replace('_', ' ')}. "
        f"Dominant process: {analysis['dominant_process'].replace('_', ' ')}. "
        f"Current focus: {analysis.get('current_focus') or 'not clear'}. "
        f"Formulation status: {analysis.get('formulation_status') or 'provisional'}. "
        f"Tone: {analysis['voice_tone']}. "
        "Use 1 or 2 short spoken sentences. "
        f"Therapeutic action: {_response_directive(analysis['mct_move'], phase, language)} "
        "Do not begin with 'It sounds like' or 'It seems like'. "
        "Do not say vague phrases such as 'some patterns in your thoughts and experiences'. "
        f"{topic_rule} "
        "Use only the process the user stated; do not add examples like email, phone, sleep, or exercise unless the user mentioned them. "
        "Do not reassure, diagnose, advise, or debate whether the worry is true. "
        f"Previous assistant wording to avoid repeating: {previous_assistant[:220] or 'none'}. "
        f"Process formulation for internal use only: {'; '.join(analysis.get('cas_patterns') or [])}. "
        f"User said: {last_user_msg}"
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def _last_assistant_message(messages: list[dict[str, str]]) -> str:
    for message in reversed(messages):
        if message.get("role") == "assistant":
            return message.get("content", "")
    return ""


def _is_repetitive_or_vague_response(text: str) -> bool:
    clean = get_display_text(text).lower().strip()
    vague_markers = {
        "it sounds like",
        "it seems like",
        "some patterns in your thoughts and experiences",
        "noticing some patterns",
        "acknowledging a pattern",
        "pattern in your thoughts",
        "patterns in your thoughts",
    }
    return any(marker in clean for marker in vague_markers)


def _contains_unearned_topic(response_text: str, last_user_msg: str) -> bool:
    response = get_display_text(response_text).lower()
    user = last_user_msg.lower()
    stale_academic = _contains_any(
        response,
        {"thesis", "dissertation", "academic work", "deadline"},
    )
    stale_relationship = _contains_any(
        response,
        {"girlfriend", "boyfriend", "partner", "relationship separation"},
    )
    stale_loneliness = _contains_any(response, {"loneliness", "being alone"})
    stale_fitness = _contains_any(
        response,
        {"workout", "workouts", "gym", "fitness", "body-change", "body change", "weight"},
    )

    if _academic_is_negated(user) and stale_academic:
        return True
    if _relationship_is_negated(user) and stale_relationship:
        return True
    if _fitness_is_negated(user) and stale_fitness:
        return True
    if _has_academic_topic(user) and (stale_relationship or stale_loneliness):
        return True
    if _has_relationship_topic(user) and stale_academic:
        return True
    if _has_fitness_topic(user) and (stale_academic or stale_relationship or stale_loneliness):
        return True
    if _asks_for_help(user) and not _has_explicit_topic(user):
        return stale_academic or stale_relationship or stale_loneliness or stale_fitness
    return False


def _needs_move_repair(text: str, analysis: dict[str, Any], phase: str) -> bool:
    clean = get_display_text(text).lower().strip()
    if analysis.get("formulation_status") == "rejected":
        if any(marker in clean for marker in {"reviewing", "re-evaluating", "reevaluating"}):
            return True
        if not any(marker in clean for marker in {"got it", "drop that label", "stay with", "corrected"}):
            return True
    if _is_repetitive_or_vague_response(text):
        return True
    if analysis["mct_move"] == "assessment_opening" and analysis["dominant_process"] == "rumination":
        if "what's one thing" in clean or "what is one thing" in clean:
            return True
        if not any(marker in clean for marker in {"review", "meaning", "solve", "rumination", "thinking"}):
            return True
    if analysis["mct_move"] == "assessment_opening" and analysis["dominant_process"] == "checking_reassurance":
        if not any(marker in clean for marker in {"check", "compare", "monitor", "certainty", "progress", "optimiz"}):
            return True
    if analysis["mct_move"] == "cas_mapping" and analysis["dominant_process"] == "rumination":
        if not any(marker in clean for marker in {"replay", "analyze", "review", "monitor"}):
            return True
    if analysis["mct_move"] == "cas_mapping" and analysis["dominant_process"] == "checking_reassurance":
        if not any(marker in clean for marker in {"check", "compare", "monitor", "certainty", "progress", "optimiz"}):
            return True
    if analysis["mct_move"] == "metacognitive_belief_exploration":
        if not any(marker in clean for marker in {"hope", "useful", "solve", "gain", "protect", "certainty", "progress"}):
            return True
    if analysis["mct_move"] == "detached_mindfulness" and (
        "let it pass" in clean or "without judgment" in clean or "attachment" in clean
    ):
        return True
    if analysis["mct_move"] == "technique_followup" and (
        "how did you feel" in clean or "i helped you" in clean
    ):
        return True
    if analysis["mct_move"] == "technique_followup":
        if not any(marker in clean for marker in {"observe", "changed", "pull", "notice"}):
            return True
    if phase == "assessment" and (
        "try to let go" in clean
        or "focus on something else" in clean
        or "simply acknowledge" in clean
    ):
        return True
    return False


def _too_similar_response(response_text: str, previous_assistant: str) -> bool:
    current_words = {
        word
        for word in get_display_text(response_text).lower().replace("?", "").replace(".", "").split()
        if len(word) > 4
    }
    previous_words = {
        word
        for word in get_display_text(previous_assistant).lower().replace("?", "").replace(".", "").split()
        if len(word) > 4
    }
    if len(current_words) < 6 or len(previous_words) < 6:
        return False
    overlap = len(current_words & previous_words) / max(1, len(current_words))
    return overlap >= 0.62


def run_fast_mct_brain(
    messages: list[dict[str, str]],
    language: str,
    backend_phase: str,
    turn_number: int,
    session_state: dict[str, Any],
) -> dict[str, Any]:
    previous_state = deepcopy(session_state or get_default_session_state())
    last_user_msg = ""
    for message in reversed(messages):
        if message.get("role") == "user":
            last_user_msg = message.get("content", "")
            break
    previous_assistant = _last_assistant_message(messages)

    analysis, final_phase = _analysis_from_text(
        last_user_msg=last_user_msg,
        language=language,
        backend_phase=backend_phase,
        turn_number=turn_number,
        previous_state=previous_state,
    )

    try:
        response = OLLAMA_CLIENT.chat(
            model=settings.llm_model,
            messages=_fast_prompt(
                last_user_msg,
                language,
                analysis,
                final_phase,
                previous_assistant=previous_assistant,
            ),
            think=False,
            keep_alive=settings.ollama_keep_alive,
            options={
                "num_ctx": 2048,
                "num_predict": settings.llm_fast_num_predict,
                "temperature": 0.25,
                "top_p": 0.85,
            },
        )
        response_text = response["message"]["content"].strip()
    except Exception as exc:
        print(f"Fast MCT response fallback triggered: {exc}")
        response_text = _move_repair_response(
            language=language,
            final_phase=final_phase,
            mct_move=analysis["mct_move"],
            dominant_process=analysis["dominant_process"],
            last_user_msg=last_user_msg,
            current_focus=analysis.get("current_focus"),
        )

    if analysis["mct_move"] in {
        "worry_postponement",
        "detached_mindfulness",
        "attention_training",
        "situational_attention_refocusing",
    } and _contains_non_mct_advice(response_text, last_user_msg):
        response_text = _move_repair_response(
            language=language,
            final_phase=final_phase,
            mct_move=analysis["mct_move"],
            dominant_process=analysis["dominant_process"],
            last_user_msg=last_user_msg,
            current_focus=analysis.get("current_focus"),
        )
    elif (
        _contains_unearned_topic(response_text, last_user_msg)
        or _needs_move_repair(response_text, analysis, final_phase)
        or _too_similar_response(
            response_text,
            previous_assistant,
        )
    ):
        response_text = _move_repair_response(
            language=language,
            final_phase=final_phase,
            mct_move=analysis["mct_move"],
            dominant_process=analysis["dominant_process"],
            last_user_msg=last_user_msg,
            current_focus=analysis.get("current_focus"),
        )

    cleaned_response = clean_response(
        response_text,
        voice_tone=analysis["voice_tone"],
        language=language,
    )
    cleaned_response = enforce_spoken_contract(
        cleaned_response,
        language=language,
        mct_move=analysis["mct_move"],
        risk_level=analysis["risk_level"],
    )

    updated_state = update_session_state(
        previous_state=previous_state,
        analysis=analysis,
        final_phase=final_phase,
        turn_number=turn_number,
    )

    print(
        "MCT fast brain "
        f"phase={final_phase} process={analysis['dominant_process']} "
        f"move={analysis['mct_move']} tone={analysis['voice_tone']} "
        f"risk={analysis['risk_level']}"
    )

    return {
        "response_text": cleaned_response,
        "display_text": get_display_text(cleaned_response),
        "analysis": analysis,
        "session_state": updated_state,
        "phase": final_phase,
        "rag_chunks": [],
    }


def _fallback_analysis(
    language: str,
    backend_phase: str,
    risk_level: str = "none",
) -> dict[str, Any]:
    return normalize_analysis(
        {
            "dominant_process": "unknown",
            "phase_recommendation": backend_phase,
            "mct_move": "process_reflection",
            "next_mct_move": "clarify what the mind does with the feeling",
            "technique_selected": "none",
            "technique_introduced_this_turn": False,
            "awaiting_technique_followup": False,
            "risk_level": risk_level,
            "report_note": (
                "The system used a fallback response because structured local "
                "LLM reasoning was unavailable."
            ),
            "alliance_note": "Fallback kept the turn process-focused and brief.",
            "voice_tone": "gentle" if language == "de" else "warm",
            "confidence": 0.15,
        },
        backend_phase,
    )


def _phase_repair_response(language: str, final_phase: str) -> str:
    if language == "de":
        if final_phase == "reflection":
            return (
                "Wir konnen festhalten, welches Muster heute sichtbar wurde. "
                "Was nehmen Sie aus dieser Beobachtung mit?"
            )
        return (
            "Ich hore, wie viel Arbeit Ihr Denken gerade investiert. "
            "Bevor wir eine Technik auswahlen, lassen Sie uns das Muster genauer erfassen: "
            "Was passiert mit Ihrer Aufmerksamkeit direkt nach diesem Gedanken?"
        )

    if final_phase == "reflection":
        return (
            "We can hold on to the pattern that became visible today. "
            "What do you take from noticing it?"
        )
    return (
        "I hear how much work your mind is doing here. "
        "Before choosing a technique, let us map the pattern more clearly: "
        "what happens in your attention right after that thought appears?"
    )


def _process_target_phrase(dominant_process: str, focus: str) -> str:
    if dominant_process == "checking_reassurance":
        if focus == "workouts and body change":
            return "the checking, comparing, or optimization loop around progress"
        return "the checking or certainty-seeking loop"
    if dominant_process == "worry":
        return "the worry process"
    if dominant_process == "threat_monitoring":
        return "the monitoring loop"
    if dominant_process == "avoidance_suppression":
        return "the avoidance or suppression response"
    if dominant_process == "rumination":
        if focus == "workouts and body change":
            return "the repeated why-or-what-next thinking around progress"
        return "the reviewing or meaning-making loop"
    return "what your mind does next"


def _move_repair_response(
    language: str,
    final_phase: str,
    mct_move: str,
    dominant_process: str = "unknown",
    last_user_msg: str = "",
    current_focus: str | None = None,
) -> str:
    focus = _current_focus_label(last_user_msg, previous_focus=current_focus)
    focus_text = _focus_in_sentence(focus)
    correction = _correction_prefix(last_user_msg, current_focus)
    target = _process_target_phrase(dominant_process, focus)
    rejected = _rejects_formulation(last_user_msg)
    if language == "de":
        if mct_move == "worry_postponement":
            return (
                "Lassen Sie die Sorge bis zu einem festgelegten Sorgefenster warten "
                "und richten Sie die Aufmerksamkeit fur den Moment zuruck in den Raum."
            )
        if mct_move == "detached_mindfulness":
            return (
                "Behandeln Sie den Gedanken kurz als mentales Ereignis und lassen "
                "Sie ihn da sein, ohne ihn weiter zu bearbeiten."
            )
        if mct_move == "attention_training":
            return (
                "Lenken Sie die Aufmerksamkeit kurz auf zwei Gerausche um Sie herum "
                "und lassen Sie innere Signale im Hintergrund."
            )
        if final_phase == "reflection":
            return (
                "Wir konnen hier pausieren: sichtbar wurde vor allem, wie Aufmerksamkeit "
                "und Denken in ein wiederholtes Muster geraten."
            )
        return _phase_repair_response(language, final_phase)

    if rejected:
        return (
            f"Got it; let us drop that label and stay with {focus_text}. "
            "When that concern shows up, does attention move into checking, comparing, optimizing, or pulling away?"
        )
    if mct_move == "assessment_opening" and dominant_process == "checking_reassurance":
        return (
            f"{correction}I hear the frustration in {focus_text}. "
            "When progress does not show, does attention go toward checking, comparing, or trying to optimize again?"
        )
    if mct_move == "assessment_opening" and dominant_process == "rumination":
        return (
            f"{correction}I hear how much weight {focus_text} has right now. When it shows up, "
            "does your mind start reviewing what it means or trying to solve why it is there?"
        )
    if mct_move == "cas_mapping" and dominant_process == "checking_reassurance":
        return (
            f"{correction}The pattern I want to test is not the content itself; it is {target}. "
            "Is that closer to what happens after the trigger?"
        )
    if mct_move == "cas_mapping" and dominant_process == "rumination":
        return (
            f"{correction}The pattern I want to check is {target}: "
            "attention gets hooked, then the mind starts trying to answer it. Does that fit, or am I missing the target?"
        )
    if mct_move == "metacognitive_belief_exploration" and dominant_process == "checking_reassurance":
        return (
            f"{correction}That gives us a target: {target}. "
            "What does checking or optimizing seem to promise it will give you?"
        )
    if mct_move == "metacognitive_belief_exploration" and dominant_process == "rumination":
        question = (
            "What does that thinking seem to promise it will solve?"
            if focus == "workouts and body change"
            else "What does your mind seem to hope that reviewing will solve?"
        )
        return (
            f"{correction}That gives us a target: {target}. "
            f"{question}"
        )
    if mct_move == "process_reflection" and dominant_process == "rumination":
        return (
            "That gives us useful information: the target is not the whole story, "
            "it is the loop that starts around the trigger."
        )
    if mct_move == "technique_followup":
        return (
            "Notice whether leaving the thought unanswered changed the pull of the loop, "
            "even slightly. What did you observe?"
        )
    if mct_move == "worry_postponement":
        return (
            "Let the worry wait until a chosen worry window, and bring attention "
            "back to the room for this moment."
        )
    if mct_move == "detached_mindfulness":
        if dominant_process == "rumination":
            return (
                "Here is the first MCT step: name the trigger as a rumination trigger, "
                "then leave it unanswered for twenty seconds while attention rests on sounds in the room."
            )
        return (
            "Treat the thought as a mental event for a moment and let it be there "
            "without working on it."
        )
    if mct_move == "attention_training":
        return (
            "Shift attention briefly to two sounds around you and let inner signals "
            "sit in the background."
        )
    if final_phase == "reflection":
        return (
            "We can pause here: the main pattern is how attention and thinking "
            "get pulled into a repeated loop."
        )
    return _phase_repair_response(language, final_phase)


def fallback_turn_result(
    language: str,
    backend_phase: str,
    turn_number: int,
    previous_state: dict[str, Any],
    rag_chunk_ids: list[str],
) -> dict[str, Any]:
    response = (
        "Ich mochte Sie nicht mit einer schnellen Antwort abspeisen. "
        "Lassen Sie uns bei dem Muster bleiben: Was macht Ihr Denken mit diesem Gefuhl, sobald es auftaucht?"
        if language == "de"
        else "I do not want to rush past what you are describing. "
        "Let us stay with the pattern: what does your mind do with that feeling when it shows up?"
    )
    analysis = _fallback_analysis(language, backend_phase)
    final_phase = backend_phase
    updated_state = update_session_state(previous_state, analysis, final_phase, turn_number)
    cleaned = enforce_spoken_contract(
        clean_response(response, analysis["voice_tone"], language),
        language=language,
        mct_move=analysis["mct_move"],
        risk_level=analysis["risk_level"],
    )

    return {
        "response_text": cleaned,
        "display_text": get_display_text(cleaned),
        "analysis": analysis,
        "session_state": updated_state,
        "phase": final_phase,
        "rag_chunks": rag_chunk_ids,
    }


def run_mct_brain(
    messages: list[dict[str, str]],
    language: str = "en",
    backend_phase: str = "assessment",
    turn_number: int = 1,
    session_state: dict[str, Any] | None = None,
) -> dict[str, Any]:
    previous_state = deepcopy(session_state or get_default_session_state())

    if settings.fast_turn_mode:
        return run_fast_mct_brain(
            messages=messages,
            language=language,
            backend_phase=backend_phase,
            turn_number=turn_number,
            session_state=previous_state,
        )

    last_user_msg = ""
    for message in reversed(messages):
        if message.get("role") == "user":
            last_user_msg = message.get("content", "")
            break

    rag_context, rag_chunk_ids = _retrieve_context(last_user_msg)
    user_payload = _build_turn_payload(
        messages=messages,
        language=language,
        backend_phase=backend_phase,
        turn_number=turn_number,
        session_state=previous_state,
        rag_context=rag_context,
    )

    try:
        response = OLLAMA_CLIENT.chat(
            model=settings.llm_model,
            messages=[
                {"role": "system", "content": MCT_BRAIN_PROMPT},
                {"role": "user", "content": user_payload},
            ],
            think=False,
            format="json",
            keep_alive=settings.ollama_keep_alive,
            options={
                "num_ctx": settings.llm_num_ctx,
                "num_predict": settings.llm_num_predict,
                "temperature": 0.28,
                "top_p": 0.9,
            },
        )

        parsed = _extract_json_object(response["message"]["content"])
        analysis = normalize_analysis(parsed.get("analysis", {}), backend_phase)
        final_phase = resolve_final_phase(
            backend_phase=backend_phase,
            llm_phase_recommendation=analysis["phase_recommendation"],
            turn_number=turn_number,
            risk_level=analysis["risk_level"],
        )
        raw_move = analysis["mct_move"]
        analysis = align_analysis_to_phase(analysis, final_phase)
        response_text = parsed.get("response", "")
        if raw_move != analysis["mct_move"]:
            response_text = _phase_repair_response(language, final_phase)
        elif _contains_unearned_topic(response_text, last_user_msg) or _needs_move_repair(
            response_text,
            analysis,
            final_phase,
        ):
            response_text = _move_repair_response(
                language=language,
                final_phase=final_phase,
                mct_move=analysis["mct_move"],
                dominant_process=analysis["dominant_process"],
                last_user_msg=last_user_msg,
                current_focus=analysis.get("current_focus"),
            )

        cleaned_response = clean_response(
            response_text,
            voice_tone=analysis["voice_tone"],
            language=language,
        )
        cleaned_response = enforce_spoken_contract(
            cleaned_response,
            language=language,
            mct_move=analysis["mct_move"],
            risk_level=analysis["risk_level"],
        )

        updated_state = update_session_state(
            previous_state=previous_state,
            analysis=analysis,
            final_phase=final_phase,
            turn_number=turn_number,
        )

        print(
            "MCT brain "
            f"phase={final_phase} process={analysis['dominant_process']} "
            f"move={analysis['mct_move']} tone={analysis['voice_tone']} "
            f"risk={analysis['risk_level']}"
        )

        return {
            "response_text": cleaned_response,
            "display_text": get_display_text(cleaned_response),
            "analysis": analysis,
            "session_state": updated_state,
            "phase": final_phase,
            "rag_chunks": rag_chunk_ids,
        }

    except Exception as exc:
        print(f"MCT brain fallback triggered: {exc}")
        return fallback_turn_result(
            language=language,
            backend_phase=backend_phase,
            turn_number=turn_number,
            previous_state=previous_state,
            rag_chunk_ids=rag_chunk_ids,
        )


def get_llm_response(
    messages: list,
    language: str = "en",
    phase: str = "assessment",
) -> tuple[str, list[str]]:
    result = run_mct_brain(
        messages=messages,
        language=language,
        backend_phase=phase,
        turn_number=1,
        session_state=get_default_session_state(),
    )
    return result["response_text"], result["rag_chunks"]


def generate_mct_session_report(
    session_id: str,
    turns: list[dict[str, Any]],
    session_state: dict[str, Any],
    turn_analysis: list[dict[str, Any]] | None = None,
    language: str = "en",
) -> str:
    return generate_clinician_handoff_report(
        session_id=session_id,
        turns=turns,
        session_state=session_state,
        turn_analysis=turn_analysis or [],
        language=language,
    )


def generate_fallback_report(
    session_id: str,
    turns: list[dict[str, Any]],
    session_state: dict[str, Any],
    turn_analysis: list[dict[str, Any]],
) -> str:
    total_turns = len(turns)
    final_phase = session_state.get("phase", "unknown")
    dominant_process = session_state.get("dominant_process", "unknown")
    risk_level = session_state.get("risk_level", "none")

    def bullet(items: list[str]) -> str:
        if not items:
            return "- Not clearly observed in the available session data."
        return "\n".join(f"- {item}" for item in items)

    notes = session_state.get("session_summary_notes", [])
    techniques = session_state.get("techniques_introduced", [])
    evidence = [
        f"Turn {item.get('turn_number')}: {item.get('report_note')}"
        for item in turn_analysis
        if item.get("report_note")
    ]

    return f"""# MCT Session Report

## 1. Session Metadata
- Session ID: {session_id}
- Total logged turns: {total_turns}
- Final phase: {final_phase}
- Risk summary: {risk_level}

## 2. Presenting Concern
{session_state.get("presenting_concern") or "Not clearly observed in the available session data."}

## 3. MCT Formulation
The available session state suggests a possible Cognitive Attentional Syndrome pattern involving: {dominant_process}. This should be reviewed against the transcript before clinical use.

## 4. Dominant CAS Processes
{bullet(session_state.get("cas_patterns", []))}

## 5. Positive Metacognitive Beliefs
{bullet(session_state.get("positive_metacognitive_beliefs", []))}

## 6. Negative Metacognitive Beliefs
{bullet(session_state.get("negative_metacognitive_beliefs", []))}

## 7. MCT Techniques and Therapeutic Moves Used
{bullet(techniques)}

## 8. Participant Response to Interventions
{bullet(session_state.get("emotional_shift_notes", []))}

## 9. Safety and Risk Notes
Risk level recorded by the system: {risk_level}.

## 10. Suggested Next-Session Focus
{session_state.get("suggested_next_focus") or "Continue clarifying the metacognitive beliefs maintaining worry or rumination."}

## 11. Evidence Notes
{bullet(evidence or notes)}

## 12. Limitations
This is an AI-generated research/support summary. It is not a diagnosis, not a clinical opinion, and should be reviewed by a qualified professional if used clinically.
"""
