from copy import deepcopy
from typing import Any


VALID_PHASES = {"assessment", "intervention", "reflection"}

VALID_TECHNIQUES = {
    "none",
    "metacognitive_questioning",
    "detached_mindfulness",
    "worry_postponement",
    "attention_training",
    "situational_attention_refocusing",
    "technique_followup",
    "relapse_reflection",
}

VALID_MCT_MOVES = {
    "assessment_opening",
    "process_reflection",
    "cas_mapping",
    "metacognitive_belief_exploration",
    "detached_mindfulness",
    "worry_postponement",
    "attention_training",
    "situational_attention_refocusing",
    "technique_followup",
    "reflection_summary",
    "safety_redirect",
}

ASSESSMENT_MOVES = {
    "assessment_opening",
    "process_reflection",
    "cas_mapping",
    "metacognitive_belief_exploration",
    "safety_redirect",
}

INTERVENTION_MOVES = {
    "process_reflection",
    "cas_mapping",
    "metacognitive_belief_exploration",
    "detached_mindfulness",
    "worry_postponement",
    "attention_training",
    "situational_attention_refocusing",
    "technique_followup",
    "safety_redirect",
}

REFLECTION_MOVES = {
    "reflection_summary",
    "process_reflection",
    "technique_followup",
    "safety_redirect",
}

VALID_PROCESSES = {
    "unknown",
    "worry",
    "rumination",
    "threat_monitoring",
    "checking_reassurance",
    "avoidance_suppression",
    "mixed",
}

VALID_RISK_LEVELS = {
    "none",
    "mild_distress",
    "elevated",
    "crisis",
}

VALID_USER_EMOTIONS = {
    "unknown",
    "neutral",
    "anxious",
    "sad",
    "angry",
    "ashamed",
    "overwhelmed",
    "hopeless",
    "relieved",
    "hopeful",
    "engaged",
}

VALID_VOICE_TONES = {
    "neutral",
    "warm",
    "gentle",
    "curious",
    "concerned",
    "grounded",
    "encouraging",
}

VALID_TECHNIQUE_RESPONSES = {
    "unknown",
    "helpful",
    "neutral",
    "difficult",
    "resisted",
    "not_applicable",
}

VALID_FORMULATION_STATUSES = {
    "unformulated",
    "provisional",
    "accepted",
    "corrected",
    "rejected",
}


DEFAULT_SESSION_STATE = {
    "phase": "assessment",
    "turn_number": 0,
    "presenting_concern": "",
    "current_focus": "",
    "formulation_status": "unformulated",
    "dominant_process": "unknown",
    "secondary_processes": [],
    "cas_patterns": [],
    "triggers": [],
    "positive_metacognitive_beliefs": [],
    "negative_metacognitive_beliefs": [],
    "coping_behaviours": [],
    "attention_pattern": "",
    "current_user_emotion": "unknown",
    "emotional_shift_notes": [],
    "techniques_introduced": [],
    "last_technique": "none",
    "awaiting_technique_followup": False,
    "last_mct_move": "assessment_opening",
    "last_voice_tone": "warm",
    "risk_level": "none",
    "safety_flags": [],
    "session_summary_notes": [],
    "therapeutic_alliance_notes": [],
    "suggested_next_focus": "",
    "report_ready_events": [],
}


def get_default_session_state() -> dict[str, Any]:
    return deepcopy(DEFAULT_SESSION_STATE)


def safe_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [str(v).strip() for v in value if str(v).strip()]
    if isinstance(value, str) and value.strip():
        return [value.strip()]
    return []


def dedupe_keep_order(items: list[str], limit: int = 16) -> list[str]:
    seen = set()
    out: list[str] = []
    for item in items:
        clean = str(item).strip()
        if not clean:
            continue
        key = clean.lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(clean)
        if len(out) >= limit:
            break
    return out


def clamp_choice(value: Any, valid: set[str], default: str) -> str:
    if not isinstance(value, str):
        return default
    clean = value.strip().lower()
    return clean if clean in valid else default


def safe_bool(value: Any, default: bool = False) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        clean = value.strip().lower()
        if clean in {"true", "1", "yes", "on"}:
            return True
        if clean in {"false", "0", "no", "off"}:
            return False
    return default


def clamp_confidence(value: Any) -> float:
    try:
        number = float(value)
        return max(0.0, min(1.0, number))
    except Exception:
        return 0.5


def normalize_analysis(analysis: dict[str, Any], fallback_phase: str) -> dict[str, Any]:
    if not isinstance(analysis, dict):
        analysis = {}

    normalized = {
        "dominant_process": clamp_choice(
            analysis.get("dominant_process"), VALID_PROCESSES, "unknown"
        ),
        "secondary_processes": [
            process
            for process in safe_list(analysis.get("secondary_processes"))
            if process in VALID_PROCESSES and process != "unknown"
        ],
        "cas_patterns": dedupe_keep_order(safe_list(analysis.get("cas_patterns"))),
        "triggers": dedupe_keep_order(safe_list(analysis.get("triggers"))),
        "positive_metacognitive_beliefs": dedupe_keep_order(
            safe_list(analysis.get("positive_metacognitive_beliefs"))
        ),
        "negative_metacognitive_beliefs": dedupe_keep_order(
            safe_list(analysis.get("negative_metacognitive_beliefs"))
        ),
        "coping_behaviours": dedupe_keep_order(
            safe_list(analysis.get("coping_behaviours"))
        ),
        "attention_pattern": str(analysis.get("attention_pattern") or "").strip(),
        "presenting_concern": str(analysis.get("presenting_concern") or "").strip(),
        "current_focus": str(analysis.get("current_focus") or "").strip()[:140],
        "formulation_status": clamp_choice(
            analysis.get("formulation_status"),
            VALID_FORMULATION_STATUSES,
            "provisional",
        ),
        "user_emotion": clamp_choice(
            analysis.get("user_emotion"), VALID_USER_EMOTIONS, "unknown"
        ),
        "emotional_shift": str(analysis.get("emotional_shift") or "").strip(),
        "phase_recommendation": clamp_choice(
            analysis.get("phase_recommendation"), VALID_PHASES, fallback_phase
        ),
        "mct_move": clamp_choice(
            analysis.get("mct_move"), VALID_MCT_MOVES, "process_reflection"
        ),
        "next_mct_move": str(analysis.get("next_mct_move") or "").strip(),
        "technique_selected": clamp_choice(
            analysis.get("technique_selected"), VALID_TECHNIQUES, "none"
        ),
        "technique_introduced_this_turn": safe_bool(
            analysis.get("technique_introduced_this_turn"), False
        ),
        "awaiting_technique_followup": safe_bool(
            analysis.get("awaiting_technique_followup"), False
        ),
        "user_response_to_last_technique": clamp_choice(
            analysis.get("user_response_to_last_technique"),
            VALID_TECHNIQUE_RESPONSES,
            "unknown",
        ),
        "risk_level": clamp_choice(
            analysis.get("risk_level"), VALID_RISK_LEVELS, "none"
        ),
        "safety_flags": dedupe_keep_order(safe_list(analysis.get("safety_flags"))),
        "report_note": str(analysis.get("report_note") or "").strip(),
        "alliance_note": str(analysis.get("alliance_note") or "").strip(),
        "suggested_next_focus": str(analysis.get("suggested_next_focus") or "").strip(),
        "voice_tone": clamp_choice(
            analysis.get("voice_tone"), VALID_VOICE_TONES, "warm"
        ),
        "confidence": clamp_confidence(analysis.get("confidence")),
    }

    if normalized["risk_level"] == "crisis":
        normalized["mct_move"] = "safety_redirect"
        normalized["technique_selected"] = "none"
        normalized["voice_tone"] = "concerned"

    return normalized


def align_analysis_to_phase(analysis: dict[str, Any], final_phase: str) -> dict[str, Any]:
    aligned = deepcopy(analysis)
    final_phase = clamp_choice(final_phase, VALID_PHASES, "assessment")

    if aligned["risk_level"] == "crisis":
        aligned["mct_move"] = "safety_redirect"
        aligned["technique_selected"] = "none"
        aligned["technique_introduced_this_turn"] = False
        aligned["awaiting_technique_followup"] = False
        aligned["voice_tone"] = "concerned"
        return aligned

    if final_phase == "assessment" and aligned["mct_move"] not in ASSESSMENT_MOVES:
        aligned["mct_move"] = (
            "cas_mapping"
            if aligned["dominant_process"] != "unknown"
            else "process_reflection"
        )
        aligned["technique_selected"] = "none"
        aligned["technique_introduced_this_turn"] = False
        aligned["awaiting_technique_followup"] = False
        aligned["next_mct_move"] = (
            "map the Cognitive Attentional Syndrome before introducing a technique"
        )

    if final_phase == "intervention" and aligned["mct_move"] not in INTERVENTION_MOVES:
        aligned["mct_move"] = "process_reflection"

    if final_phase == "reflection" and aligned["mct_move"] not in REFLECTION_MOVES:
        aligned["mct_move"] = "reflection_summary"
        aligned["technique_selected"] = "relapse_reflection"
        aligned["technique_introduced_this_turn"] = False
        aligned["awaiting_technique_followup"] = False

    return aligned


def resolve_final_phase(
    backend_phase: str,
    llm_phase_recommendation: str,
    turn_number: int,
    risk_level: str,
) -> str:
    backend_phase = clamp_choice(backend_phase, VALID_PHASES, "assessment")
    recommended = clamp_choice(llm_phase_recommendation, VALID_PHASES, backend_phase)
    risk_level = clamp_choice(risk_level, VALID_RISK_LEVELS, "none")

    if risk_level in {"crisis", "elevated"}:
        return "assessment"
    if recommended == "reflection" and turn_number < 6:
        return backend_phase
    if recommended == "intervention" and turn_number < 3:
        return backend_phase
    return recommended


def update_session_state(
    previous_state: dict[str, Any],
    analysis: dict[str, Any],
    final_phase: str,
    turn_number: int,
) -> dict[str, Any]:
    state = get_default_session_state()
    state.update(previous_state or {})

    state["turn_number"] = turn_number
    state["phase"] = final_phase

    if analysis["presenting_concern"] and not state.get("presenting_concern"):
        state["presenting_concern"] = analysis["presenting_concern"]

    if analysis["dominant_process"] != "unknown" or analysis["formulation_status"] == "rejected":
        state["dominant_process"] = analysis["dominant_process"]

    if analysis["current_focus"]:
        state["current_focus"] = analysis["current_focus"]
    state["formulation_status"] = analysis["formulation_status"]

    state["secondary_processes"] = dedupe_keep_order(
        state.get("secondary_processes", []) + analysis["secondary_processes"]
    )
    replace_formulation = (
        analysis["formulation_status"] in {"corrected", "rejected"}
        and bool(analysis["current_focus"])
    )
    if replace_formulation:
        state["cas_patterns"] = dedupe_keep_order(analysis["cas_patterns"])
        state["triggers"] = dedupe_keep_order(analysis["triggers"])
        state["positive_metacognitive_beliefs"] = dedupe_keep_order(
            analysis["positive_metacognitive_beliefs"]
        )
        state["negative_metacognitive_beliefs"] = dedupe_keep_order(
            analysis["negative_metacognitive_beliefs"]
        )
        state["coping_behaviours"] = dedupe_keep_order(analysis["coping_behaviours"])
    else:
        state["cas_patterns"] = dedupe_keep_order(
            state.get("cas_patterns", []) + analysis["cas_patterns"]
        )
        state["triggers"] = dedupe_keep_order(
            state.get("triggers", []) + analysis["triggers"]
        )
        state["positive_metacognitive_beliefs"] = dedupe_keep_order(
            state.get("positive_metacognitive_beliefs", [])
            + analysis["positive_metacognitive_beliefs"]
        )
        state["negative_metacognitive_beliefs"] = dedupe_keep_order(
            state.get("negative_metacognitive_beliefs", [])
            + analysis["negative_metacognitive_beliefs"]
        )
        state["coping_behaviours"] = dedupe_keep_order(
            state.get("coping_behaviours", []) + analysis["coping_behaviours"]
        )

    if analysis["attention_pattern"]:
        state["attention_pattern"] = analysis["attention_pattern"]

    if analysis["user_emotion"] != "unknown":
        state["current_user_emotion"] = analysis["user_emotion"]

    if analysis["emotional_shift"]:
        state["emotional_shift_notes"] = dedupe_keep_order(
            state.get("emotional_shift_notes", []) + [analysis["emotional_shift"]],
            limit=30,
        )

    technique = analysis["technique_selected"]
    introduced = analysis["technique_introduced_this_turn"]

    if technique != "none":
        state["last_technique"] = technique

    if introduced and technique != "none":
        state["techniques_introduced"] = dedupe_keep_order(
            state.get("techniques_introduced", []) + [technique]
        )

    state["awaiting_technique_followup"] = analysis["awaiting_technique_followup"]
    state["last_mct_move"] = analysis["mct_move"]
    state["last_voice_tone"] = analysis["voice_tone"]
    state["risk_level"] = analysis["risk_level"]
    state["safety_flags"] = dedupe_keep_order(
        state.get("safety_flags", []) + analysis["safety_flags"]
    )

    if analysis["report_note"]:
        state["session_summary_notes"] = dedupe_keep_order(
            state.get("session_summary_notes", []) + [analysis["report_note"]],
            limit=40,
        )
        state["report_ready_events"] = dedupe_keep_order(
            state.get("report_ready_events", []) + [analysis["report_note"]],
            limit=80,
        )

    if analysis["alliance_note"]:
        state["therapeutic_alliance_notes"] = dedupe_keep_order(
            state.get("therapeutic_alliance_notes", []) + [analysis["alliance_note"]],
            limit=30,
        )

    if analysis["suggested_next_focus"]:
        state["suggested_next_focus"] = analysis["suggested_next_focus"]

    return state
