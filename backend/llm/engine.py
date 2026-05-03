import json
from copy import deepcopy
from typing import Any

import ollama

from backend.config import settings
from backend.llm.rag import retrieve_mct_context
from backend.mct.prompts import MCT_BRAIN_PROMPT, REPORT_PROMPT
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
    payload = {
        "language": language,
        "backend_current_phase": backend_phase,
        "turn_number": turn_number,
        "current_session_state": session_state,
        "recent_conversation": messages[-12:],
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
        response = ollama.chat(
            model=settings.llm_model,
            messages=[
                {"role": "system", "content": MCT_BRAIN_PROMPT},
                {"role": "user", "content": user_payload},
            ],
            think=False,
            format="json",
            options={
                "num_ctx": 8192,
                "num_predict": 700,
                "temperature": 0.35,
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
    report_payload = {
        "session_id": session_id,
        "language": language,
        "session_state": session_state,
        "turn_analysis": turn_analysis or [],
        "turns": turns,
    }

    try:
        response = ollama.chat(
            model=settings.llm_model,
            messages=[
                {"role": "system", "content": REPORT_PROMPT},
                {
                    "role": "user",
                    "content": json.dumps(report_payload, ensure_ascii=False),
                },
            ],
            think=False,
            options={
                "num_ctx": 8192,
                "num_predict": 1600,
                "temperature": 0.2,
            },
        )

        report = response["message"]["content"].strip()
        if not report.startswith("# MCT Session Report"):
            report = "# MCT Session Report\n\n" + report
        return report

    except Exception as exc:
        print(f"Report generation fallback triggered: {exc}")
        return generate_fallback_report(session_id, turns, session_state, turn_analysis or [])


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
