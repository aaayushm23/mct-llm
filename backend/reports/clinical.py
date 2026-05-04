from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
from typing import Any
import re


def _analysis(row: dict[str, Any]) -> dict[str, Any]:
    nested = row.get("analysis")
    return nested if isinstance(nested, dict) else row


def _clean(value: Any) -> str:
    return str(value or "").strip()


def _items(values: Any) -> list[str]:
    if isinstance(values, list):
        output: list[str] = []
        for value in values:
            output.extend(_items(value))
        return output
    if _clean(values):
        return [_clean(values)]
    return []


def _merge_unique(*groups: Any, limit: int = 12) -> list[str]:
    seen: set[str] = set()
    merged: list[str] = []
    for group in groups:
        for item in _items(group):
            key = item.lower()
            if key in seen:
                continue
            seen.add(key)
            merged.append(item)
            if len(merged) >= limit:
                return merged
    return merged


LOW_INFORMATION_MARKERS = {
    "not clearly observed",
    "not fully specified",
    "not yet fully mapped",
    "unknown",
}


def _is_low_information(item: str) -> bool:
    clean = item.lower()
    return any(marker in clean for marker in LOW_INFORMATION_MARKERS)


def _clinical_items(items: list[str]) -> list[str]:
    specific = [item for item in items if not _is_low_information(item)]
    return specific or items


def _dedupe_similar(items: list[str], limit: int = 10) -> list[str]:
    kept: list[str] = []
    normalised: list[str] = []
    for item in items:
        norm = " ".join(
            "".join(char.lower() if char.isalnum() else " " for char in item).split()
        )
        if not norm:
            continue
        duplicate_at: int | None = None
        for index, previous in enumerate(normalised):
            if norm == previous:
                duplicate_at = index
                break
            if len(norm) > 45 and norm in previous:
                duplicate_at = index
                break
            if len(previous) > 45 and previous in norm:
                duplicate_at = index
                break
        if duplicate_at is None:
            kept.append(item)
            normalised.append(norm)
        elif len(item) < len(kept[duplicate_at]):
            kept[duplicate_at] = item
            normalised[duplicate_at] = norm
        if len(kept) >= limit:
            break
    return kept


def _bullet(items: list[str], empty: str = "Not clearly observed in the available data.") -> str:
    if not items:
        return f"- {empty}"
    return "\n".join(f"- {item}" for item in items)


def _truncate(text: str, limit: int = 220) -> str:
    clean = " ".join(_clean(text).split())
    if len(clean) <= limit:
        return clean
    return clean[: limit - 1].rstrip() + "..."


def _normalise_text(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def _dedupe_transcript(text: str) -> str:
    pieces = [
        part.strip()
        for part in re.split(r"(?<=[.!?])\s+", _clean(text))
        if part.strip()
    ]
    if len(pieces) <= 1:
        return _clean(text)

    kept: list[str] = []
    normalised: list[str] = []
    for piece in pieces:
        norm = _normalise_text(piece)
        if not norm:
            continue
        duplicate = False
        for previous in normalised[-3:]:
            if norm == previous or (len(norm) >= 24 and norm in previous):
                duplicate = True
                break
        if not duplicate:
            kept.append(piece)
            normalised.append(norm)
    return " ".join(kept)


def _asks_for_help(text: str) -> bool:
    clean = text.lower()
    return any(
        marker in clean
        for marker in {
            "what can i do",
            "what can we do",
            "what should i do",
            "how do i deal",
            "do about this",
            "help me",
        }
    )


def _continues_known_formulation(text: str) -> bool:
    clean = text.lower()
    return any(
        marker in clean
        for marker in {
            "love her",
            "love him",
            "miss her",
            "miss him",
            "loneliness",
            "alone",
            "that's why",
            "that is why",
            "girlfriend",
            "boyfriend",
            "partner",
        }
    )


def _turn_label(row: dict[str, Any]) -> str:
    return f"Turn {row.get('turn_number', '?')}"


def _counts(rows: list[dict[str, Any]], key: str, skip: set[str] | None = None) -> list[str]:
    skip = skip or {"", "none", "unknown", "not_applicable"}
    counter = Counter()
    for row in rows:
        value = _clean(_analysis(row).get(key)).lower()
        if value not in skip:
            counter[value] += 1
    return [f"{name.replace('_', ' ')}: observed on {count} turn(s)" for name, count in counter.most_common()]


def _evidence_rows(
    turns: list[dict[str, Any]],
    turn_analysis: list[dict[str, Any]],
    session_state: dict[str, Any],
) -> list[str]:
    turn_by_number = {turn.get("turn_number"): turn for turn in turns}
    state_process = _clean(session_state.get("dominant_process"))
    evidence: list[str] = []
    for row in turn_analysis[:10]:
        analysis = _analysis(row)
        note = _clean(row.get("report_note") or analysis.get("report_note"))
        user_text = _clean(row.get("user_transcript"))
        if not user_text:
            turn = turn_by_number.get(row.get("turn_number"), {})
            user_text = _clean(turn.get("user_transcript"))

        if _is_low_information(note) and _clean(analysis.get("dominant_process")) != "unknown":
            note = (
                "Participant material was coded as "
                f"{_clean(analysis.get('dominant_process')).replace('_', ' ')}."
            )
        elif _is_low_information(note) and _asks_for_help(user_text):
            note = "Participant requested a concrete next step; review whether an MCT technique was adequately introduced."
        elif _is_low_information(note) and state_process != "unknown" and _continues_known_formulation(user_text):
            note = (
                "Participant elaborated on the existing "
                f"{state_process.replace('_', ' ')} formulation."
            )

        snippet = _truncate(_dedupe_transcript(user_text), 180)
        pieces = []
        if note:
            pieces.append(note)
        if snippet:
            pieces.append(f'User evidence: "{snippet}"')
        if pieces:
            evidence.append(f"{_turn_label(row)}: {' | '.join(pieces)}")
    return evidence


def _technique_rows(turn_analysis: list[dict[str, Any]]) -> list[str]:
    rows: list[str] = []
    for row in turn_analysis:
        analysis = _analysis(row)
        move = _clean(analysis.get("mct_move"))
        technique = _clean(analysis.get("technique_selected") or row.get("technique"))
        if move and move != "process_reflection":
            rows.append(f"{_turn_label(row)}: MCT move, {move.replace('_', ' ')}")
        if technique and technique not in {"none", "not_applicable"}:
            rows.append(f"{_turn_label(row)}: technique, {technique.replace('_', ' ')}")
    return _merge_unique(rows, limit=16)


def generate_clinician_handoff_report(
    session_id: str,
    turns: list[dict[str, Any]],
    session_state: dict[str, Any],
    turn_analysis: list[dict[str, Any]],
    language: str = "en",
) -> str:
    """Create an auditable clinician handoff from observed session data only."""

    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    analyses = [_analysis(row) for row in turn_analysis]
    total_turns = len(turns)
    final_phase = _clean(session_state.get("phase")) or "unknown"
    risk_level = _clean(session_state.get("risk_level")) or "none"
    had_crisis = any(_clean(turn.get("is_crisis")).lower() == "true" for turn in turns)
    had_crisis = had_crisis or any(
        _clean(row.get("risk_level") or _analysis(row).get("risk_level")).lower()
        == "crisis"
        for row in turn_analysis
    )
    if total_turns == 0 and not turn_analysis:
        crisis_line = (
            "No crisis-level content was detected because no user turns were logged."
        )
        return f"""# MCT Clinician Handoff Report

**Generated:** {generated_at}  
**Report status:** AI-generated clinical support summary for therapist review. This is not a diagnosis, treatment plan, or substitute for clinical judgment.  
**Clinical data status:** Insufficient session data for MCT formulation.

## 1. Administrative Metadata
- Session ID: {session_id}
- Language detected: {language}
- Logged user turns: 0
- Final session phase: {final_phase}
- Data sources: backend session state only
- Local-only status: report generated from local session data without external API calls

## 2. Safety and Risk Summary
- Recorded risk level: {risk_level}
- Crisis summary: {crisis_line}

## 3. Clinical Review Note
No user transcript was available, so presenting concern, CAS process, metacognitive beliefs, coping behaviours, technique use, and participant response cannot be clinically summarized from this session.

## 4. Limitations and Review Requirements
- This report is generated by software and must be reviewed by a qualified professional before clinical use.
- No clinical formulation should be inferred from an empty or unrecorded session.
- No diagnosis is made by this app.
"""

    presenting = (
        _dedupe_transcript(_clean(session_state.get("presenting_concern")))
        or "The presenting concern was not clearly established in the available session data."
    )
    current_focus = _clean(session_state.get("current_focus")) or "not clearly specified"
    dominant_process = _clean(session_state.get("dominant_process")) or "unknown"
    triggers = _merge_unique(
        session_state.get("triggers"),
        [analysis.get("triggers", []) for analysis in analyses],
        limit=10,
    )
    cas_patterns = _merge_unique(
        session_state.get("cas_patterns"),
        [analysis.get("cas_patterns", []) for analysis in analyses],
        limit=12,
    )
    cas_patterns = _dedupe_similar(_clinical_items(cas_patterns), limit=8)
    positive_beliefs = _merge_unique(
        session_state.get("positive_metacognitive_beliefs"),
        [analysis.get("positive_metacognitive_beliefs", []) for analysis in analyses],
        limit=12,
    )
    negative_beliefs = _merge_unique(
        session_state.get("negative_metacognitive_beliefs"),
        [analysis.get("negative_metacognitive_beliefs", []) for analysis in analyses],
        limit=12,
    )
    coping = _merge_unique(
        session_state.get("coping_behaviours"),
        [analysis.get("coping_behaviours", []) for analysis in analyses],
        limit=12,
    )
    alliance_notes = _merge_unique(
        session_state.get("therapeutic_alliance_notes"),
        [analysis.get("alliance_note") for analysis in analyses],
        limit=10,
    )
    affect_notes = _merge_unique(
        session_state.get("emotional_shift_notes"),
        [analysis.get("emotional_shift") for analysis in analyses],
        limit=10,
    )
    safety_flags = _merge_unique(
        session_state.get("safety_flags"),
        [analysis.get("safety_flags", []) for analysis in analyses],
        limit=10,
    )
    evidence = _evidence_rows(turns, turn_analysis, session_state)
    technique_rows = _technique_rows(turn_analysis)

    process_counts = _counts(turn_analysis, "dominant_process")
    move_counts = _counts(turn_analysis, "mct_move", skip={"", "none", "unknown"})
    tone_counts = _counts(turn_analysis, "voice_tone", skip={"", "unknown"})
    suggested_next_focus = (
        _clean(session_state.get("suggested_next_focus"))
        or "Continue process-level assessment of CAS patterns and metacognitive beliefs."
    )

    crisis_line = (
        "Crisis or unsafe content was detected during the session and immediate safety support was prioritized."
        if had_crisis or risk_level == "crisis"
        else "No crisis-level content was detected in the available session data."
    )

    trigger_text = "; ".join(triggers) if triggers else "not clearly specified"
    cas_text = "; ".join(cas_patterns) if cas_patterns else "not yet fully mapped"
    belief_text = "; ".join(
        _merge_unique(positive_beliefs, negative_beliefs, limit=6)
    ) or "not clearly observed"
    coping_text = "; ".join(coping) if coping else "not clearly observed"
    attention_text = (
        _clean(session_state.get("attention_pattern"))
        or "not clearly observed"
    )

    formulation = (
        f"- Current focus: {current_focus}\n"
        f"- Working CAS loop: trigger(s): {trigger_text} -> "
        f"{dominant_process.replace('_', ' ')} -> {cas_text}\n"
        f"- Metacognitive maintaining factors: {belief_text}\n"
        f"- Coping and attention pattern: coping: {coping_text}; attention: {attention_text}"
    )

    return f"""# MCT Clinician Handoff Report

**Generated:** {generated_at}  
**Report status:** AI-generated clinical support summary for therapist review. This is not a diagnosis, treatment plan, or substitute for clinical judgment.

## 1. Administrative Metadata
- Session ID: {session_id}
- Language detected: {language}
- Logged user turns: {total_turns}
- Final session phase: {final_phase}
- Data sources: session transcript snippets, backend MCT state, structured turn analysis
- Local-only status: report generated from local session data without external API calls

## 2. Safety and Risk Summary
- Recorded risk level: {risk_level}
- Crisis summary: {crisis_line}

Safety flags:
{_bullet(safety_flags)}

## 3. Presenting Concern
Current session focus: {current_focus}

{presenting}

## 4. MCT Case Formulation
{formulation}

## 5. Observed CAS Processes
Dominant process recorded in session state: {dominant_process}

Turn-level process frequency:
{_bullet(process_counts)}

Observed CAS details:
{_bullet(cas_patterns)}

## 6. Metacognitive Beliefs
Positive metacognitive beliefs, for example beliefs that worry or rumination is useful:
{_bullet(positive_beliefs)}

Negative metacognitive beliefs, for example beliefs that thoughts are uncontrollable, dangerous, or harmful:
{_bullet(negative_beliefs)}

## 7. Coping Behaviours and Attention Pattern
Coping behaviours:
{_bullet(coping)}

Attention pattern:
- {_clean(session_state.get("attention_pattern")) or "Not clearly observed in the available data."}

## 8. MCT Moves and Interventions Used
Turn-level MCT moves:
{_bullet(move_counts)}

Techniques and notable moves:
{_bullet(technique_rows)}

## 9. Participant Response, Affect, and Alliance
Observed affect or emotional shift:
{_bullet(affect_notes)}

Alliance and engagement notes:
{_bullet(alliance_notes)}

Voice-tone adaptation used by the system:
{_bullet(tone_counts)}

## 10. Suggested Focus for Therapist Review
- {suggested_next_focus}
- Review whether the CAS pattern was adequately mapped before technique use.
- Clarify positive and negative metacognitive beliefs maintaining the presenting loop.
- Consider validated measures if clinically appropriate; none were administered by this app.

## 11. Evidence Notes
{_bullet(evidence)}

## 12. Limitations and Review Requirements
- This report is generated by software and must be reviewed by a qualified professional before clinical use.
- The report is based only on the recorded session data and may miss non-verbal information, context, history, comorbidity, medication, substance use, and functional impairment.
- Transcript snippets may contain user-provided identifiers. Review and redact before sharing outside the intended care context.
- No diagnosis is made by this app.
"""
