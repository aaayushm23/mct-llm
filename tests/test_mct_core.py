import unittest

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


class MCTCoreTests(unittest.TestCase):
    def test_crisis_analysis_forces_safety_move(self):
        analysis = normalize_analysis(
            {
                "risk_level": "crisis",
                "mct_move": "detached_mindfulness",
                "technique_selected": "detached_mindfulness",
                "voice_tone": "warm",
            },
            "assessment",
        )

        self.assertEqual(analysis["mct_move"], "safety_redirect")
        self.assertEqual(analysis["technique_selected"], "none")
        self.assertEqual(analysis["voice_tone"], "concerned")

    def test_phase_policy_blocks_early_jumps(self):
        self.assertEqual(
            resolve_final_phase("assessment", "intervention", 1, "none"),
            "assessment",
        )
        self.assertEqual(
            resolve_final_phase("intervention", "reflection", 4, "none"),
            "intervention",
        )

    def test_assessment_phase_blocks_intervention_moves(self):
        analysis = normalize_analysis(
            {
                "dominant_process": "worry",
                "mct_move": "worry_postponement",
                "technique_selected": "worry_postponement",
                "technique_introduced_this_turn": True,
                "awaiting_technique_followup": True,
            },
            "assessment",
        )

        aligned = align_analysis_to_phase(analysis, "assessment")

        self.assertEqual(aligned["mct_move"], "cas_mapping")
        self.assertEqual(aligned["technique_selected"], "none")
        self.assertFalse(aligned["technique_introduced_this_turn"])
        self.assertFalse(aligned["awaiting_technique_followup"])

    def test_string_false_is_not_truthy(self):
        analysis = normalize_analysis(
            {"technique_introduced_this_turn": "false"},
            "assessment",
        )
        self.assertFalse(analysis["technique_introduced_this_turn"])

    def test_state_tracks_introduced_technique_and_report_note(self):
        state = get_default_session_state()
        analysis = normalize_analysis(
            {
                "dominant_process": "worry",
                "technique_selected": "worry_postponement",
                "technique_introduced_this_turn": True,
                "report_note": "Participant described worry as preparation.",
                "voice_tone": "curious",
            },
            "intervention",
        )

        updated = update_session_state(state, analysis, "intervention", 5)

        self.assertEqual(updated["dominant_process"], "worry")
        self.assertIn("worry_postponement", updated["techniques_introduced"])
        self.assertIn(
            "Participant described worry as preparation.",
            updated["report_ready_events"],
        )
        self.assertEqual(updated["last_voice_tone"], "curious")

    def test_response_contract_keeps_one_question(self):
        text = clean_response(
            "That sounds intense. What does your mind do with it? Why now?",
            voice_tone="gentle",
            language="en",
        )
        text = enforce_spoken_contract(
            text,
            language="en",
            mct_move="cas_mapping",
            risk_level="none",
        )

        self.assertEqual(text.count("?"), 1)
        self.assertTrue(text.startswith("[gentle]"))

    def test_response_contract_simplifies_compound_question(self):
        text = clean_response(
            "I hear the checking loop. What happens when the thought appears and how does it pull your attention?",
            voice_tone="curious",
            language="en",
        )
        text = enforce_spoken_contract(
            text,
            language="en",
            mct_move="cas_mapping",
            risk_level="none",
        )

        self.assertEqual(text.count("?"), 1)
        self.assertIn("What happens when the thought appears?", text)
        self.assertNotIn("how does it pull", text)

    def test_process_reflection_does_not_force_question(self):
        text = clean_response(
            "That sounds like the mind is working hard. What happens next?",
            voice_tone="warm",
            language="en",
        )
        text = enforce_spoken_contract(
            text,
            language="en",
            mct_move="process_reflection",
            risk_level="none",
        )

        self.assertEqual(text.count("?"), 0)
        self.assertIn("working hard", text)

    def test_response_contract_allows_technique_without_question(self):
        text = clean_response(
            "Notice that thought as a mental event and leave it unanswered. Are you willing to try that?",
            voice_tone="grounded",
            language="en",
        )
        text = enforce_spoken_contract(
            text,
            language="en",
            mct_move="detached_mindfulness",
            risk_level="none",
        )

        self.assertEqual(text.count("?"), 0)
        self.assertIn("mental event", text)

    def test_display_text_strips_tone_tags(self):
        self.assertEqual(
            get_display_text("[grounded] Stay with the process."),
            "Stay with the process.",
        )

    def test_leading_tone_word_is_removed_from_display_text(self):
        text = clean_response(
            "Warm, I hear the worry loop. What happens next?",
            voice_tone="warm",
            language="en",
        )

        self.assertEqual(
            get_display_text(text),
            "I hear the worry loop. What happens next?",
        )


if __name__ == "__main__":
    unittest.main()
