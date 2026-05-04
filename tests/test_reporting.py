import unittest

from backend.reports.clinical import generate_clinician_handoff_report


class ClinicalReportTests(unittest.TestCase):
    def test_report_uses_observed_mct_sections(self):
        report = generate_clinician_handoff_report(
            session_id="session-1",
            language="en",
            turns=[
                {
                    "turn_number": 1,
                    "user_transcript": "I worry that I will fail and keep checking mistakes.",
                    "assistant_response": "What happens in your attention?",
                }
            ],
            session_state={
                "phase": "assessment",
                "risk_level": "none",
                "presenting_concern": "Worry and mistake monitoring.",
                "dominant_process": "worry",
                "cas_patterns": ["worry followed by checking"],
                "positive_metacognitive_beliefs": ["worry helps preparation"],
                "negative_metacognitive_beliefs": ["worry feels hard to control"],
                "coping_behaviours": ["checking"],
                "suggested_next_focus": "Clarify beliefs about worry.",
            },
            turn_analysis=[
                {
                    "turn_number": 1,
                    "phase": "assessment",
                    "risk_level": "none",
                    "dominant_process": "worry",
                    "mct_move": "cas_mapping",
                    "voice_tone": "curious",
                    "report_note": "Participant described worry followed by checking.",
                    "user_transcript": "I worry that I will fail and keep checking mistakes.",
                    "analysis": {
                        "dominant_process": "worry",
                        "mct_move": "cas_mapping",
                        "voice_tone": "curious",
                        "positive_metacognitive_beliefs": ["worry helps preparation"],
                    },
                }
            ],
        )

        self.assertIn("# MCT Clinician Handoff Report", report)
        self.assertIn("Worry and mistake monitoring.", report)
        self.assertIn("worry followed by checking", report)
        self.assertIn("No diagnosis is made", report)
        self.assertNotIn("diagnosed with", report.lower())

    def test_report_marks_crisis_when_observed(self):
        report = generate_clinician_handoff_report(
            session_id="session-2",
            language="en",
            turns=[{"turn_number": 1, "user_transcript": "I cannot stay safe."}],
            session_state={
                "phase": "assessment",
                "risk_level": "crisis",
                "dominant_process": "unknown",
                "safety_flags": ["input_safety_gate"],
            },
            turn_analysis=[
                {
                    "turn_number": 1,
                    "risk_level": "crisis",
                    "mct_move": "safety_redirect",
                    "report_note": "Safety redirect was used.",
                }
            ],
        )

        self.assertIn("Recorded risk level: crisis", report)
        self.assertIn("Safety redirect was used.", report)

    def test_empty_report_is_concise_and_marks_insufficient_data(self):
        report = generate_clinician_handoff_report(
            session_id="session-empty",
            language="en",
            turns=[],
            session_state={"phase": "assessment", "risk_level": "none"},
            turn_analysis=[],
        )

        self.assertIn("Clinical data status", report)
        self.assertIn("Insufficient session data", report)
        self.assertNotIn("## 8. MCT Moves", report)

    def test_report_prefers_specific_cas_notes_over_stale_generic_notes(self):
        report = generate_clinician_handoff_report(
            session_id="session-rumination",
            language="en",
            turns=[
                {
                    "turn_number": 1,
                    "user_transcript": "I feel lonely and keep reviewing what it means.",
                }
            ],
            session_state={
                "phase": "intervention",
                "risk_level": "none",
                "presenting_concern": "Loneliness after relationship separation.",
                "dominant_process": "rumination",
                "triggers": ["partner being away or relationship separation"],
                "cas_patterns": [
                    "Trigger (partner being away or relationship separation) appears to pull attention into rumination or meaning-making about the situation.",
                    "User described distress, but the CAS process was not fully specified.",
                ],
                "attention_pattern": "Attention appears to narrow onto internal reviewing.",
            },
            turn_analysis=[
                {
                    "turn_number": 1,
                    "phase": "assessment",
                    "dominant_process": "rumination",
                    "mct_move": "cas_mapping",
                    "report_note": "User described distress, but the CAS process was not fully specified.",
                }
            ],
        )

        self.assertIn("Working CAS loop", report)
        self.assertIn("partner being away or relationship separation", report)
        self.assertNotIn("not fully specified). Positive", report)


if __name__ == "__main__":
    unittest.main()
