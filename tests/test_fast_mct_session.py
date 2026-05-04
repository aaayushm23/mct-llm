import unittest

from backend.llm.engine import (
    _analysis_from_text,
    _contains_unearned_topic,
    _is_repetitive_or_vague_response,
    _move_repair_response,
)
from backend.mct.schema import get_default_session_state, update_session_state


class FastMCTSessionTests(unittest.TestCase):
    def test_loneliness_session_moves_from_mapping_to_intervention(self):
        state = get_default_session_state()

        analysis, phase = _analysis_from_text(
            "I have been feeling a bit depressed lately.",
            language="en",
            backend_phase="assessment",
            turn_number=1,
            previous_state=state,
        )
        self.assertEqual(analysis["dominant_process"], "rumination")
        self.assertIn("low mood", analysis["triggers"])
        self.assertEqual(analysis["mct_move"], "assessment_opening")
        state = update_session_state(state, analysis, phase, 1)

        analysis, phase = _analysis_from_text(
            "No, I mean, yeah, I definitely love her a lot. So that's why maybe.",
            language="en",
            backend_phase=phase,
            turn_number=2,
            previous_state=state,
        )
        self.assertEqual(analysis["dominant_process"], "rumination")
        self.assertEqual(analysis["mct_move"], "cas_mapping")
        state = update_session_state(state, analysis, phase, 2)

        analysis, phase = _analysis_from_text(
            "Yeah that is true.",
            language="en",
            backend_phase=phase,
            turn_number=3,
            previous_state=state,
        )
        self.assertEqual(analysis["dominant_process"], "rumination")
        self.assertEqual(analysis["mct_move"], "metacognitive_belief_exploration")
        state = update_session_state(state, analysis, phase, 3)

        analysis, phase = _analysis_from_text(
            "Yeah that's true so like what can I do about this loneliness?",
            language="en",
            backend_phase=phase,
            turn_number=4,
            previous_state=state,
        )

        self.assertEqual(phase, "intervention")
        self.assertEqual(analysis["dominant_process"], "rumination")
        self.assertEqual(analysis["mct_move"], "detached_mindfulness")
        self.assertEqual(analysis["technique_selected"], "detached_mindfulness")
        self.assertTrue(analysis["technique_introduced_this_turn"])

    def test_repetitive_sounds_like_responses_are_rejected(self):
        self.assertTrue(
            _is_repetitive_or_vague_response(
                "It sounds like you're noticing some patterns in your thoughts and experiences."
            )
        )
        self.assertFalse(
            _is_repetitive_or_vague_response(
                "The loop is becoming clear: low mood pulls attention inward."
            )
        )

    def test_thesis_correction_replaces_stale_relationship_trigger(self):
        state = get_default_session_state()
        state.update(
            {
                "dominant_process": "rumination",
                "triggers": ["partner being away or relationship separation"],
                "cas_patterns": [
                    "Trigger (partner being away or relationship separation) appears to pull attention into rumination."
                ],
            }
        )

        analysis, phase = _analysis_from_text(
            "No, I mean my thesis, not my girlfriend. What can we do about it?",
            language="en",
            backend_phase="assessment",
            turn_number=4,
            previous_state=state,
        )

        self.assertEqual(phase, "intervention")
        self.assertEqual(analysis["dominant_process"], "rumination")
        self.assertIn("thesis or academic work pressure", analysis["triggers"])
        self.assertNotIn(
            "partner being away or relationship separation",
            analysis["triggers"],
        )
        self.assertNotIn("relationship separation", analysis["cas_patterns"][0])

    def test_ambiguous_help_keeps_process_without_reusing_old_content(self):
        state = get_default_session_state()
        state.update(
            {
                "dominant_process": "rumination",
                "triggers": ["partner being away or relationship separation"],
                "cas_patterns": [
                    "Trigger (partner being away or relationship separation) appears to pull attention into rumination."
                ],
            }
        )

        analysis, phase = _analysis_from_text(
            "So what can we do about it?",
            language="en",
            backend_phase="assessment",
            turn_number=4,
            previous_state=state,
        )

        self.assertEqual(phase, "intervention")
        self.assertEqual(analysis["dominant_process"], "rumination")
        self.assertEqual(analysis["triggers"], [])
        self.assertNotIn("relationship separation", analysis["cas_patterns"][0])

    def test_repair_response_uses_current_thesis_topic_not_old_loneliness(self):
        response = _move_repair_response(
            language="en",
            final_phase="assessment",
            mct_move="assessment_opening",
            dominant_process="rumination",
            last_user_msg="My thesis is the thing I keep replaying.",
        )

        self.assertIn("thesis", response.lower())
        self.assertNotIn("loneliness", response.lower())
        self.assertNotIn("girlfriend", response.lower())

    def test_repair_response_acknowledges_topic_correction(self):
        response = _move_repair_response(
            language="en",
            final_phase="assessment",
            mct_move="cas_mapping",
            dominant_process="rumination",
            last_user_msg="Actually no, I was talking about my thesis, not my girlfriend.",
        )

        self.assertIn("got it", response.lower())
        self.assertIn("thesis", response.lower())
        self.assertNotIn("girlfriend", response.lower())

    def test_topic_guard_rejects_relationship_response_after_thesis_correction(self):
        self.assertTrue(
            _contains_unearned_topic(
                "Being alone seems to be affecting everything with your girlfriend.",
                "No, I mean my thesis, not my girlfriend. What can we do about it?",
            )
        )
        self.assertFalse(
            _contains_unearned_topic(
                "Let the worry wait for a small worry window and return attention to the room.",
                "No, I mean my thesis, not my girlfriend. What can we do about it?",
            )
        )

    def test_explicit_thesis_help_keeps_academic_focus_and_worry_move(self):
        state = get_default_session_state()

        analysis, phase = _analysis_from_text(
            "My thesis deadline makes me think I will fail.",
            language="en",
            backend_phase="assessment",
            turn_number=1,
            previous_state=state,
        )
        self.assertEqual(analysis["dominant_process"], "worry")
        self.assertIn("thesis or academic work pressure", analysis["triggers"])
        state = update_session_state(state, analysis, phase, 1)

        analysis, phase = _analysis_from_text(
            "What can we do about the thesis thought?",
            language="en",
            backend_phase=phase,
            turn_number=3,
            previous_state=state,
        )

        self.assertEqual(phase, "intervention")
        self.assertEqual(analysis["dominant_process"], "worry")
        self.assertEqual(analysis["mct_move"], "worry_postponement")
        self.assertIn("thesis or academic work pressure", analysis["triggers"])

    def test_new_relationship_topic_can_replace_academic_context(self):
        state = get_default_session_state()
        state.update(
            {
                "dominant_process": "worry",
                "triggers": ["thesis or academic work pressure"],
                "cas_patterns": [
                    "User described worry that appears to pull attention into future threat simulation."
                ],
            }
        )

        analysis, _ = _analysis_from_text(
            "Actually this is about my girlfriend being away, not the thesis.",
            language="en",
            backend_phase="assessment",
            turn_number=2,
            previous_state=state,
        )

        self.assertIn(
            "partner being away or relationship separation",
            analysis["triggers"],
        )
        self.assertNotIn("thesis or academic work pressure", analysis["triggers"])

    def test_topic_correction_interrupts_pending_technique_followup(self):
        state = get_default_session_state()
        state.update(
            {
                "phase": "intervention",
                "dominant_process": "worry",
                "awaiting_technique_followup": True,
                "last_technique": "worry_postponement",
                "triggers": ["thesis or academic work pressure"],
                "cas_patterns": [
                    "User described worry that appears to pull attention into future threat simulation."
                ],
            }
        )

        analysis, phase = _analysis_from_text(
            "Actually I was talking about my girlfriend being away, not the thesis.",
            language="en",
            backend_phase="intervention",
            turn_number=5,
            previous_state=state,
        )

        self.assertEqual(phase, "intervention")
        self.assertNotEqual(analysis["mct_move"], "technique_followup")
        self.assertIn(
            "partner being away or relationship separation",
            analysis["triggers"],
        )

    def test_workout_body_change_focus_uses_checking_not_relationship_content(self):
        state = get_default_session_state()

        analysis, phase = _analysis_from_text(
            "I have been very depressed regarding the workouts that I have been doing recently and I feel like my body is not changing.",
            language="en",
            backend_phase="assessment",
            turn_number=1,
            previous_state=state,
        )

        self.assertEqual(analysis["dominant_process"], "checking_reassurance")
        self.assertEqual(analysis["current_focus"], "workouts and body change")
        self.assertIn("workouts, body change, or weight progress", analysis["triggers"])
        self.assertNotIn("relationship separation", analysis["cas_patterns"][0])

        response = _move_repair_response(
            language="en",
            final_phase=phase,
            mct_move=analysis["mct_move"],
            dominant_process=analysis["dominant_process"],
            last_user_msg="I have been very depressed regarding the workouts that I have been doing recently and I feel like my body is not changing.",
            current_focus=analysis["current_focus"],
        )

        self.assertIn("workout", response.lower())
        self.assertIn("checking", response.lower())
        self.assertNotIn("girlfriend", response.lower())
        self.assertNotIn("thesis", response.lower())

    def test_workout_formulation_rejection_steps_back_and_remaps(self):
        state = get_default_session_state()
        state.update(
            {
                "phase": "intervention",
                "current_focus": "low mood",
                "dominant_process": "rumination",
                "triggers": ["low mood"],
                "cas_patterns": [
                    "Trigger (low mood) appears to pull attention into rumination or meaning-making about the situation."
                ],
            }
        )

        analysis, phase = _analysis_from_text(
            "There is nothing such as reviewing. I am talking about working out and optimizing the workouts.",
            language="en",
            backend_phase="intervention",
            turn_number=4,
            previous_state=state,
        )

        self.assertEqual(phase, "intervention")
        self.assertEqual(analysis["formulation_status"], "rejected")
        self.assertEqual(analysis["current_focus"], "workouts and body change")
        self.assertEqual(analysis["dominant_process"], "checking_reassurance")
        self.assertEqual(analysis["mct_move"], "cas_mapping")

        response = _move_repair_response(
            language="en",
            final_phase=phase,
            mct_move=analysis["mct_move"],
            dominant_process=analysis["dominant_process"],
            last_user_msg="There is nothing such as reviewing. I am talking about working out and optimizing the workouts.",
            current_focus=analysis["current_focus"],
        )

        self.assertIn("drop that label", response.lower())
        self.assertIn("workout", response.lower())
        self.assertIn("optimizing", response.lower())
        self.assertNotIn("reviewing itself", response.lower())

    def test_workout_acknowledgement_carries_current_focus(self):
        state = get_default_session_state()
        state.update(
            {
                "current_focus": "workouts and body change",
                "dominant_process": "checking_reassurance",
                "triggers": ["workouts, body change, or weight progress"],
                "cas_patterns": [
                    "Trigger (workouts, body change, or weight progress) appears to pull attention into checking, comparing, or repeated optimization."
                ],
            }
        )

        analysis, _ = _analysis_from_text(
            "Yeah, I mean that fits.",
            language="en",
            backend_phase="assessment",
            turn_number=3,
            previous_state=state,
        )

        self.assertEqual(analysis["dominant_process"], "checking_reassurance")
        self.assertEqual(analysis["current_focus"], "workouts and body change")
        self.assertEqual(analysis["formulation_status"], "accepted")

    def test_rejected_formulation_replaces_stale_state_content(self):
        state = get_default_session_state()
        state.update(
            {
                "current_focus": "relationship situation",
                "dominant_process": "rumination",
                "triggers": ["partner being away or relationship separation"],
                "cas_patterns": [
                    "Trigger (partner being away or relationship separation) appears to pull attention into rumination."
                ],
            }
        )

        analysis, phase = _analysis_from_text(
            "That is not what I mean. I am talking about working out and my weight not going down.",
            language="en",
            backend_phase="assessment",
            turn_number=3,
            previous_state=state,
        )
        updated = update_session_state(state, analysis, phase, 3)

        self.assertEqual(updated["current_focus"], "workouts and body change")
        self.assertIn("workouts, body change, or weight progress", updated["triggers"])
        self.assertNotIn(
            "partner being away or relationship separation",
            updated["triggers"],
        )

    def test_unknown_topic_correction_does_not_reuse_old_process(self):
        state = get_default_session_state()
        state.update(
            {
                "current_focus": "relationship situation",
                "dominant_process": "rumination",
                "triggers": ["partner being away or relationship separation"],
            }
        )

        analysis, _ = _analysis_from_text(
            "Actually I was talking about my visa appointment, not my girlfriend.",
            language="en",
            backend_phase="assessment",
            turn_number=2,
            previous_state=state,
        )

        self.assertEqual(analysis["current_focus"], "visa appointment")
        self.assertEqual(analysis["dominant_process"], "unknown")
        self.assertNotIn(
            "partner being away or relationship separation",
            analysis["triggers"],
        )


if __name__ == "__main__":
    unittest.main()
