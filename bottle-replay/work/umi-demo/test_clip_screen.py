import unittest
from clip_screen import paired_intervals
from clip_results import decisions


def segments(left, right):
    rows = []
    for side, actions in (("left", left), ("right", right)):
        first = 0
        for count, action in actions:
            rows.append(
                dict(
                    hand=side,
                    first_sample_s=first,
                    last_sample_s=first + count - 1,
                    samples=count,
                    filter_action=action,
                )
            )
            first += count
    return rows


class ClipScreenTests(unittest.TestCase):
    def test_one_hand_alone_cannot_make_a_clip(self):
        rows = segments(
            [(3, "kept"), (2, "withheld_for_review")],
            [(2, "withheld_for_review"), (3, "kept")],
        )
        self.assertEqual(list(paired_intervals(rows, 5)), [])

    def test_repair_and_observations_can_form_one_clip(self):
        rows = segments([(2, "kept"), (2, "interpolated"), (1, "kept")], [(5, "kept")])
        self.assertEqual(list(paired_intervals(rows, 5)), [(0, 4, 5)])

    def test_gap_splits_both_hands(self):
        rows = segments(
            [(6, "kept")], [(2, "kept"), (1, "withheld_for_review"), (3, "kept")]
        )
        self.assertEqual(list(paired_intervals(rows, 6)), [(0, 1, 2), (3, 5, 3)])

    def test_incomplete_or_mismatched_clocks_fail(self):
        rows = segments([(3, "kept")], [(3, "kept")])
        with self.assertRaises(ValueError):
            list(paired_intervals(rows, 5))
        rows[1]["last_sample_s"] = 3
        with self.assertRaises(ValueError):
            list(paired_intervals(rows, 3))


class DecisionTests(unittest.TestCase):
    def result(self, status, run=None, samples=()):
        entry = {"session": "test", "clip_source_status": status, "reason": "source"}
        full = {
            "retargeting_status": "source_blocked",
            "full_path_input": "blocked",
            "task_ik_and_range": "untested",
        }
        full.update(run or {})
        return next(decisions([entry], {"test": full}, {"test": samples}))

    def test_missing_input_and_no_paired_motion_remain_distinct(self):
        self.assertEqual(
            self.result("missing_sensor_join")["decision"], "exclude_current_export"
        )
        self.assertEqual(
            self.result("source_error")["decision"], "exclude_current_export"
        )
        self.assertEqual(
            self.result("no_paired_motion")["decision"], "exclude_no_paired_motion"
        )

    def test_negative_or_missing_solver_evidence_keeps_recording_in_review(self):
        self.assertEqual(
            self.result("partial_position_candidate")["decision"], "review"
        )
        base = dict(
            clip_test="review_tested_placements",
            reason="no pair",
            passing_start_s="",
            passing_end_s="",
            longest_passing_waypoints=0,
            reference_fixture_sha256="test",
            placement_dx_m=0,
            placement_dy_m=0,
            placement_dz_m=0,
        )
        self.assertEqual(
            self.result("partial_position_candidate", samples=[base])["decision"],
            "review",
        )
        passing = dict(
            base,
            clip_test="has_kinematic_clip",
            reason="consecutive waypoints",
            passing_start_s=4.02,
            passing_end_s=4.1,
            longest_passing_waypoints=3,
        )
        r = self.result("partial_position_candidate", samples=[base, passing])
        self.assertEqual(
            (r["decision"], r["start_s"], r["end_s"]), ("has_kinematic_clip", 4.02, 4.1)
        )
        recovered = self.result("source_error", samples=[passing])
        self.assertEqual(recovered["decision"], "has_kinematic_clip")
        self.assertEqual(recovered["evidence"], "recovered_source_window")

    def test_whole_path_only_claims_the_passing_span(self):
        r = self.result(
            "full_position_candidate",
            dict(
                reference_longest_usable_waypoints=3,
                reference_clip_start_s=10.0,
                reference_clip_end_s=10.08,
                reference_fixture_sha256="test",
            ),
        )
        self.assertEqual(r["decision"], "has_kinematic_clip")
        self.assertEqual(r["end_s"], 10.08)
        self.assertEqual(r["passing_duration_s"], 0.08)
        self.assertEqual(r["hardware_replay"], "untested")

    def test_task_specific_pass_reports_its_full_recorded_duration(self):
        r = self.result(
            "full_position_candidate",
            dict(
                full_path_input="passed",
                task_ik_and_range="passed",
                task_source_duration_s=71.022,
                task_waypoints=1777,
                reference_longest_usable_waypoints=12,
            ),
        )
        self.assertEqual(r["evidence"], "task_specific_placement")
        self.assertEqual((r["start_s"], r["end_s"]), (0, 71.022))
        self.assertEqual(r["consecutive_waypoints"], 1777)
        self.assertEqual(r["passing_duration_s"], 71.022)
