"""Regression cases for the automatic decision to estimate or abstain."""

import unittest

import numpy as np

from pose_filter import filter_hand


def run_side(positions, times, *, tracks=(), unlocked=(), side="right"):
    rows = [
        (i, {side: dict(zip("xyz", xyz), q=[1, 0, 0, 0], locked=i not in unlocked)})
        for i, xyz in enumerate(positions)
    ]
    return filter_hand(times, rows, side, tracks)


class RepairTests(unittest.TestCase):
    def setUp(self):
        self.t = np.arange(190) * 0.01
        self.xyz = self.t[:, None] * np.array([0.28, -0.13, 0.09])

    def test_independent_events_each_hand(self):
        for side in ("left", "right"):
            raw = self.xyz.copy()
            raw[33:38] = raw[32]
            raw[119] += [0, 0.07, 0]
            original, clean, state, events = run_side(raw, self.t, side=side)
            np.testing.assert_allclose(original["position"], raw)
            np.testing.assert_allclose(clean, self.xyz, atol=1e-12)
            self.assertEqual(
                [(e["kind"], e["estimated_samples"]) for e in events],
                [("frozen_position_then_jump", 5), ("isolated_spike", 1)],
            )
            self.assertEqual((state == "estimated").sum(), 6)

    def test_spike_at_end_of_quiet_period(self):
        raw = self.xyz.copy()
        raw[57:62] = raw[56]
        raw[62, 1] += 0.09
        _, _, state, _ = run_side(raw, self.t)
        self.assertIn(state[62], {"estimated", "review"})

    def test_refusals(self):
        raw = self.xyz.copy()
        raw[:10] = raw[0]
        raw[70:120] = raw[69]
        raw[145:] += [0.08, 0, 0]
        _, clean, state, events = run_side(raw, self.t, unlocked=[135])
        self.assertTrue(np.isnan(clean[state == "review"]).all())
        self.assertEqual((state == "estimated").sum(), 0)
        self.assertTrue(
            {
                "missing_boundary",
                "interval_too_long",
                "invalid_pose",
                "unexplained_position_step",
            }
            <= {e["reason"] for e in events}
        )

    def test_never_bridge_clock_gap(self):
        raw = self.xyz.copy()
        raw[32:39] = raw[31]
        times = self.t.copy()
        times[35:] += 2.0
        _, _, state, events = run_side(raw, times)
        self.assertIn("timestamp_gap", [e["kind"] for e in events])
        self.assertFalse((state == "estimated").any())

    def test_long_interval_requires_independent_support(self):
        raw = self.xyz.copy()
        a, b = 30, 60
        raw[a + 1 : b] = raw[a]
        ts = self.t[a : b + 1 : 5]
        px = np.column_stack((np.linspace(0, 100, len(ts)), np.zeros(len(ts))))
        for tracks, expected in [
            ((), "review"),
            ([(ts, px, np.ones(len(ts)))], "estimated"),
            ([(ts, px, np.full(len(ts), 0.4))], "review"),
        ]:
            _, _, state, _ = run_side(raw, self.t, tracks=tracks)
            self.assertEqual(state[a + 1], expected)
        px[3, 0] = 10
        _, _, state, events = run_side(raw, self.t, tracks=[(ts, px, np.ones(len(ts)))])
        self.assertEqual(state[a + 1], "review")
        self.assertEqual(events[0]["reason"], "camera_disagrees")

    def test_persistent_fast_motion_is_never_rewritten(self):
        raw = self.xyz * 6
        _, _, state, _ = run_side(raw, self.t)
        self.assertTrue((state == "review").any())
        self.assertFalse((state == "estimated").any())


if __name__ == "__main__":
    unittest.main()
