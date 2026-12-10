"""Exercise the recorder-to-retargeter input contract on both hands."""
import csv
from pathlib import Path
import tempfile
import unittest

from retarget_inputs import check_timeline


class RetargetInputTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "timeline.csv"
        self.rows = []
        for i in range(9):
            row = {"seconds_from_first_pose": i * .02}
            for side in ("left", "right"):
                fields = dict(position_status="observed", raw_floor_qw=1, sensor_age_ms=10,
                              jaw_left_encoder_deg=0, jaw_right_encoder_deg=15)
                for axis in "xyz":
                    fields["candidate_floor_" + axis + "_m"] = .12
                    fields["raw_floor_q" + axis] = 0
                row.update({side + "_" + k: v for k, v in fields.items()})
            self.rows.append(row)

    def decision(self):
        with self.path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=self.rows[0])
            writer.writeheader()
            writer.writerows(self.rows)
        return check_timeline(self.path)

    def test_repaired_position_and_short_encoder_gap(self):
        self.rows[3]["left_position_status"] = "estimated"
        self.rows[3]["right_jaw_right_encoder_deg"] = ""
        self.assertEqual(self.decision()["status"], "passed")

    def test_bad_samples_block_the_full_recording(self):
        for key, value, reason in [
            ("left_position_status", "review", "left position"),
            ("right_raw_floor_qw", .6, "right orientation"),
            ("left_candidate_floor_x_m", "nan", "left position"),
            ("left_sensor_age_ms", 105, "left jaw"),
            ("right_sensor_age_ms", -1, "right jaw"),
            ("seconds_from_first_pose", 0, "Pose clock"),
        ]:
            with self.subTest(key=key):
                prior = self.rows[2][key]
                self.rows[2][key] = value
                decision = self.decision()
                self.assertEqual(decision["status"], "blocked")
                self.assertIn(reason, decision["reason"])
                self.rows[2][key] = prior

    def test_jaw_coverage(self):
        for row in self.rows[1:-1]:
            row["right_jaw_left_encoder_deg"] = ""
        self.assertIn("gap exceeds", self.decision()["reason"])
        self.rows[0]["right_jaw_left_encoder_deg"] = ""
        self.assertIn("boundary", self.decision()["reason"])


if __name__ == "__main__":
    unittest.main()
