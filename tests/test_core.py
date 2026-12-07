import json
import unittest
from pathlib import Path

from so101_grasp.grounding import parse_detection
from so101_grasp.reaching import plan_approach
from so101_grasp.verification import review_trial

EVIDENCE = Path(__file__).resolve().parents[1] / "evidence"


def load(name):
    return json.loads((EVIDENCE / name).read_text(encoding="utf-8"))


class GroundingTests(unittest.TestCase):
    def test_normalized_edges_refer_to_the_original_camera(self):
        found = parse_detection(
            '{"found":true,"label":"carton","bbox_2d":[0,250,1000,1000]}'
        )
        self.assertEqual(found.pixel_box(640, 480), (0, 120, 639, 479))

    def test_missing_target(self):
        found = parse_detection(
            '```json\n{"found":false,"label":"occluded","bbox_2d":null}\n```'
        )
        self.assertIsNone(found.pixel_box(640, 480))

    def test_malformed_or_quantized_empty_boxes(self):
        for coords in (
            [True, 50, 190, 100],
            [2, 10, 1, 30],
            [0, 0, 1001, 1000],
            [200, 200, 200.4, 200.3],
        ):
            with self.subTest(coords=coords), self.assertRaises(ValueError):
                parse_detection(
                    json.dumps({"found": True, "label": "carton", "bbox_2d": coords})
                ).pixel_box(640, 480)


class ApproachTests(unittest.TestCase):
    def test_reconstructs_the_recorded_pitch_targets(self):
        data = load("policy-step.json")
        plan = plan_approach(data)
        self.assertEqual(plan["pitch_waypoints"], data["recorded_pitch_waypoints"])
        self.assertEqual(plan["pitch_waypoints"][-1], [931, 3927, 2857])
        self.assertTrue(plan["first_action_requests_early_close"])
        self.assertAlmostEqual(plan["nominal_tool_delta_mm"][2], 18.119, places=3)

    def test_mismatched_calibration_snapshot_and_too_large_step(self):
        for mutate in (
            lambda d: d["range_min"].__setitem__(1, 500),
            lambda d: d["actions"][4].__setitem__(1, -50),
            lambda d: d.update(step_index=12),
        ):
            data = load("policy-step.json")
            mutate(data)
            with self.assertRaises(ValueError):
                plan_approach(data)


class AuditTests(unittest.TestCase):
    def test_recorded_trial(self):
        report = review_trial(load("bench-run.json"))
        self.assertTrue(report["checks_passed"])
        self.assertEqual(report["hold"]["paired_frames"], 83)
        self.assertAlmostEqual(report["hold"]["span_s"], 5.313)
        self.assertEqual(report["torque_off"]["complete_reads"], 3)

    def test_missing_pair_breaks_continuity(self):
        data = load("bench-run.json")
        del data["hold"]["samples"][20]
        self.assertFalse(review_trial(data)["hold"]["continuous"])

    def test_wrist_slip_or_one_joint_still_on_breaks_checks(self):
        data = load("bench-run.json")
        data["hold"]["samples"][9]["wrist_feature_p90_drift_px"] = 12.0
        self.assertFalse(review_trial(data)["checks_passed"])
        data = load("bench-run.json")
        data["torque_off"]["readbacks"][1][4] = 1
        self.assertFalse(review_trial(data)["checks_passed"])

    def test_late_samples_cannot_fake_a_continuous_hold(self):
        data = load("bench-run.json")
        data["hold"]["samples"][-1]["time_s"] += 10
        self.assertFalse(review_trial(data)["hold"]["stable"])

    def test_stationary_box_alone_does_not_show_release(self):
        data = load("bench-run.json")
        data["placement"]["gripper_open_counts"] = data["grip_contact"][
            "position_counts"
        ]
        report = review_trial(data)
        self.assertTrue(report["placement"]["stable"])
        self.assertFalse(report["checks_passed"])

    def test_frame_times_must_increase(self):
        data = load("bench-run.json")
        data["hold"]["samples"][9]["time_s"] = 0
        with self.assertRaises(ValueError):
            review_trial(data)
