import unittest

import numpy as np
from PIL import Image, ImageDraw

from counterfactual import evaluate_predictions, make_counterfactual
from so101_grasp.conditioning import ref_with_box, state_with_box


class InputsTest(unittest.TestCase):
    def test_pixel_cell_contract(self):
        raw = np.array([1, 2, 3, 4, 5, 6], dtype=np.float32)
        whole = state_with_box(raw, [0, 0, 639, 479], (640, 480))
        np.testing.assert_array_equal(whole, [1, 2, 3, 4, 5, 6, 0.5, 0.5, 1, 1])
        frames = np.stack([raw, raw])
        mixed = state_with_box(frames, [0, 0, 319, 239], (640, 480))
        np.testing.assert_array_equal(mixed[:, :6], frames)
        np.testing.assert_array_equal(mixed[:, 6:], [[0.25, 0.25, 0.5, 0.5]] * 2)
        self.assertEqual(mixed.dtype, np.float32)
        for box in ([-1, 0, 10, 10], [0, 0, 640, 100], [9, 0, 8, 10], [0, 0, 10, 10.1]):
            with self.assertRaises(ValueError):
                state_with_box(raw, box, (640, 480))

    def test_matches_collection_reference(self):
        rgb = np.random.default_rng(10).integers(
            0, 256, size=(480, 640, 3), dtype=np.uint8
        )
        box = (120, 115, 175, 159)
        legacy = Image.fromarray(rgb)
        ImageDraw.Draw(legacy).rectangle(box, outline=(255, 0, 0), width=3)
        np.testing.assert_array_equal(ref_with_box(rgb, box), np.asarray(legacy))

    def test_reference_swap_only_changes_target(self):
        rgb = np.full((144, 192, 3), 175, dtype=np.uint8)
        bbox = [100, 200, 124, 230]
        other = [450, 260, 480, 298]
        result = make_counterfactual(
            rgb,
            bbox,
            target_color="red",
            other_boxes={
                "red": bbox,
                "green": other,
                "unreliable": [122, 216, 143, 240],
            },
            coord_size=(640, 480),
        )
        self.assertEqual(result["color"], "green")
        self.assertEqual(result["bbox_xyxy"], other)
        np.testing.assert_array_equal(
            result["correct_image"], ref_with_box(rgb, bbox, (640, 480))
        )
        diff = np.any(result["image"] != rgb, axis=-1)
        y, x = np.nonzero(diff)
        self.assertTrue(130 <= np.min(x) <= np.max(x) < 147)
        self.assertTrue(76 <= np.min(y) <= np.max(y) < 92)
        self.assertTrue(np.all(rgb == 175))
        self.assertIsNone(
            make_counterfactual(rgb, bbox, other_boxes={}, coord_size=(640, 480))
        )


class MetricTest(unittest.TestCase):
    def record(self, ep, frame, prediction, wrong=None, *, source="public"):
        r = dict(
            source=source,
            episode=ep,
            frame=frame,
            target=np.zeros((2, 6)),
            prediction=np.full((2, 6), prediction),
            scale=np.full(6, 2.0),
            valid=np.array([True, False]),
        )
        if wrong is not None:
            r["wrong_prediction"] = np.full((2, 6), wrong)
        r["target"][1] = 99
        return r

    def test_unequal_length_and_matched_subsets(self):
        records = [self.record(1, i, 0, 4) for i in (0, 3, 7)]
        records.append(self.record(2, 1, 6, 2))
        records.append(self.record(1, 4, 3, source="local"))
        results = evaluate_predictions(records)
        p = results["by_source"]["public"]
        self.assertAlmostEqual(p["mae"], 1.5)
        self.assertAlmostEqual(p["paired_correct_mae"], 1.5)
        self.assertAlmostEqual(p["paired_wrong_mae"], 1.5)
        self.assertAlmostEqual(p["paired_delta"], 0.0)
        self.assertAlmostEqual(p["paired_change"], 2.0)
        self.assertEqual(p["paired_episode_win"], 0.5)
        self.assertEqual(p["paired_delta_episode_bootstrap_95"], [-2.0, 2.0])
        self.assertEqual(results["all"]["episodes"], 3)
        self.assertIsNone(results["by_source"]["local"]["paired_delta"])
        np.testing.assert_allclose(results["all"]["per_joint_mae"], np.full(6, 1.5))

    def test_reject_duplicate_unscaled_misaligned(self):
        good = self.record(0, 3, 1)
        with self.assertRaises(ValueError):
            evaluate_predictions([good, good])
        for field, invalid in (
            ("prediction", np.zeros((4, 6))),
            ("scale", np.zeros(6)),
            ("valid", [False, False]),
            ("wrong_prediction", np.full((2, 6), np.nan)),
        ):
            with self.subTest(field=field), self.assertRaises(ValueError):
                evaluate_predictions([{**good, field: invalid}])


if __name__ == "__main__":
    unittest.main()
