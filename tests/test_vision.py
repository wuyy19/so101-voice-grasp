import importlib.util
import unittest

VISION = all(importlib.util.find_spec(module) for module in ("cv2", "numpy", "PIL"))


@unittest.skipUnless(
    VISION, "Install the vision extra to test RGB and optical-flow processing."
)
class VisionTests(unittest.TestCase):
    def test_policy_input_channels_and_reference(self):
        import numpy as np

        from so101_grasp.conditioning import live_inputs

        first = np.zeros((144, 192, 3), dtype=np.uint8)
        live = np.full_like(first, 100)
        wrist = np.full_like(first, 200)
        front, hand, reference, state = live_inputs(
            live, wrist, first, (0, 0, 95, 71), [1, 2, 3, 4, 5, 6]
        )
        np.testing.assert_array_equal(front, live)
        np.testing.assert_array_equal(hand, wrist)
        np.testing.assert_array_equal(state, [1, 2, 3, 4, 5, 6, 0.25, 0.25, 0.5, 0.5])
        np.testing.assert_array_equal(reference[0, 0], [255, 0, 0])
        np.testing.assert_array_equal(reference[4, 4], [0, 0, 0])
        self.assertFalse(first.any())

    def test_tracking_measures_translation_in_pixels(self):
        import cv2
        import numpy as np

        from so101_grasp.optical import feature_displacements, surface_features

        reference = np.random.default_rng(12).integers(
            0, 256, (128, 192), dtype=np.uint8
        )
        image = cv2.warpAffine(
            reference, np.float32([[1, 0, 1], [0, 1, 0]]), (192, 128)
        )
        points = surface_features(reference, (45, 40, 140, 90))
        displacement = feature_displacements(reference, image, points)
        self.assertAlmostEqual(float(np.median(displacement)), 1.0, places=2)
