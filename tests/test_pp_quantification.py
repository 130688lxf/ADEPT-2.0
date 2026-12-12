import unittest
import numpy as np

from image_phenotyping.pp_quantification import calculate_pp


class TestPPQuantification(unittest.TestCase):
    def test_inclusive_rgb_bounds_and_roi_denominator(self):
        rgb = np.array([
            [[60, 30, 60], [160, 70, 130], [161, 30, 60]],
            [[100, 50, 100], [10, 10, 10], [120, 40, 90]],
        ], dtype=np.uint8)
        roi = np.array([
            [1, 1, 1],
            [1, 0, 0],
        ], dtype=np.uint8)
        result = calculate_pp(rgb, roi)
        self.assertEqual(result["roi_pixels"], 4)
        self.assertEqual(result["purple_pixels"], 3)
        self.assertAlmostEqual(result["PP_percent"], 75.0)
        self.assertEqual(result["status"], "OK")

    def test_empty_roi_is_not_reported_as_zero(self):
        rgb = np.zeros((2, 2, 3), dtype=np.uint8)
        roi = np.zeros((2, 2), dtype=np.uint8)
        result = calculate_pp(rgb, roi)
        self.assertEqual(result["status"], "EMPTY_ROI")
        self.assertTrue(np.isnan(result["PP_percent"]))

    def test_rejects_dimension_mismatch(self):
        rgb = np.zeros((2, 2, 3), dtype=np.uint8)
        roi = np.ones((3, 2), dtype=np.uint8)
        with self.assertRaises(ValueError):
            calculate_pp(rgb, roi)


if __name__ == "__main__":
    unittest.main()
