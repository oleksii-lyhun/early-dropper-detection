import unittest

import numpy as np

from src.common.operating_point import achieved_fpr, threshold_at_fpr


class ThresholdAtFprTests(unittest.TestCase):
    def test_tied_negative_scores_do_not_break_bound(self):
        scores = np.array([0.90, 0.90, 0.95, 0.10])
        labels = np.array(["benign", "malware_other", "dropper", "dropper"])
        threshold = threshold_at_fpr(scores, labels, 0.25)
        self.assertEqual(threshold, 0.95)
        self.assertLessEqual(achieved_fpr(scores, labels, threshold)["fpr_total"], 0.25)

    def test_zero_fpr_can_return_infinite_threshold(self):
        scores = np.array([0.8, 0.8])
        labels = np.array(["benign", "dropper"])
        threshold = threshold_at_fpr(scores, labels, 0.0)
        self.assertTrue(np.isinf(threshold))
        self.assertEqual(achieved_fpr(scores, labels, threshold)["fpr_total"], 0.0)

    def test_selects_lowest_feasible_observed_threshold(self):
        scores = np.array([0.9, 0.7, 0.6, 0.2, 0.1])
        labels = np.array(["benign", "malware_other", "dropper", "dropper", "dropper"])
        self.assertEqual(threshold_at_fpr(scores, labels, 0.5), 0.9)

    def test_rejects_invalid_inputs(self):
        with self.assertRaises(ValueError):
            threshold_at_fpr([0.1, np.nan], ["benign", "dropper"])
        with self.assertRaises(ValueError):
            threshold_at_fpr([0.1], ["benign", "dropper"])
        with self.assertRaises(ValueError):
            threshold_at_fpr([0.1], ["dropper"], 0.1)
        with self.assertRaises(ValueError):
            threshold_at_fpr([0.1], ["benign"], 1.1)


if __name__ == "__main__":
    unittest.main()
