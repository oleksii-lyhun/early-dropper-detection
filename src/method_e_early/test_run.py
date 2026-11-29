import sys
import types
import unittest
from unittest.mock import patch

import numpy as np

from src.method_e_early.calibration import (
    fit_val_test_scores, require_binary_fit_val, checked_inner_indices,
)
from src.method_e_early.controls import (
    random_contiguous_window,
    random_ordered_subsequence,
    shuffled_prefix,
)


class CalibrationScaleTests(unittest.TestCase):
    def test_missing_validation_class_fails_closed(self):
        y = np.array([0, 1, 0, 0])
        with self.assertRaisesRegex(ValueError, "K selection/calibration would be undefined"):
            require_binary_fit_val(y, np.array([0, 1]), np.array([2, 3]), seed=3, fold=1)

    def test_two_classes_in_fit_and_validation_pass(self):
        y = np.array([0, 1, 0, 1])
        require_binary_fit_val(y, np.array([0, 1]), np.array([2, 3]), seed=0, fold=0)

    def test_validation_and_test_are_scored_by_one_fitted_model(self):
        instances = []

        class FakeVectorizer:
            def __init__(self, **kwargs):
                self.kwargs = kwargs

            def fit(self, rows):
                self.fitted_rows = list(rows)
                return self

            def transform(self, rows):
                return np.arange(len(rows), dtype=float).reshape(-1, 1)

        class FakeForest:
            def __init__(self, **kwargs):
                self.fit_calls = 0
                instances.append(self)

            def fit(self, x, y):
                self.fit_calls += 1
                self.scale = 0.1 + float(np.sum(x))
                return self

            def predict_proba(self, x):
                p = np.full(len(x), self.scale)
                return np.column_stack([1.0 - p, p])

        ensemble = types.ModuleType("sklearn.ensemble")
        ensemble.RandomForestClassifier = FakeForest
        extraction = types.ModuleType("sklearn.feature_extraction")
        extraction.DictVectorizer = FakeVectorizer
        sklearn = types.ModuleType("sklearn")
        sklearn.ensemble = ensemble
        sklearn.feature_extraction = extraction
        fake_modules = {
            "sklearn": sklearn,
            "sklearn.ensemble": ensemble,
            "sklearn.feature_extraction": extraction,
        }
        feats = [{"x": i} for i in range(4)]
        with patch.dict(sys.modules, fake_modules):
            val_scores, test_scores = fit_val_test_scores(
                feats, np.array([0, 1]), np.array([2]), np.array([3]),
                np.array([0, 1, 0, 1]), seed=7,
            )
        self.assertEqual(len(instances), 1)
        self.assertEqual(instances[0].fit_calls, 1)
        self.assertEqual(val_scores.tolist(), test_scores.tolist())


class ObservationWindowTests(unittest.TestCase):
    def test_shuffle_preserves_prefix_multiset_and_excludes_later_calls(self):
        out = shuffled_prefix([1, 2, 2, 3, 900, 901], 4, np.random.default_rng(5))
        self.assertEqual(sorted(out.tolist()), [1, 2, 2, 3])

    def test_contiguous_window_preserves_adjacency(self):
        rng = np.random.default_rng(4)
        out = random_contiguous_window(np.arange(20), 5, rng)
        self.assertEqual(len(out), 5)
        self.assertTrue(np.all(np.diff(out) == 1))

    def test_random_subsequence_preserves_order_and_budget(self):
        rng = np.random.default_rng(4)
        out = random_ordered_subsequence(np.arange(20), 5, rng)
        self.assertEqual(len(out), 5)
        self.assertTrue(np.all(np.diff(out) > 0))

    def test_short_trace_is_not_padded(self):
        trace = np.array([3, 4])
        self.assertEqual(random_contiguous_window(trace, 5, np.random.default_rng(1)).tolist(), [3, 4])
        self.assertEqual(random_ordered_subsequence(trace, 5, np.random.default_rng(1)).tolist(), [3, 4])


class InnerSelectionTests(unittest.TestCase):
    def setUp(self):
        self.by = {s: i for i, s in enumerate('abcdef')}
        self.families = {s: s for s in self.by}
        self.y = np.array([0, 1, 0, 1, 0, 1])
        self.splits = [(['c', 'd'], ['a', 'b']), (['a', 'b'], ['c', 'd'])]

    def check(self, splits=None, calibration=None, y=None, families=None):
        return checked_inner_indices(
            self.splits if splits is None else splits, self.by,
            self.y if y is None else y, list('abcd'),
            list('ef') if calibration is None else calibration,
            self.families if families is None else families, seed=0, fold=0,
        )

    def test_calibration_never_enters_selection(self):
        for train, validation in self.check():
            self.assertTrue(set(train) | set(validation) <= {0, 1, 2, 3})

    def test_calibration_sample_leak_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'samples overlap'):
            self.check(calibration=['a', 'f'])

    def test_calibration_family_leak_is_rejected(self):
        families = dict(self.families, e='a')
        with self.assertRaisesRegex(ValueError, 'families overlap'):
            self.check(families=families)

    def test_single_class_inner_split_is_not_skipped(self):
        with self.assertRaisesRegex(ValueError, 'would be undefined'):
            self.check(y=np.array([0, 0, 0, 1, 0, 1]))

    def test_duplicated_inner_holdout_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'exactly once'):
            self.check(splits=[self.splits[0], self.splits[0]])


if __name__ == "__main__":
    unittest.main()
