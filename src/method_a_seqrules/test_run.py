import itertools
import unittest

import numpy as np

from src.method_a_seqrules.selection import greedy_select


class GreedySelectTests(unittest.TestCase):
    def test_gain_precedes_weight(self):
        hits = np.array([
            [True, True],
            [False, True],
            [False, False],
        ])

        selected = greedy_select(hits, np.array([0.9, 0.1]), 1,
                                 [(1,), (2,)])

        self.assertEqual(selected, [1])

    def test_weight_breaks_equal_gain(self):
        hits = np.array([
            [True, False],
            [False, True],
        ])

        selected = greedy_select(hits, np.array([0.4, 0.8]), 1,
                                 [(1,), (2,)])

        self.assertEqual(selected, [1])

    def test_lexicographic_code_breaks_equal_gain_and_weight(self):
        hits = np.array([
            [True, True],
            [False, False],
        ])

        selected = greedy_select(hits, np.array([0.5, 0.5]), 1,
                                 [(9,), (1, 5)])

        self.assertEqual(selected, [1])

    def test_selection_is_invariant_to_candidate_column_order(self):
        hits = np.array([
            [True, True, False],
            [True, False, True],
            [False, True, False],
            [False, False, True],
        ])
        weights = np.array([0.5, 0.5, 0.5])
        rules = [(2,), (1,), (3,)]

        selected = greedy_select(hits, weights, 2, rules)
        selected_rules = [rules[j] for j in selected]

        self.assertEqual(selected_rules, [(1,), (3,)])
        for order in itertools.permutations(range(len(rules))):
            permutation = np.asarray(order)
            permuted_rules = [rules[j] for j in permutation]
            permuted = greedy_select(
                hits[:, permutation], weights[permutation], 2, permuted_rules,
            )
            selected_permuted_rules = [permuted_rules[j] for j in permuted]
            self.assertEqual(selected_permuted_rules, selected_rules)

    def test_stops_when_no_candidate_adds_coverage(self):
        hits = np.zeros((3, 2), dtype=bool)

        selected = greedy_select(hits, np.array([0.9, 0.8]), 2,
                                 [(1,), (2,)])

        self.assertEqual(selected, [])

    def test_rejects_metadata_length_mismatch(self):
        hits = np.zeros((2, 2), dtype=bool)

        with self.assertRaisesRegex(ValueError, "must match hits_pos columns"):
            greedy_select(hits, np.array([0.5]), 1, [(1,), (2,)])


if __name__ == "__main__":
    unittest.main()
