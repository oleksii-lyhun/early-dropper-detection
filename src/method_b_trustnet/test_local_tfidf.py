import unittest

import numpy as np
from scipy import sparse

from src.method_b_trustnet.trustnet import Node


class LocalTfidfTests(unittest.TestCase):
    def test_held_out_feature_is_not_in_node_vocabulary(self):
        counts = sparse.csr_matrix([
            [2, 1, 0],
            [1, 3, 0],
            [0, 0, 500],  # held-out-only feature must not affect the node
        ], dtype=np.float32)
        y = np.array([0, 1, 1])
        node = Node(0, np.array([0, 1]), {"a"}, alpha_eta=0.2).fit(counts, y, seed=7)

        np.testing.assert_array_equal(node.feature_mask, [True, True, False])
        self.assertEqual(len(node.tfidf.idf_), 2)
        scores, abstain = node.vote(counts[[2]])
        self.assertEqual(scores.shape, (1,))
        self.assertEqual(abstain.shape, (1,))

    def test_held_out_document_frequency_cannot_change_idf(self):
        base = sparse.csr_matrix([
            [1, 1],
            [1, 0],
            [1, 1],
            [1, 1],
        ], dtype=np.float32)
        changed_holdout = base.copy().tolil()
        changed_holdout[2:, 1] = 0
        changed_holdout = changed_holdout.tocsr()
        y = np.array([0, 1, 0, 1])

        first = Node(0, np.array([0, 1]), {"a"}, alpha_eta=0.2).fit(base, y, seed=3)
        second = Node(0, np.array([0, 1]), {"a"}, alpha_eta=0.2).fit(
            changed_holdout, y, seed=3)
        np.testing.assert_allclose(first.tfidf.idf_, second.tfidf.idf_)

    def test_degenerate_shard_always_abstains(self):
        counts = sparse.csr_matrix([[1, 0], [0, 1]], dtype=np.float32)
        node = Node(0, np.array([0, 1]), {"a"}, alpha_eta=0.2).fit(
            counts, np.array([1, 1]), seed=1)
        scores, abstain = node.vote(counts)
        self.assertTrue(np.isnan(scores).all())
        self.assertTrue(abstain.all())

    def test_alpha_eta_has_no_implicit_default(self):
        with self.assertRaises(TypeError):
            Node(0, np.array([0]), {"a"})
        with self.assertRaises(ValueError):
            Node(0, np.array([0]), {"a"}, alpha_eta=0.0)


if __name__ == "__main__":
    unittest.main()
