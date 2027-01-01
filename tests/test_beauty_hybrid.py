"""Small counterexamples for the retrospective retrieval benchmark."""
import unittest

import numpy as np

from src.evaluation.beauty_hybrid import (
    bootstrap, fuse, interactions, metrics, observations, rank, valid,
)


class HybridTest(unittest.TestCase):
    def test_global_prefix_avoids_same_day_peers(self):
        data = {"sequences": [[8, 7, 2, 4]], "timestamps": [[3, 3, 5, 5]]}
        h, t, _ = observations(data, np.array([[0, 3, 2]]), True)
        self.assertEqual((h, t.tolist()), ([[8, 7]], [4]))
        with self.assertRaises(ValueError):
            observations(data, np.array([[0, 3, 3]]), True)

    def test_interactions_ignore_future_and_collapse_duplicates(self):
        data = {"sequences": [[0, 0, 1, 2, 3]], "timestamps": [[1, 2, 3, 4, 7]],
                "asins": list("ABCD")}
        np.testing.assert_array_equal(interactions(data, 3).toarray(), [[1, 0, 0, 0]])
        np.testing.assert_array_equal(interactions(data, None).toarray(), [[1, 1, 0, 0]])

    def test_agreement_promotes_candidate_once(self):
        a = np.arange(20)[None, :]
        b = np.array([[20, 1, *range(21, 39)]])
        fused = fuse(a, b, .5, 10)
        valid(fused, 39)
        self.assertEqual(fused[0, :3].tolist(), [1, 0, 20])
        np.testing.assert_array_equal(fuse(a, a, .4, 1), a[:, :10])
        with self.assertRaises(ValueError):
            valid(np.zeros((1, 10), dtype=int), 20)

    def test_rank_ten_and_miss_use_double_precision(self):
        hits = rank(np.tile(np.arange(20), (3, 1)), np.array([9, 10, 0]))
        np.testing.assert_array_equal(hits, [10, 0, 1])
        self.assertAlmostEqual(metrics(hits)["NDCG@10"], (1 / np.log2(11) + 1) / 3, places=13)
        self.assertEqual(metrics(hits)["Recall@5"], 1 / 3)

    def test_paired_bootstrap_cancels_identical_predictions(self):
        r = np.array([0, 1, 7, 0, 2], dtype=np.uint8)
        out = bootstrap(r, r, {"seed": 1, "bootstrap_draws": 100})
        self.assertEqual(out["NDCG@10"]["ci95"], [0, 0])
