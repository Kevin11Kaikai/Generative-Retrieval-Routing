"""Invariants shared by the synthetic example and the aggregate reports."""
import json
import unittest
from dataclasses import replace
from itertools import combinations
from statistics import fmean

import numpy as np

import check_results as audit
from plot_results import build
from demo import simulate
from src.transfer import routing


class PublicResultsTest(unittest.TestCase):
    def test_two_reference_policies_can_disagree(self):
        summaries = list(audit.comparisons())
        self.assertEqual(len(summaries), 6)
        old, _, expanded = summaries[:3]
        self.assertAlmostEqual(old.relative_gain, .043451775, places=7)
        self.assertAlmostEqual(old.retained_gain, .730898567, places=7)
        self.assertLess(expanded.random, expanded.routed)
        self.assertLess(expanded.routed, expanded.graph)
        self.assertIsNone(expanded.retained_gain)

    def test_tables_and_figure_agree_with_aggregates(self):
        root = audit.EVIDENCE.parent
        readme = (root / "README.md").read_text(encoding="utf-8")
        protocol = (root / "docs/experiments.md").read_text(encoding="utf-8")
        for r in audit.comparisons():
            text = readme if r.window == "future" else protocol
            if r.window == "late" and r.snapshot != "original":
                continue
            for x in (r.graph, r.full, r.routed, r.random):
                self.assertIn(f"{x:.8f}"[1:], text)
        self.assertEqual((audit.EVIDENCE / "routing.svg").read_text(encoding="utf-8"), build())

    def test_different_splits_use_different_denominators(self):
        cohorts = audit.rows("cohorts")
        self.assertEqual(sum(int(r["n"]) for r in cohorts if r["part"] == "future"), 280932)
        diagnostic = json.loads((audit.EVIDENCE / "diagnostics.json").read_text())
        beauty = diagnostic["beauty"]["upstream"]
        self.assertEqual(beauty["n"], 22363)
        self.assertEqual(round(beauty["n"] * beauty["metrics"]["fusion"]["Recall@10"]), 1577)

    def test_second_stage_and_targets_do_not_change_inputs(self):
        batch = simulate(24, 31)
        a = set(batch.observed["names"])
        self.assertEqual(len(a), 22)
        self.assertFalse(a & {"user", "target", "tiger", "y"})
        counterfactual = replace(batch, target=np.full(24, -1), second_list=batch.second_list[::-1])
        np.testing.assert_array_equal(counterfactual.ranks()[1], np.zeros(24))
        self.assertTrue(np.any(batch.ranks()[1]))
        np.testing.assert_array_equal(batch.observed["features"], counterfactual.observed["features"])

    def test_half_budget_matches_exhaustive_randomization(self):
        g, f = simulate(8, 21).ranks()
        choices = []
        for chosen in combinations(range(8), 4):
            ranks = g.copy()
            ranks[list(chosen)] = f[list(chosen)]
            choices.append(float(routing.DCG[ranks].mean()))
        self.assertAlmostEqual(fmean(choices), routing.random_metrics(g, f, .5)["NDCG@10"])


if __name__ == "__main__":
    unittest.main()
