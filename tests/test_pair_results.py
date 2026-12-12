import sys
import unittest
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mating_engine.pair_results import summarise_pair_folds


class TestPairResultPostprocessing(unittest.TestCase):
    def make_rows(self):
        rows=[]
        for seed, delta in zip([2024, 2125, 2226, 2327, 2428], [0.01, 0.02, 0.003, 0.004, 0.005]):
            rows.append(dict(trait="ELMP", type="MULT", snp_i="rs1", snp_j="rs2", seed=seed, d_vs_AGG=delta, is_trans=True))
        for seed, delta in zip([2024, 2125, 2226, 2327, 2428], [0.01, 0.02, -0.003, 0.004, 0.005]):
            rows.append(dict(trait="ELMP", type="MULT", snp_i="rs3", snp_j="rs4", seed=seed, d_vs_AGG=delta, is_trans=True))
        for seed, delta in zip([2024, 2125, 2226, 2327], [0.01, 0.02, 0.003, 0.004]):
            rows.append(dict(trait="ELMP", type="MULT", snp_i="rs5", snp_j="rs6", seed=seed, d_vs_AGG=delta, is_trans=True))
        for seed, delta in zip([2024, 2125, 2226, 2327, 2428], [0.01, 0.02, 0.003, 0.004, 0.005]):
            rows.append(dict(trait="ELMP", type="DD", snp_i="rs7", snp_j="rs8", seed=seed, d_vs_AGG=delta, is_trans=True))
        return pd.DataFrame(rows)

    def test_five_of_five_and_formal_interchromosomal_gate(self):
        summary, formal, audit = summarise_pair_folds(self.make_rows())
        good = summary[(summary.snp_i == "rs1") & (summary.snp_j == "rs2")].iloc[0]
        self.assertTrue(bool(good.five_of_five_retained))
        self.assertTrue(bool(good.formal_routing_eligible_pending_trait_gate))
        self.assertEqual(len(formal), 1)
        self.assertEqual(audit["expected_validation_folds"], 5)

    def test_negative_and_incomplete_pairs_are_not_retained(self):
        summary, formal, _ = summarise_pair_folds(self.make_rows())
        self.assertFalse(bool(summary[(summary.snp_i == "rs3")].iloc[0].five_of_five_retained))
        self.assertFalse(bool(summary[(summary.snp_i == "rs5")].iloc[0].five_of_five_retained))
        self.assertEqual(len(formal), 1)

    def test_non_mult_pair_not_formal(self):
        summary, formal, _ = summarise_pair_folds(self.make_rows())
        dd = summary[summary.type == "DD"].iloc[0]
        self.assertTrue(bool(dd.five_of_five_retained))
        self.assertFalse(bool(dd.formal_routing_eligible_pending_trait_gate))

    def test_chromosome_labels_are_normalised(self):
        rows=[]
        for seed, delta in zip([1,2,3,4,5],[.01,.02,.03,.04,.05]):
            rows.append(dict(trait="T", type="MULT", snp_i="a", snp_j="b", seed=seed,
                             d_vs_AGG=delta, chr_i="chr1", chr_j="1"))
        summary, formal, _ = summarise_pair_folds(pd.DataFrame(rows))
        self.assertEqual(summary.iloc[0].chromosome_status, "CIS")
        self.assertEqual(len(formal), 0)

    def test_missing_trans_evidence_does_not_formally_route(self):
        rows=[]
        for seed, delta in zip([1,2,3,4,5],[.01,.02,.03,.04,.05]):
            rows.append(dict(trait="T", type="MULT", snp_i="a", snp_j="b", seed=seed,
                             d_vs_AGG=delta))
        summary, formal, _ = summarise_pair_folds(pd.DataFrame(rows))
        self.assertTrue(bool(summary.iloc[0].five_of_five_retained))
        self.assertEqual(summary.iloc[0].chromosome_status, "UNVERIFIED")
        self.assertEqual(len(formal), 0)

    def test_duplicate_fold_is_rejected(self):
        df=self.make_rows()
        df=pd.concat([df,df.iloc[[0]]],ignore_index=True)
        with self.assertRaises(ValueError):
            summarise_pair_folds(df)


if __name__ == "__main__":
    unittest.main()
