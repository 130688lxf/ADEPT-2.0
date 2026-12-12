from __future__ import annotations
import sys
import unittest
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ENGINE = ROOT / "mating_engine"
sys.path.insert(0, str(ENGINE))


class TestAdeptSourcePackage(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import mateagent
        import mateagent_manifest
        import mateagent_multitrait
        import mussel_pipeline
        import mussel_power_curve
        import pig_epik_pipeline_v6
        import pig_epistasis_pipeline
        import pig_multigen_figures
        cls.modules = {
            "mateagent": mateagent,
            "manifest": mateagent_manifest,
            "multitrait": mateagent_multitrait,
            "mussel": mussel_pipeline,
            "power": mussel_power_curve,
            "pig_epik": pig_epik_pipeline_v6,
            "pig_epi": pig_epistasis_pipeline,
            "pig_multigen": pig_multigen_figures,
        }

    def test_core_modules_import(self):
        self.assertEqual(len(self.modules), 8)

    def test_genotype_coding_on_synthetic_matrix(self):
        P = self.modules["pig_epik"]
        X = np.array([
            [0, 1, 2, 0],
            [1, 1, 0, 2],
            [2, 0, 1, 1],
            [0, 2, 2, 1],
            [1, 0, 0, 2],
            [2, 1, 1, 0],
        ], dtype=float)
        Ha, Hd = P.noia(X)
        self.assertEqual(Ha.shape, X.shape)
        self.assertEqual(Hd.shape, X.shape)
        self.assertTrue(np.isfinite(Ha).all())
        self.assertTrue(np.isfinite(Hd).all())

    def test_haplotype_to_genotype_on_synthetic_array(self):
        M = self.modules["mussel"]
        H = np.array([
            [[0, 1], [1, 1]],
            [[0, 0], [1, 0]],
            [[1, 1], [0, 1]],
        ], dtype=np.int8)
        G = M.hap_to_geno(H)
        np.testing.assert_array_equal(G, np.array([[1, 2], [0, 1], [2, 1]], dtype=float))

    def test_multitrait_is_explicitly_not_wired_into_main_driver(self):
        M = self.modules["mateagent"]
        with self.assertRaises(NotImplementedError):
            M.stage_allocate_multitrait()

    def test_defaults_preserve_single_trait_scope(self):
        defaults = self.modules["mateagent"].DEFAULTS
        self.assertFalse(defaults["multitrait"])
        self.assertTrue(defaults["calibrate"] is False)
        self.assertEqual(defaults["epi_kernel"], "MULT_t")


if __name__ == "__main__":
    unittest.main(verbosity=2)
