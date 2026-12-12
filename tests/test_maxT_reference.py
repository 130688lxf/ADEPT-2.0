import sys
import unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from research_reproducibility.genetic.results_view import load_frozen_maxT_results

class TestFrozenMaxTReference(unittest.TestCase):
    def test_frozen_table_integrity(self):
        df, meta = load_frozen_maxT_results()
        self.assertEqual(len(df),33)
        self.assertEqual(meta['replicates'],20000)
        self.assertEqual(meta['family_size'],33)
        self.assertAlmostEqual(meta['maxT_critical_95'],3.2018341782077835,places=8)

if __name__=='__main__': unittest.main()
