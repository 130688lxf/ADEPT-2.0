import sys
import tempfile
import unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from reporting.report_builder import build_project_report

class TestReportBuilder(unittest.TestCase):
    def test_report_outputs(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)/'demo'; (root/'inputs').mkdir(parents=True); (root/'results').mkdir()
            (root/'inputs'/'phenotypes.csv').write_text('id,t1\nA,1\n',encoding='utf-8')
            (root/'results'/'summary.csv').write_text('trait,delta\nt1,0.1\n',encoding='utf-8')
            md,html=build_project_report(root)
            self.assertTrue(md.exists()); self.assertTrue(html.exists())
            self.assertIn('ADEPT Project Report',md.read_text(encoding='utf-8'))
            self.assertIn('summary.csv',md.read_text(encoding='utf-8'))

if __name__=='__main__': unittest.main()
