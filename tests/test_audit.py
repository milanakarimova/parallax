"""Numerical reproduction check for the secondary descriptive audit."""
from pathlib import Path
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
import pandas as pd

ROOT=Path(__file__).resolve().parent.parent

class AuditTest(unittest.TestCase):
    def test_audit_reproduces(self):
        with tempfile.TemporaryDirectory() as d:
            dst=Path(d)
            shutil.copy2(ROOT/"audit.py", dst/"audit.py")
            for name in ("empirical_results","study_results"):
                shutil.copytree(ROOT/name,dst/name)
            subprocess.run([sys.executable,str(dst/"audit.py")],cwd=dst,
                env={**os.environ,"MPLBACKEND":"Agg"},check=True,capture_output=True)
            for path in (ROOT/"audit_results").glob("*.csv"):
                pd.testing.assert_frame_equal(pd.read_csv(path),
                    pd.read_csv(dst/"audit_results"/path.name),
                    check_exact=False,rtol=1e-7,atol=1e-9)
            self.assertGreater((dst/"audit_results/audit.svg").stat().st_size,100)

if __name__=="__main__":
    unittest.main()

