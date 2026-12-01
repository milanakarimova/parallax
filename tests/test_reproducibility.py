"""Regression check for reproducible, committed numerical outputs."""
from pathlib import Path
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent

class ReproducibilityTest(unittest.TestCase):
    def test_replicate_count(self):
        frame = pd.read_csv(ROOT / "study_results/replicates.csv")
        self.assertEqual(len(frame), 120)
        self.assertTrue(np.isfinite(frame.select_dtypes("number").to_numpy()).all())

    def test_reproduce_committed_outputs(self):
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder)
            for script in ("run.py", "study.py"):
                shutil.copy2(ROOT / script, target / script)
                subprocess.run([sys.executable, str(target / script)], cwd=target,
                               env={**os.environ, "MPLBACKEND": "Agg"}, check=True,
                               capture_output=True, text=True)
            for subdir in ("results", "study_results"):
                expected = sorted((ROOT / subdir).glob("*.csv"))
                self.assertTrue(expected)
                for path in expected:
                    actual = target / subdir / path.name
                    self.assertTrue(actual.exists(), str(actual))
                    pd.testing.assert_frame_equal(pd.read_csv(path), pd.read_csv(actual),
                                                  check_exact=False, rtol=1e-7, atol=1e-9)
                for plot in (ROOT / subdir).glob("*.svg"):
                    self.assertTrue((target / subdir / plot.name).stat().st_size > 100)

if __name__ == "__main__":
    unittest.main()

