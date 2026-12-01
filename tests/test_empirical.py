"""Re-run the empirical study and verify all published numerical outputs."""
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

class EmpiricalTest(unittest.TestCase):
    def test_replicates(self):
        df = pd.read_csv(ROOT / "empirical_results/replicates.csv")
        self.assertEqual(len(df), 90)
        self.assertTrue(np.isfinite(df.select_dtypes("number").to_numpy()).all())

    def test_reproduction(self):
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder)
            shutil.copy2(ROOT / "empirical.py", target / "empirical.py")
            args = [sys.executable, str(target / "empirical.py")]
            if os.environ.get("DATA_FILE"):
                args.append(str(Path(os.environ["DATA_FILE"]).resolve()))
            subprocess.run(args, cwd=target, env={**os.environ,"MPLBACKEND":"Agg"},
                           capture_output=True, text=True, check=True)
            for path in (ROOT / "empirical_results").glob("*.csv"):
                pd.testing.assert_frame_equal(pd.read_csv(path),
                    pd.read_csv(target / "empirical_results" / path.name),
                    check_exact=False, rtol=1e-7, atol=1e-9)
            self.assertGreater((target / "empirical_results/empirical.svg").stat().st_size, 100)

if __name__ == "__main__":
    unittest.main()

