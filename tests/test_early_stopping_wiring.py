import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class EarlyStoppingWiringTest(unittest.TestCase):
    def test_batch_script_defaults_to_patience_eight_and_passes_cli_arg(self):
        script = (ROOT / "scripts/run_all_ltsf.sh").read_text()
        self.assertIn('EARLY_STOPPING_PATIENCE="${EARLY_STOPPING_PATIENCE:-8}"', script)
        self.assertIn('--early_stopping_patience "${EARLY_STOPPING_PATIENCE}"', script)

    def test_run_py_exposes_patience_and_registers_early_stopping(self):
        run_py = (ROOT / "runner/run.py").read_text()
        self.assertIn("EarlyStopping", run_py)
        self.assertIn("--early_stopping_patience", run_py)
        self.assertIn("patience=config_args.early_stopping_patience", run_py)


if __name__ == "__main__":
    unittest.main()
