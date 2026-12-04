import csv
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))


class CollectSpecVAEResultsTest(unittest.TestCase):
    def write_horizon_csv(self, path, horizon, crps, nd):
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=[
                    "",
                    "model_args",
                    "test_ND",
                    "test_CRPS",
                    "test_NRMSE",
                    "test_MSE",
                    "test_MASE",
                    "horizon",
                ],
            )
            writer.writeheader()
            writer.writerow(
                {
                    "": "0",
                    "model_args": "{}",
                    "test_ND": str(nd),
                    "test_CRPS": str(crps),
                    "test_NRMSE": "0.5",
                    "test_MSE": "1.25",
                    "test_MASE": "0.75",
                    "horizon": str(horizon),
                }
            )

    def test_collects_metrics_and_writes_markdown_table(self):
        from collect_specvae_results import collect_results, write_outputs

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            result_csv = (
                root
                / "etth1"
                / "pred_96"
                / "seed_1"
                / "etth1_SpecVAEModel_CTX96_PRED96_seed1_log_20260608"
                / "horizons_results.csv"
            )
            self.write_horizon_csv(result_csv, horizon=96, crps=0.12345, nd=0.23456)

            rows = collect_results(root)
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["dataset"], "etth1")
            self.assertEqual(rows[0]["horizon"], 96)
            self.assertEqual(rows[0]["seed"], 1)
            self.assertAlmostEqual(rows[0]["test_CRPS"], 0.12345)

            output_dir = root / "summary"
            write_outputs(
                rows,
                output_dir=output_dir,
                datasets=["etth1"],
                horizons=[96],
                metrics=["test_CRPS", "test_ND"],
            )

            table = (output_dir / "specvae_paper_table.md").read_text()
            self.assertIn("| etth1 | 96 | 0.1235 | 0.2346 |", table)
            long_csv = (output_dir / "specvae_all_metrics_long.csv").read_text()
            self.assertIn("etth1,96,1", long_csv)

    def test_reports_missing_dataset_horizon_pairs(self):
        from collect_specvae_results import find_missing_pairs

        rows = [{"dataset": "etth1", "horizon": 96, "seed": 1}]
        missing = find_missing_pairs(rows, datasets=["etth1", "etth2"], horizons=[96, 192])
        self.assertEqual(
            missing,
            [
                {"dataset": "etth1", "horizon": 192},
                {"dataset": "etth2", "horizon": 96},
                {"dataset": "etth2", "horizon": 192},
            ],
        )


if __name__ == "__main__":
    unittest.main()
