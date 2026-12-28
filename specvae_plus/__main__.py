"""Train and evaluate SpecVAE+ on a forecasting benchmark."""

import argparse
import json
from contextlib import nullcontext
from pathlib import Path

import torch

from .data import PRESETS, load_data
from .model import ModelConfig
from .predictor import Predictor
from .training import evaluate, fit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=PRESETS, required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("datasets"))
    parser.add_argument("--output", type=Path, default=Path("results/specvae_plus"))
    parser.add_argument("--seed", type=int, choices=(1, 2, 3), default=1)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument(
        "--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--eager", action="store_true", help="Disable CUDA graph capture")
    parser.add_argument(
        "--verify-data", action="store_true", help="Require the reference split checksums"
    )
    parser.add_argument(
        "--evaluate",
        type=Path,
        metavar="CHECKPOINT",
        help="Evaluate a saved predictor without training",
    )
    args = parser.parse_args()
    name = args.dataset
    preset = PRESETS[name]
    data = load_data(name, args.data_dir)
    if args.verify_data:
        data.verify(name)
    cfg = ModelConfig(pred_len=preset.horizon, patch_len=preset.patch, n_vars=preset.channels)
    print(
        f"{name}  train/val/test windows {len(data.train)-cfg.seq_len-cfg.pred_len+1}/{len(data.val)}/{len(data.test)}",
        flush=True,
    )
    if args.evaluate:
        predictor = Predictor.load(args.evaluate, args.device)
        if predictor.metadata["dataset"] != name:
            parser.error("The checkpoint was trained on a different dataset")
        scores = evaluate(predictor, data.test, predictor.metadata["seed"])
    else:
        dest = args.output / name / f"seed_{args.seed}"
        dest.mkdir(parents=True, exist_ok=True)
        checkpoint = dest / "predictor.pt"
        if checkpoint.exists() or (dest / "results.json").exists():
            parser.error(f"Run already exists in {dest}. Choose a new --output directory.")
        with torch.cuda.stream(torch.cuda.Stream()) if args.device == "cuda" else nullcontext():
            predictor, report = fit(
                cfg,
                data.train,
                data.val,
                lr=preset.lr,
                batch_size=preset.batch,
                seed=args.seed,
                epochs=args.epochs,
                device=args.device,
                use_graph=not args.eager,
                mean=data.mean,
                std=data.std,
            )
            predictor.save(checkpoint, dataset=name, seed=args.seed)
            scores = evaluate(predictor, data.test, args.seed)
        report.update(dataset=name, seed=args.seed, test=scores)
        (dest / "results.json").write_text(json.dumps(report, indent=2) + "\n")
        print(f"Saved {checkpoint}")
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
