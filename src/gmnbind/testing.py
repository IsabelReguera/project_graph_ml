"""
Evaluation of trained checkpoints on held-out data.

`train()` only fits. This module scores a checkpoint again, and runs the protocol the
literature reports on: **5-fold cross-validation**, each fold's model evaluated on that
fold's own held-out complexes, summarized as mean +/- std over the folds.

    from gmnbind.testing import evaluate_folds, summarize
    folds = evaluate_folds("experiments/cross_validation/logs", "gmn_small",
                           "data/index/splits/v2020_casf_cv5", "data/processed/v4_wide")
    print(summarize(folds))

or from the command line, over every run of an experiment:

    python -m gmnbind.testing experiments/cross_validation/logs \
        --processed-dir data/processed/v4_wide \
        --cv-dir data/index/splits/v2020_casf_cv5

The metrics are the six of `gmnbind.metrics.all_metrics`; R, RMSE, MAE, SD and CI are the
five the benchmark tables report.

A single split can still be scored with `--split <file>`, which evaluates every
version_0 checkpoint on that one file instead.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from gmnbind.data.complex_dataset import ComplexDataset, complex_collate_fn
from gmnbind.metrics import all_metrics
from gmnbind.training import MODELS, _resolve


def load_codes(path):
    """The PDB codes of a split file, one per line or whitespace separated."""
    return sorted(_resolve(path).read_text().split())


def available_codes(processed_dir, codes):
    """Only the codes whose graphs exist in this data version."""
    processed_dir = _resolve(processed_dir)
    return [c for c in codes if (processed_dir / f"ligand_{c}.pt").exists()]


def predict(model, processed_dir, codes, batch_size=32, device=None):
    """
    Predictions of one model over a list of codes.

    Returns a DataFrame with code, y_true, y_pred. Batches are collated by hand
    rather than through a DataLoader: the workers would re-import __main__ under
    spawn, which breaks on Windows inside a notebook.
    """
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model = model.to(device).eval()

    codes = available_codes(processed_dir, codes)
    dataset = ComplexDataset(_resolve(processed_dir), codes)

    rows = []
    with torch.no_grad():
        for start in range(0, len(dataset), batch_size):
            chunk = [dataset[i] for i in range(start, min(start + batch_size, len(dataset)))]
            prot, lig = complex_collate_fn(chunk)
            prot, lig = prot.to(device), lig.to(device)
            y_hat = model(prot, lig).cpu().numpy().ravel()
            y = prot.y.squeeze(-1).cpu().numpy().ravel()
            rows.append(pd.DataFrame({"code": codes[start:start + len(y)],
                                      "y_true": y, "y_pred": y_hat}))
    return pd.concat(rows, ignore_index=True)


METRICS = ["pearson", "rmse", "mae", "sd", "ci", "spearman"]


def evaluate(model, processed_dir, codes, batch_size=32, device=None):
    """The six metrics of one model over a list of codes, plus the predictions."""
    predictions = predict(model, processed_dir, codes, batch_size, device)
    y, y_pred = predictions["y_true"].values, predictions["y_pred"].values
    metrics = all_metrics(y, y_pred)
    metrics["n"] = len(predictions)
    return metrics, predictions


def load_from_checkpoint(ckpt_path, model_type):
    model = MODELS[model_type].load_from_checkpoint(Path(ckpt_path), map_location="cpu")
    return model.eval()


def evaluate_checkpoint(ckpt_path, model_type, processed_dir, codes,
                        batch_size=32, device=None):
    model = load_from_checkpoint(ckpt_path, model_type)
    return evaluate(model, processed_dir, codes, batch_size, device)


def model_type_of(run_name):
    """gmn or baseline, from the run name; every experiment prefixes it."""
    return "gmn" if run_name.startswith("gmn") else "baseline"


def find_checkpoints(logs_dir):
    """
    Every best.ckpt under a logs folder, as (run_name, path).

    Covers both layouts: <run>/version_0/best.ckpt for the single-split experiments
    and <run>/fold_i/best.ckpt if cross-validation was run with checkpoints on.
    """
    logs_dir = _resolve(logs_dir)
    found = []
    for run_dir in sorted(p for p in logs_dir.glob("*") if p.is_dir()):
        for ckpt in sorted(run_dir.glob("*/best.ckpt")):
            label = run_dir.name if ckpt.parent.name == "version_0" \
                else f"{run_dir.name}/{ckpt.parent.name}"
            found.append((label, ckpt))
    return found


def evaluate_folds(logs_dir, run, codes, processed_dir, batch_size=32, device=None):
    """
    Every fold's checkpoint of one run, scored on the SAME held-out set.

    The five models of a run differ only in which folds they were trained on, so the
    spread over the rows measures how much the training split moves the result. The
    codes are external to every fold (CASF-2016 is in none of them), so this is a
    genuine test, not the validation the models were selected on.
    """
    run_dir = _resolve(logs_dir) / run
    checkpoints = sorted(run_dir.glob("fold_*/best.ckpt"))
    if not checkpoints:
        raise FileNotFoundError(f"No fold_*/best.ckpt under {run_dir}")
    rows = []
    for ckpt in checkpoints:
        metrics, _ = evaluate_checkpoint(ckpt, model_type_of(run), processed_dir,
                                         codes, batch_size, device)
        rows.append({"fold": ckpt.parent.name, **metrics})
    return pd.DataFrame(rows)


def summarize(folds, metrics=None):
    """mean and std over the folds, for every metric. std is the sample std (N-1)."""
    metrics = metrics or [c for c in METRICS if c in folds.columns]
    return {m: {"mean": float(folds[m].mean()), "std": float(folds[m].std())}
            for m in metrics}


def as_row(summary, decimals=3):
    """One benchmark-table row: 'mean +/- std' per metric, in the usual order."""
    return {m: f"{s['mean']:.{decimals}f} +/- {s['std']:.{decimals}f}"
            for m, s in summary.items()}


def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="Evaluate every checkpoint of an experiment on a held-out split.")
    parser.add_argument("logs_dir", help="experiments/<name>/logs")
    parser.add_argument("--processed-dir", required=True,
                        help="data/processed/<version>; must match what the runs were trained on")
    parser.add_argument("--split", default="data/index/splits/v2020_casf/test.txt",
                        help="the held-out set every checkpoint is scored on")
    parser.add_argument("--out", default=None, help="CSV to write (default: alongside logs_dir)")
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    codes = load_codes(args.split)
    found = find_checkpoints(args.logs_dir)
    if not found:
        raise SystemExit(f"No best.ckpt under {args.logs_dir}")
    print(f"{len(found)} checkpoint(s), {len(codes)} codes from {Path(args.split).name}\n")

    rows = []
    for label, ckpt in found:
        run = label.split("/")[0]
        metrics, _ = evaluate_checkpoint(ckpt, model_type_of(run), args.processed_dir,
                                         codes, args.batch_size)
        rows.append({"run": run, "checkpoint": label, **metrics})
        print(f"  {label:30s} R {metrics['pearson']:.3f}  RMSE {metrics['rmse']:.3f}  "
              f"MAE {metrics['mae']:.3f}  SD {metrics['sd']:.3f}  CI {metrics['ci']:.3f}")

    per_checkpoint = pd.DataFrame(rows)
    out = Path(args.out) if args.out else _resolve(args.logs_dir).parent / "test_metrics.csv"
    per_checkpoint.to_csv(out, index=False)

    # one row per run: the folds of a run collapse into mean +/- std
    print("\n" + "=" * 78)
    print(f"{'run':20s} {'R':>17s} {'RMSE':>17s} {'MAE':>17s} {'SD':>17s} {'CI':>17s}")
    summary_rows = []
    for run, group in per_checkpoint.groupby("run", sort=False):
        summary = summarize(group)
        line = as_row(summary)
        summary_rows.append({"run": run, "n_checkpoints": len(group),
                             **{f"{m}_{k}": v for m, s in summary.items()
                                for k, v in s.items()}})
        print(f"{run:20s} " + " ".join(f"{line[m]:>17s}" for m in ("pearson", "rmse",
                                                                   "mae", "sd", "ci")))
    pd.DataFrame(summary_rows).to_csv(out.with_name(out.stem + "_summary.csv"), index=False)
    print(f"\nwritten to {out} and {out.with_name(out.stem + '_summary.csv')}")


if __name__ == "__main__":
    main()
