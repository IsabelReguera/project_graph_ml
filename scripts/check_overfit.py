"""
Does it overfit? Read from the metrics.csv of runs already trained.

    python scripts/check_overfit.py experiments/capacity_depth/logs

For every run it reports, around the best epoch (the one with the lowest
val_loss, which is the epoch every result is taken from):

  train       mean train_loss over that epoch
  val         val_loss at that epoch
  gap         val - train: how much worse the model is on unseen complexes
  val_rise    val_loss at the last epoch minus the best one: how much the model
              degraded after its best point
  train_fall  how much train_loss kept dropping over the same stretch

Overfitting is the two last columns together: train still falling while val
rises. A large `gap` alone is not overfitting, it is just the task being hard;
a model that never makes val rise has nothing to regularize away.
"""
import argparse
from pathlib import Path

import pandas as pd


def analyse(version_dir):
    metrics = pd.read_csv(version_dir / "metrics.csv")
    if "val_loss" not in metrics or "train_loss" not in metrics:
        return None

    train = metrics[metrics["train_loss"].notna()].groupby("epoch")["train_loss"].mean()
    val = metrics[metrics["val_loss"].notna()].set_index("epoch")["val_loss"]
    if val.empty or train.empty:
        return None

    best = val.idxmin()
    last = val.index.max()
    return {
        "best_epoch": int(best),
        "last_epoch": int(last),
        "train": float(train.get(best, float("nan"))),
        "val": float(val.loc[best]),
        "gap": float(val.loc[best] - train.get(best, float("nan"))),
        "val_rise": float(val.loc[last] - val.loc[best]),
        "train_fall": float(train.get(best, float("nan")) - train.get(last, float("nan"))),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("logs_dir", help="folder holding <run>/version_0/metrics.csv")
    parser.add_argument("--sort", default="gap", help="column to sort by (default gap)")
    args = parser.parse_args()

    logs = Path(args.logs_dir)
    rows = []
    for run_dir in sorted(p for p in logs.glob("*") if p.is_dir()):
        for version_dir in sorted(p for p in run_dir.glob("version_*") if p.is_dir()):
            result = analyse(version_dir)
            if result:
                rows.append({"run": run_dir.name, **result})

    if not rows:
        raise SystemExit(f"no metrics.csv under {logs}")

    table = pd.DataFrame(rows).sort_values(args.sort, ascending=False)
    pd.set_option("display.width", 140)
    print(table.to_string(index=False, float_format=lambda v: f"{v:7.4f}"))

    print("\n  gap        = val - train at the best epoch")
    print("  val_rise   = how much val_loss got worse after the best epoch")
    print("  train_fall = how much train_loss kept falling over the same stretch")
    print("\n  overfitting = val_rise clearly positive AND train_fall clearly positive.")
    print("  A big gap with val_rise near zero means the task is hard, not that the")
    print("  model is memorising: regularising that only makes it worse.")


if __name__ == "__main__":
    main()
