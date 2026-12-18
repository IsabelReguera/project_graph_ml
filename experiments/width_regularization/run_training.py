"""
Width and regularization ladder, on v4 with one layer.

    python experiments/width_regularization/run_training.py --list
    python experiments/width_regularization/run_training.py
    python experiments/width_regularization/run_training.py --only gmn_big

8 runs: {gmn, baseline} x {small, medium, big, xl}. The size axis is a regime:
hidden sizes, distance resolution, dropout and weight decay move together, each
level getting the regularization its generalization gap calls for. A difference
between two levels is therefore not attributable to the width alone.

The levels come from the overfitting check on capacity_depth: every `small` run
had a gap (val - train at the best epoch) between -0.33 and 0.68 with a flat
val_loss afterwards, while every `big` one had 0.10 to 1.69 with val rising and
train still falling. So small is under-regularized at 0.2 / 0.01 and big is far
over its budget.

Output:
    logs/<name>/version_0/{metrics.csv, hparams.yaml, best.ckpt}
    runs.csv   one row per run, with the generalization numbers alongside the
               metrics, so the question this experiment asks is in the table
"""
import argparse
import shutil
import time
from copy import deepcopy
from datetime import datetime
from pathlib import Path

import pandas as pd

from gmnbind.training import _resolve, build_model, load_config, train

HERE = Path(__file__).resolve().parent
CONFIG = HERE / "config.yaml"
RUNS_CSV = HERE / "runs.csv"

MODELS = ["gmn", "baseline"]

# Each level carries its own regularization: the gap measured on capacity_depth
# says small has nothing to memorise while big memorises heavily.
SIZES = {
    "small":  {"dims": [64, 32],   "n_rbf": 16, "dropout_p": 0.10, "l2_norm": 0.005},
    "medium": {"dims": [128, 64],  "n_rbf": 24, "dropout_p": 0.25, "l2_norm": 0.02},
    "big":    {"dims": [256, 128], "n_rbf": 32, "dropout_p": 0.45, "l2_norm": 0.05},
    # xl keeps big's regularization on purpose: with dropout and weight decay held
    # equal, xl against big is the one comparison in this ladder that isolates the
    # width alone.
    "xl":     {"dims": [384, 192], "n_rbf": 40, "dropout_p": 0.45, "l2_norm": 0.05},
}


def grid():
    """The 8 runs, cheapest first. Name: <model>_<size>."""
    return [{"name": f"{model}_{size}", "model_type": model, "size": size}
            for size in SIZES for model in MODELS]


def run_config(base, run):
    cfg = deepcopy(base)
    size = SIZES[run["size"]]
    cfg["model"]["model_type"] = run["model_type"]
    cfg["model"]["node_embedding_dims"] = list(size["dims"])
    cfg["model"]["edge_embedding_dims"] = list(size["dims"])
    cfg["model"]["n_rbf"] = size["n_rbf"]
    cfg["model"]["dropout_p"] = size["dropout_p"]
    cfg["model"]["l2_norm"] = size["l2_norm"]
    cfg["model"]["experiment_name"] = run["name"]
    return cfg


def count_parameters(cfg):
    model = build_model(cfg["model"], cfg["data"]["processed_dir"])
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def generalization(version_dir):
    """
    Train against validation around the best epoch, read from metrics.csv.

    gap        val - train at the best epoch. Inflated by dropout, which is on
               while the train loss is computed and off for the validation, so
               it compares across runs only at equal dropout.
    val_rise   how much val_loss degraded after the best epoch
    train_fall how much train_loss kept falling over the same stretch
               Both positive together is overfitting.
    """
    metrics = pd.read_csv(Path(version_dir) / "metrics.csv")
    train_loss = metrics[metrics["train_loss"].notna()].groupby("epoch")["train_loss"].mean()
    val_loss = metrics[metrics["val_loss"].notna()].set_index("epoch")["val_loss"]
    if val_loss.empty or train_loss.empty:
        return {}
    best, last = val_loss.idxmin(), val_loss.index.max()
    return {
        "train_at_best": float(train_loss.get(best, float("nan"))),
        "gap": float(val_loss.loc[best] - train_loss.get(best, float("nan"))),
        "val_rise": float(val_loss.loc[last] - val_loss.loc[best]),
        "train_fall": float(train_loss.get(best, float("nan")) - train_loss.get(last, float("nan"))),
    }


def already_done():
    return set(pd.read_csv(RUNS_CSV)["name"]) if RUNS_CSV.exists() else set()


def save_row(row):
    previous = pd.read_csv(RUNS_CSV) if RUNS_CSV.exists() else pd.DataFrame()
    pd.concat([previous, pd.DataFrame([row])], ignore_index=True).to_csv(RUNS_CSV, index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--list", action="store_true", help="print the grid and exit")
    parser.add_argument("--only", default=None, help="comma-separated run names")
    parser.add_argument("--redo", action="store_true", help="retrain what is in runs.csv")
    args = parser.parse_args()

    base = load_config(CONFIG)
    runs = grid()

    if args.only:
        wanted = {n.strip() for n in args.only.split(",")}
        unknown = wanted - {r["name"] for r in runs}
        if unknown:
            raise SystemExit(f"unknown run name(s): {sorted(unknown)}")
        runs = [r for r in runs if r["name"] in wanted]

    done = set() if args.redo else already_done()

    if args.list:
        print(f"{'run':20s} {'model':9s} {'size':7s} {'dims':12s} {'n_rbf':>5s} "
              f"{'drop':>5s} {'l2':>6s} {'params':>9s} status")
        for r in runs:
            size = SIZES[r["size"]]
            n_params = count_parameters(run_config(base, r))
            print(f"{r['name']:20s} {r['model_type']:9s} {r['size']:7s} "
                  f"{str(size['dims']):12s} {size['n_rbf']:>5d} {size['dropout_p']:>5.2f} "
                  f"{size['l2_norm']:>6.3f} {n_params:>9,d} "
                  f"{'done' if r['name'] in done else '-'}")
        return

    todo = [r for r in runs if r["name"] not in done]
    print(f"{len(todo)} run(s) to train, {len(runs) - len(todo)} already in runs.csv\n")

    for i, run in enumerate(todo, start=1):
        cfg = run_config(base, run)
        size = SIZES[run["size"]]
        n_params = count_parameters(cfg)

        print("=" * 78)
        print(f"[{i}/{len(todo)}] {run['name']}   ({run['model_type']}, {run['size']}, "
              f"{size['dims']}, dropout {size['dropout_p']}, l2 {size['l2_norm']}, "
              f"{n_params:,} parameters)")
        print("=" * 78)

        version_dir = _resolve(cfg["data"]["log_dir"]) / run["name"] / "version_0"
        if version_dir.exists():
            shutil.rmtree(version_dir)

        started = time.time()
        result = train(cfg, version=0)
        minutes = (time.time() - started) / 60

        save_row({
            "name": run["name"],
            "model_type": run["model_type"],
            "size": run["size"],
            "node_dims": str(size["dims"]),
            "n_rbf": size["n_rbf"],
            "dropout_p": size["dropout_p"],
            "l2_norm": size["l2_norm"],
            "seed": cfg["data"]["seed"],
            "n_params": n_params,
            **{k: v for k, v in result.items() if k not in ("log_dir", "version")},
            **generalization(result["log_dir"]),
            "log_dir": str(Path(result["log_dir"]).relative_to(HERE.parents[1])),
            "minutes": round(minutes, 1),
            "finished_at": datetime.now().isoformat(timespec="seconds"),
        })
        print(f"\n-> best epoch {result['best_epoch']} of {result['n_epochs']}, "
              f"val_loss {result['val_loss']:.4f}, {minutes:.1f} min\n")

    print(f"done. results in {RUNS_CSV.relative_to(HERE.parents[1])}")


if __name__ == "__main__":
    main()
