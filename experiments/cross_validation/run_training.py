"""
5-fold cross-validation of the configurations the paper rests on.

    {gmn, baseline} x [ v4 small L1, v4 big L1, v6 small L3 ]

Six configurations, five folds each: 30 trainings. Every fold of a configuration
shares the same config, seed and schedule, so the spread across folds measures the
data split and nothing else.

The two v4 entries carry the main claim (cross-attention against two independent
GNNs, at low and at high capacity). The v6 entry carries the second one: on a graph
that is almost pure topology, depth pays for the gmn and not for the baseline
(1.8641 against 2.0084 at one layer, while the baseline stayed flat at ~1.94).

What lands where:
    logs/<name>/fold_i/         metrics.csv, hparams.yaml and best.ckpt of each fold
    logs/<name>/cv_folds.csv    one row per fold
    logs/<name>/cv_summary.json mean and std of every metric
    runs.csv                    ONE row per configuration: mean and std over the folds

runs.csv is the grouped view - no per-fold rows. The per-fold detail stays inside each
run folder for anyone who wants to check it.

Usage:
    python experiments/cross_validation/run_training.py            # all of them, resuming
    python experiments/cross_validation/run_training.py --list     # preview, trains nothing
    python experiments/cross_validation/run_training.py --only gmn_v6_small_L3
"""
import argparse
import time
from copy import deepcopy
from datetime import datetime
from pathlib import Path

import pandas as pd

from gmnbind.cross_validation import cross_validate
from gmnbind.training import _resolve, build_model, load_config

HERE = Path(__file__).resolve().parent
CONFIG = HERE / "config.yaml"
RUNS_CSV = HERE / "runs.csv"
CV_DIR = "data/index/splits/v2020_casf_cv5"

MODELS = ["gmn", "baseline"]

VERSIONS = {
    "v4": "data/processed/v4_wide",      # protein 8 A, ligand 5 A: many neighbours per node
    "v6": "data/processed/v6_narrow",    # protein 5 A, ligand 2.75 A: few neighbours per node
}

# Per size, the regularization that measured best for that size - not a single value
# imposed on both. `small` at dropout 0.35 scored 1.8868 in capacity_depth against
# 1.7910 at 0.10, so forcing big's regularization on it would handicap it by about
# 0.1 val_loss. The cost is that small against big still mixes width with
# regularization; isolating the width alone was what xl against big did, and it
# answered: wider does not help.
SIZES = {
    "small": {"dims": [64, 32],   "n_rbf": 16, "dropout_p": 0.10, "l2_norm": 0.005},
    "big":   {"dims": [256, 128], "n_rbf": 32, "dropout_p": 0.35, "l2_norm": 0.01},
}

# One entry per architecture; each is run for both models, over all 5 folds.
CONFIGURATIONS = [
    {"version": "v4", "size": "small", "layers": 1},
    {"version": "v4", "size": "big",   "layers": 1},
    {"version": "v6", "size": "small", "layers": 3},
]


def grid():
    """The 6 configurations. Name: <model>_<version>_<size>_L<layers>."""
    return [{"name": f"{model}_{c['version']}_{c['size']}_L{c['layers']}",
             "model_type": model, **c}
            for c in CONFIGURATIONS for model in MODELS]


def run_config(base, run):
    cfg = deepcopy(base)
    size = SIZES[run["size"]]
    cfg["data"]["processed_dir"] = VERSIONS[run["version"]]
    cfg["model"]["model_type"] = run["model_type"]
    cfg["model"]["num_layers"] = run["layers"]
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


def already_done():
    if not RUNS_CSV.exists():
        return set()
    return set(pd.read_csv(RUNS_CSV)["name"])


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--list", action="store_true", help="show the configurations and exit")
    parser.add_argument("--only", nargs="*", help="run only these names")
    parser.add_argument("--cv-dir", default=CV_DIR)
    args = parser.parse_args()

    base = load_config(CONFIG)
    runs = grid()
    if args.only:
        runs = [r for r in runs if r["name"] in set(args.only)]
    done = already_done()

    if args.list:
        print(f"{'run':26s} {'model':9s} {'data':5s} {'L':>2s} {'size':6s} {'dims':12s} "
              f"{'n_rbf':>5s} {'drop':>5s} {'l2':>6s} {'params':>9s} status")
        for r in runs:
            size = SIZES[r["size"]]
            n_params = count_parameters(run_config(base, r))
            print(f"{r['name']:26s} {r['model_type']:9s} {r['version']:5s} {r['layers']:>2d} "
                  f"{r['size']:6s} {str(size['dims']):12s} {size['n_rbf']:>5d} "
                  f"{size['dropout_p']:>5.2f} {size['l2_norm']:>6.3f} {n_params:>9,d} "
                  f"{'done' if r['name'] in done else '-'}")
        return

    todo = [r for r in runs if r["name"] not in done]
    print(f"{len(todo)} configuration(s) to run, 5 folds each "
          f"({len(done)} already in runs.csv)\n")

    for i, run in enumerate(todo, start=1):
        size = SIZES[run["size"]]
        cfg = run_config(base, run)
        n_params = count_parameters(cfg)
        print("=" * 78)
        print(f"[{i}/{len(todo)}] {run['name']}   ({run['model_type']}, {run['version']}, "
              f"{run['layers']} layer(s), {size['dims']}, dropout {size['dropout_p']}, "
              f"l2 {size['l2_norm']}, {n_params:,} parameters)")
        print("=" * 78)

        started = time.time()
        folds, summary = cross_validate(cfg, cv_dir=args.cv_dir,
                                        out_dir=_resolve(cfg["data"]["log_dir"]) / run["name"])
        minutes = (time.time() - started) / 60

        # one row per configuration: the grouped view, no per-fold rows
        row = {
            "name": run["name"],
            "model_type": run["model_type"],
            "data_version": run["version"],
            "num_layers": run["layers"],
            "size": run["size"],
            "node_dims": str(size["dims"]),
            "n_rbf": size["n_rbf"],
            "dropout_p": size["dropout_p"],
            "l2_norm": size["l2_norm"],
            "n_params": n_params,
            "n_folds": len(folds),
            "best_epoch_mean": float(folds["best_epoch"].mean()),
            "best_epoch_std": float(folds["best_epoch"].std()),
        }
        for metric, stats in summary.items():          # val_loss, val_mae, val_pearson, ...
            row[f"{metric}_mean"] = stats["mean"]
            row[f"{metric}_std"] = stats["std"]
        row["minutes"] = round(minutes, 1)
        row["finished_at"] = datetime.now().isoformat(timespec="seconds")

        table = pd.concat([pd.read_csv(RUNS_CSV), pd.DataFrame([row])], ignore_index=True) \
            if RUNS_CSV.exists() else pd.DataFrame([row])
        table.to_csv(RUNS_CSV, index=False)
        print(f"\n-> {run['name']}: val_loss {row['val_loss_mean']:.4f} "
              f"+/- {row['val_loss_std']:.4f}, "
              f"pearson {row['val_pearson_mean']:.4f} +/- {row['val_pearson_std']:.4f}"
              f"   ({minutes:.1f} min)\n")

    print(f"done. results in {RUNS_CSV.relative_to(HERE.parents[1])}")


if __name__ == "__main__":
    main()