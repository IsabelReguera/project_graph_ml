"""
Capacity and depth grid, with the encoder and GELU.

    python experiments/capacity_depth/run_training.py --list
    python experiments/capacity_depth/run_training.py
    python experiments/capacity_depth/run_training.py --only gmn_v5_L3_big

24 runs: {gmn, baseline} x {v4, v5, v6} x {1, 3 layers} x {small, big}.
They all read config.yaml, patched in the keys listed at its top, so any
difference between two runs comes from those and from nothing else.

The grid is ordered by cost, cheapest first: the six small 1-layer runs, then
small 3-layer, then big 1-layer, then big 3-layer. Stopping halfway therefore
leaves complete sub-grids rather than a scattered set.

Output:
    logs/<name>/version_0/{metrics.csv, hparams.yaml, best.ckpt}
    runs.csv   one row per finished run, rewritten after each one (so a crash
               costs only the run in flight and a relaunch resumes)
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

VERSIONS = {
    "v4": "data/processed/v4_wide",      # protein 8 A,   ligand 5 A
    "v5": "data/processed/v5_mid",       # protein 6.5 A, ligand 3.5 A
    "v6": "data/processed/v6_narrow",    # protein 4 A,   ligand 2 A (topology only)
}
MODELS = ["gmn", "baseline"]
DEPTHS = [1, 3]
# the width axis scales the hidden sizes and the distance resolution together
SIZES = {
    "small": {"dims": [64, 32], "n_rbf": 16},
    "big": {"dims": [256, 128], "n_rbf": 32},
}


def grid():
    """The 24 runs, cheapest first. Name: <model>_<version>_L<layers>_<size>."""
    runs = []
    for size in ("small", "big"):
        for depth in DEPTHS:
            for model in MODELS:
                for version in VERSIONS:
                    runs.append({
                        "name": f"{model}_{version}_L{depth}_{size}",
                        "model_type": model, "version": version,
                        "num_layers": depth, "size": size,
                    })
    return sorted(runs, key=lambda r: (r["size"] == "big", r["num_layers"], r["model_type"]))


def run_config(base, run):
    """Copy of the base config patched for one run of the grid."""
    cfg = deepcopy(base)
    size = SIZES[run["size"]]
    cfg["data"]["processed_dir"] = VERSIONS[run["version"]]
    cfg["model"]["model_type"] = run["model_type"]
    cfg["model"]["num_layers"] = run["num_layers"]
    cfg["model"]["node_embedding_dims"] = list(size["dims"])
    cfg["model"]["edge_embedding_dims"] = list(size["dims"])
    cfg["model"]["n_rbf"] = size["n_rbf"]
    cfg["model"]["experiment_name"] = run["name"]
    return cfg


def count_parameters(cfg):
    """Trainable parameters of the model this config describes (built and thrown away)."""
    model = build_model(cfg["model"], cfg["data"]["processed_dir"])
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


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
        print(f"{'run':30s} {'model':9s} {'data':4s} {'layers':>6s} {'size':6s} "
              f"{'params':>9s} status")
        for r in runs:
            n_params = count_parameters(run_config(base, r))
            print(f"{r['name']:30s} {r['model_type']:9s} {r['version']:4s} "
                  f"{r['num_layers']:>6d} {r['size']:6s} {n_params:>9,d} "
                  f"{'done' if r['name'] in done else '-'}")
        return

    todo = [r for r in runs if r["name"] not in done]
    print(f"{len(todo)} run(s) to train, {len(runs) - len(todo)} already in runs.csv\n")

    for i, run in enumerate(todo, start=1):
        cfg = run_config(base, run)
        n_params = count_parameters(cfg)

        print("=" * 78)
        print(f"[{i}/{len(todo)}] {run['name']}   ({run['model_type']}, {run['version']}, "
              f"{run['num_layers']} layer(s), {run['size']}, {n_params:,} parameters)")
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
            "data_version": run["version"],
            "num_layers": run["num_layers"],
            "size": run["size"],
            "node_dims": str(cfg["model"]["node_embedding_dims"]),
            "n_rbf": cfg["model"]["n_rbf"],
            "dropout_p": cfg["model"]["dropout_p"],
            "activation": cfg["model"]["activation"],
            "seed": cfg["data"]["seed"],
            "n_params": n_params,
            **{k: v for k, v in result.items() if k not in ("log_dir", "version")},
            "log_dir": str(Path(result["log_dir"]).relative_to(HERE.parents[1])),
            "minutes": round(minutes, 1),
            "finished_at": datetime.now().isoformat(timespec="seconds"),
        })
        print(f"\n-> best epoch {result['best_epoch']} of {result['n_epochs']}, "
              f"val_loss {result['val_loss']:.4f}, {minutes:.1f} min\n")

    print(f"done. results in {RUNS_CSV.relative_to(HERE.parents[1])}")


if __name__ == "__main__":
    main()
