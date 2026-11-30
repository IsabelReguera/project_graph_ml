"""
Training grid for the embedding / threshold analysis.

    python experiments/embedding_thresholds/run_training.py              # the whole grid
    python experiments/embedding_thresholds/run_training.py --list       # show it, train nothing
    python experiments/embedding_thresholds/run_training.py --only gmn_v2_dense,baseline_v3_encoder
    python experiments/embedding_thresholds/run_training.py --redo       # retrain also what is done

12 runs: {gmn, baseline} x {v2, v3} x {tokenizer, dense, encoder}, one run each.
All of them read config.yaml, which is patched in four keys only (data version,
model, encoder, experiment name), so any difference between two runs comes from
those keys and from nothing else.

Output:
    logs/<name>/version_0/metrics.csv      per-epoch metrics
    logs/<name>/version_0/hparams.yaml     the exact hyperparameters of the run
    logs/<name>/version_0/best.ckpt        weights of the best epoch (needed by the notebook)
    runs.csv                               one row per finished run

runs.csv is rewritten after every single run, so a crash costs only the run in
flight: relaunching the same command skips whatever is already in there.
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

# short name -> folder under data/processed/
VERSIONS = {
    "v2": "data/processed/v2",                      # protein 8.0 A, ligand 5.0 A
    "v3": "data/processed/v3_smaller_thresholds",   # protein 6.5 A, ligand 3.5 A
}
MODELS = ["gmn", "baseline"]
ENCODERS = ["tokenizer", "dense", "encoder"]


def grid():
    """The 12 runs, in the order they are trained. Name pattern: <model>_<version>_<encoder>."""
    return [
        {"name": f"{model}_{version}_{encoder}",
         "model_type": model, "version": version, "embedding_type": encoder}
        for model in MODELS
        for version in VERSIONS
        for encoder in ENCODERS
    ]


def run_config(base, run):
    """Copy of the base config patched for one run of the grid."""
    cfg = deepcopy(base)
    cfg["data"]["processed_dir"] = VERSIONS[run["version"]]
    cfg["model"]["model_type"] = run["model_type"]
    cfg["model"]["embedding_type"] = run["embedding_type"]
    cfg["model"]["experiment_name"] = run["name"]
    return cfg


def count_parameters(cfg):
    """Trainable parameters of the model this config describes (built and thrown away)."""
    model = build_model(cfg["model"], cfg["data"]["processed_dir"])
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def already_done():
    """Names of the runs present in runs.csv."""
    if not RUNS_CSV.exists():
        return set()
    return set(pd.read_csv(RUNS_CSV)["name"])


def save_row(row):
    """Append one run to runs.csv (read, concat, rewrite: the file has 12 rows)."""
    previous = pd.read_csv(RUNS_CSV) if RUNS_CSV.exists() else pd.DataFrame()
    updated = pd.concat([previous, pd.DataFrame([row])], ignore_index=True)
    updated.to_csv(RUNS_CSV, index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--list", action="store_true", help="print the grid and exit")
    parser.add_argument("--only", default=None, help="comma-separated run names to train")
    parser.add_argument("--redo", action="store_true", help="retrain the runs already in runs.csv")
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
        print(f"{'run':28s} {'model':9s} {'data':4s} {'encoder':10s} status")
        for r in runs:
            print(f"{r['name']:28s} {r['model_type']:9s} {r['version']:4s} "
                  f"{r['embedding_type']:10s} {'done' if r['name'] in done else '-'}")
        return

    todo = [r for r in runs if r["name"] not in done]
    print(f"{len(todo)} run(s) to train, {len(runs) - len(todo)} already in runs.csv\n")

    for i, run in enumerate(todo, start=1):
        cfg = run_config(base, run)
        n_params = count_parameters(cfg)

        print("=" * 78)
        print(f"[{i}/{len(todo)}] {run['name']}   "
              f"({run['model_type']}, {run['version']}, {run['embedding_type']}, "
              f"{n_params:,} parameters)")
        print("=" * 78)

        # a previous attempt would make Lightning append to its metrics.csv
        version_dir = _resolve(cfg["data"]["log_dir"]) / run["name"] / "version_0"
        if version_dir.exists():
            shutil.rmtree(version_dir)

        started = time.time()
        result = train(cfg, version=0)       # log_dir and name come from the config
        minutes = (time.time() - started) / 60

        save_row({
            "name": run["name"],
            "model_type": run["model_type"],
            "data_version": run["version"],
            "embedding_type": run["embedding_type"],
            "num_layers": cfg["model"]["num_layers"],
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
