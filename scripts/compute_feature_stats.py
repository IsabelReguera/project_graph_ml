"""
Per-column min/max of the raw node/edge features, computed on the TRAIN split only.

The result feeds MinMaxFeatureNormalizer (model-side min-max scaling). Only the CONTINUOUS
columns use these statistics; the categorical ones are scaled by num_categories-1, taken
from the schema. Only train codes are used, so no validation/test information leaks into
the scaling. Run this once per processed-data version, before training with
`model.normalize_features: true`.

Output: <processed_dir>/feature_stats.json, with per-column min and max for each of the
four feature tensors (protein_node, protein_edge, ligand_node, ligand_edge).

Usage (from the repo root):
    python scripts/compute_feature_stats.py
    python scripts/compute_feature_stats.py --config configs/gmn.yaml --limit 500
"""
import argparse
import json
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))   # make gmnbind importable without `pip install -e .`

from gmnbind.data.schemas import DATASET_SCHEMAS
from gmnbind.data.splits import load_split
from gmnbind.training import load_config

TENSORS = ["protein_node", "protein_edge", "ligand_node", "ligand_edge"]


def _accumulate(acc, key, t):
    """Running column-wise min/max over a [N, F] tensor."""
    if t is None or t.numel() == 0:
        return
    t = t.float()
    mn = t.min(dim=0).values
    mx = t.max(dim=0).values
    if acc[key] is None:
        acc[key] = [mn, mx]
    else:
        acc[key][0] = torch.minimum(acc[key][0], mn)
        acc[key][1] = torch.maximum(acc[key][1], mx)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/gmn.yaml",
                        help="config providing data.processed_dir and data.split")
    parser.add_argument("--limit", type=int, default=None,
                        help="use only the first N train complexes (quick approximate run)")
    parser.add_argument("--out", default=None,
                        help="output path (default: <processed_dir>/feature_stats.json)")
    args = parser.parse_args()

    cfg = load_config(REPO_ROOT / args.config)
    processed_dir = REPO_ROOT / cfg["data"]["processed_dir"]
    split_dir = REPO_ROOT / cfg["data"]["split"]
    out_path = Path(args.out) if args.out else processed_dir / "feature_stats.json"

    codes = load_split(split_dir)["train"]
    if args.limit:
        codes = codes[:args.limit]
    print(f"processed_dir : {processed_dir}")
    print(f"split (train) : {split_dir}  ({len(codes)} codes)")

    acc = {k: None for k in TENSORS}
    used = 0
    for code in codes:
        p_path = processed_dir / f"protein_{code}.pt"
        l_path = processed_dir / f"ligand_{code}.pt"
        if not (p_path.exists() and l_path.exists()):
            continue
        prot = torch.load(p_path, weights_only=False)
        lig = torch.load(l_path, weights_only=False)
        _accumulate(acc, "protein_node", prot.x)
        _accumulate(acc, "protein_edge", prot.edge_attr)
        _accumulate(acc, "ligand_node", lig.x)
        _accumulate(acc, "ligand_edge", lig.edge_attr)
        used += 1
        if used % 500 == 0:
            print(f"  {used}/{len(codes)} complexes...", flush=True)

    if used == 0:
        raise RuntimeError(f"No train complexes found in {processed_dir}")

    stats = {"n_complexes": used,
             "processed_dir": str(processed_dir),
             "split": str(split_dir),
             "limit": args.limit}
    for key in TENSORS:
        if acc[key] is None:
            raise RuntimeError(f"No data accumulated for {key}")
        mn, mx = acc[key]
        schema = DATASET_SCHEMAS[key]
        if mn.numel() != len(schema):
            raise RuntimeError(f"{key}: {mn.numel()} columns on disk but the schema declares {len(schema)}")
        stats[key] = {"min": [round(v, 6) for v in mn.tolist()],
                      "max": [round(v, 6) for v in mx.tolist()],
                      "types": [f["type"] for f in schema]}

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")

    print(f"\n{used} complexes -> {out_path}\n")
    print("Per-column ranges (only 'cont' columns get scaled to [0,1]):")
    for key in TENSORS:
        print(f"\n{key}:")
        for i, (t, lo, hi) in enumerate(zip(stats[key]["types"], stats[key]["min"], stats[key]["max"])):
            print(f"  col {i:2d} [{t[:4]}]  min {lo:12.4f}   max {hi:12.4f}")


if __name__ == "__main__":
    main()
