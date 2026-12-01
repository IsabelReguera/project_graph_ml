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

# Domain clipping of the statistics, as (tensor, column) -> physical ceiling.
#
# protein_node column 7 is the b_factor. About a third of the PDBbind structures write the
# sentinel 999.99 ("not determined") into that column: measured on the 7884 train complexes,
# 46903 residues out of 4.08M (1.15%), spread over 2651 complexes. Taking the absolute max as
# the min-max upper bound would make the feature useless (a median b_factor of 26.6 maps to
# 0.027, and 99% of residues end up squashed below 0.08). Capping the range at a physical
# ceiling keeps the real 5-80 range spread across [0, 1]; the sentinel residues land on 1.0
# on their own, because MinMaxFeatureNormalizer clamps whatever exceeds the declared range.
#
# A percentile-based range does NOT work here: the sentinel is more than 1% of the values, so
# the 99th percentile is itself 999.99.
#
# protein_edge column 1 is the Ca-Ca distance. The config threshold for spatial edges is 8 A and
# a real peptide bond is 3.8 A (measured: 99.9th percentile 3.93), yet the observed max is 43 A.
# Measured on 800 train complexes: only 54 edges out of 4.49M exceed 8 A (0.001%), and 100% of
# them are peptide-bond edges in 5 complexes -- they are chain breaks, where add_peptide_bonds
# links two residues that are consecutive in sequence but far apart in space because the
# residues between them were not modelled. Those 54 edges alone would squash every real distance
# into the bottom 18% of [0,1] (6.5 A -> 0.15); with a 10 A ceiling, 6.5 A -> 0.65.
CLIP_MAX = {("protein_node", 7): 100.0, ("protein_edge", 1): 10.0}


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
    parser.add_argument("--bfactor-max", type=float, default=100.0,
                        help="physical ceiling for the b_factor column (default: 100)")
    parser.add_argument("--protein-edge-max", type=float, default=10.0,
                        help="physical ceiling for the Ca-Ca distance column (default: 10)")
    parser.add_argument("--no-clip", action="store_true",
                        help="use the raw absolute max, without any domain clipping")
    args = parser.parse_args()

    clip = {} if args.no_clip else {("protein_node", 7): args.bfactor_max,
                                    ("protein_edge", 1): args.protein_edge_max}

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
             "limit": args.limit,
             "clipped": {f"{k[0]}:{k[1]}": v for k, v in clip.items()}}
    clip_report = []
    for key in TENSORS:
        if acc[key] is None:
            raise RuntimeError(f"No data accumulated for {key}")
        mn, mx = acc[key]
        schema = DATASET_SCHEMAS[key]
        if mn.numel() != len(schema):
            raise RuntimeError(f"{key}: {mn.numel()} columns on disk but the schema declares {len(schema)}")
        mn_list, mx_list = mn.tolist(), mx.tolist()
        for i in range(len(schema)):
            cap = clip.get((key, i))
            if cap is not None and mx_list[i] > cap:
                clip_report.append((key, i, mx_list[i], cap))
                mx_list[i] = cap
        stats[key] = {"min": [round(v, 6) for v in mn_list],
                      "max": [round(v, 6) for v in mx_list],
                      "types": [f["type"] for f in schema]}

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")

    print(f"\n{used} complexes -> {out_path}\n")
    if clip_report:
        print("Domain clipping applied to the upper bound:")
        for key, i, raw, cap in clip_report:
            print(f"  {key} col {i}: observed max {raw:.2f} -> capped at {cap:.2f}")
            lo = stats[key]["min"][i]
            ref = 26.6 if key == "protein_node" else 6.5      # a typical value of that feature
            print(f"    a typical value of {ref} now maps to {(ref - lo) / (cap - lo):.4f} "
                  f"(it would have been {(ref - lo) / (raw - lo):.4f})")
        print()
    print("Per-column ranges (only 'cont' columns get scaled to [0,1]):")
    for key in TENSORS:
        print(f"\n{key}:")
        for i, (t, lo, hi) in enumerate(zip(stats[key]["types"], stats[key]["min"], stats[key]["max"])):
            print(f"  col {i:2d} [{t[:4]}]  min {lo:12.4f}   max {hi:12.4f}")


if __name__ == "__main__":
    main()
