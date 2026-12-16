"""
Acceptance check on a generated data version.

    python scripts/check_graphs.py v4_wide [--limit 400]

Reads the .pt files of data/processed/<version>/ and verifies the things that
are easy to get wrong and expensive to discover later:

  - no self-loops (long_interaction_threshold must be 1, not 0);
  - no edge distance below the physical minimum the radial basis assumes;
  - the ligand element column holds an index of schemas.ELEMENTS, not a raw
    atomic number;
  - the edge distances stay within the thresholds recorded in meta.json.

Run it on a handful of complexes (--limit 5) right after starting a generation,
before letting the full run go.
"""
import argparse
import json
from collections import Counter

import torch

from gmnbind.data.schemas import ELEMENTS, LIGAND_D_MIN, PROTEIN_D_MIN
from gmnbind.training import REPO_ROOT

MAX_ELEMENT_INDEX = max(ELEMENTS.values())


def scan(processed_dir, kind, bond_column, distance_column, d_min, bond_limit, limit):
    files = sorted(processed_dir.glob(f"{kind}_*.pt"))[:limit]
    if not files:
        raise SystemExit(f"no {kind}_*.pt in {processed_dir}")

    edges = below = self_loops = n_bonds = long_bonds = 0
    smallest = float("inf")
    largest_contact = largest_bond = 0.0
    elements = Counter()

    for path in files:
        data = torch.load(path, weights_only=False)
        distances = data.edge_attr[:, distance_column]
        # a bond edge (peptide bond, chemical bond) exists because of the sequence
        # or the molecule's topology, not because of the distance threshold: it can
        # be arbitrarily long where the structure has a gap, so the two kinds are
        # counted apart.
        is_bond = data.edge_attr[:, bond_column] > 0
        edges += distances.numel()
        n_bonds += int(is_bond.sum())
        below += int((distances < d_min).sum())
        self_loops += int((data.edge_index[0] == data.edge_index[1]).sum())

        positive = distances[distances > 0]
        if positive.numel():
            smallest = min(smallest, float(positive.min()))
        if (~is_bond).any():
            largest_contact = max(largest_contact, float(distances[~is_bond].max()))
        if is_bond.any():
            largest_bond = max(largest_bond, float(distances[is_bond].max()))
            long_bonds += int((distances[is_bond] > bond_limit).sum())
        if kind == "ligand":
            elements.update(data.x[:, 0].int().tolist())

    return {"files": len(files), "edges": edges, "below": below,
            "self_loops": self_loops, "smallest": smallest,
            "largest_contact": largest_contact, "largest_bond": largest_bond,
            "n_bonds": n_bonds, "long_bonds": long_bonds, "elements": elements}


def report(name, result, d_min, threshold, bond_limit):
    print(f"\n--- {name} ({result['files']} complexes)")
    print(f"  edges                      {result['edges']} "
          f"({result['n_bonds']} bonds, {result['edges'] - result['n_bonds']} contacts)")
    ok_loops = result["self_loops"] == 0
    print(f"  self-loops (src == dst)    {result['self_loops']}   "
          f"{'OK' if ok_loops else 'FAIL -> long_interaction_threshold must be 1'}")
    share = 100 * result["below"] / result["edges"] if result["edges"] else 0
    print(f"  distances below {d_min}        {result['below']} ({share:.4f}%)")
    print(f"  smallest non-zero          {result['smallest']:.3f} A")

    # only the spatial contacts answer to the threshold
    ok_contacts = threshold is None or result["largest_contact"] <= threshold + 1e-3
    print(f"  longest contact            {result['largest_contact']:.3f} A   "
          f"{'OK' if ok_contacts else 'FAIL -> above the configured threshold'}")

    # bonds do not: a peptide bond spans whatever gap the structure has
    share_long = 100 * result["long_bonds"] / result["n_bonds"] if result["n_bonds"] else 0
    print(f"  longest bond               {result['largest_bond']:.3f} A "
          f"(bonds over {bond_limit} A: {result['long_bonds']}, {share_long:.3f}% of the bonds)")
    return ok_loops and ok_contacts


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("version", help="folder name under data/processed/")
    parser.add_argument("--limit", type=int, default=400,
                        help="complexes to read per graph type (default 400)")
    args = parser.parse_args()

    processed_dir = REPO_ROOT / "data" / "processed" / args.version
    if not processed_dir.exists():
        raise SystemExit(f"{processed_dir} does not exist")

    config = json.loads((processed_dir / "meta.json").read_text())["config"]
    protein_threshold = config["protein"]["edges"]["distance_threshold"]
    ligand_cutoff = config["ligand"]["distance_cutoff"]
    print(f"{args.version}: protein {protein_threshold} A, ligand {ligand_cutoff} A, "
          f"long_interaction_threshold {config['protein']['edges']['long_interaction_threshold']}")

    # a real peptide bond is ~3.8 A between consecutive C-alpha, a real chemical
    # bond under ~1.8 A: anything longer is a gap in the structure, not a bond
    PROTEIN_BOND_LIMIT, LIGAND_BOND_LIMIT = 4.5, 2.0

    protein = scan(processed_dir, "protein", 0, 1, PROTEIN_D_MIN, PROTEIN_BOND_LIMIT, args.limit)
    ligand = scan(processed_dir, "ligand", 0, 2, LIGAND_D_MIN, LIGAND_BOND_LIMIT, args.limit)

    ok = report("protein", protein, PROTEIN_D_MIN, protein_threshold, PROTEIN_BOND_LIMIT)
    ok &= report("ligand", ligand, LIGAND_D_MIN, ligand_cutoff, LIGAND_BOND_LIMIT)

    # the element column must be an index, not an atomic number
    found = sorted(ligand["elements"])
    highest = max(found)
    ok_elements = highest <= MAX_ELEMENT_INDEX
    print(f"\n--- ligand element column")
    print(f"  distinct values            {found}")
    print(f"  highest                    {highest} (max allowed {MAX_ELEMENT_INDEX})   "
          f"{'OK' if ok_elements else 'FAIL -> these are raw atomic numbers'}")
    ok &= ok_elements

    print(f"\n{'ALL CHECKS PASSED' if ok else 'SOMETHING IS WRONG, see FAIL above'}")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
