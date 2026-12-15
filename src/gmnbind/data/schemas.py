"""
Schemas for the features of nodes and edges in the protein-ligand graph.
Each schema is a list of dictionaries, where each dictionary describes a feature.

Keys read by the encoders (gmnbind.models.tokenizer):
  'type'           : 'continuous' | 'categorical'           (every encoder)
  'num_categories' : cardinality of a categorical feature   (every encoder)
  'distance'       : True on a column holding a distance in angstrom, expanded
                     with a radial basis                    (only FeatureEncoder)
  'name'           : documentation only, never read by the code
"""

import json
from pathlib import Path

# ---------------------------------------------------------------------------
# Features Schema -> a dictionary for every feature, column order
# ---------------------------------------------------------------------------

PROTEIN_NODE_SCHEMA = [
    {'type': 'continuous', 'name': 'meiler_0'},                            # hydrophobicity
    {'type': 'continuous', 'name': 'meiler_1'},                            # steric volume
    {'type': 'continuous', 'name': 'meiler_2'},                            # polarizability
    {'type': 'continuous', 'name': 'meiler_3'},                            # polarity
    {'type': 'continuous', 'name': 'meiler_4'},                            # isoelectric point
    {'type': 'continuous', 'name': 'meiler_5'},                            # refractive index
    {'type': 'continuous', 'name': 'meiler_6'},                            # alpha-helix propensity
    {'type': 'continuous', 'name': 'b_factor'},
    {'type': 'categorical', 'num_categories': 21, 'name': 'residue_type'}  # 20 standard + 1 for non-standard residues
]

LIGAND_NODE_SCHEMA = [
    {'type': 'categorical', 'num_categories': 13, 'name': 'element'},       # index in ELEMENTS, 0 = other
    {'type': 'continuous', 'name': 'degree'},
    {'type': 'continuous', 'name': 'total_hs'},                            # TODO: continuous or categorical (0/1/2/3+)?
    {'type': 'continuous', 'name': 'formal_charge'},
    {'type': 'categorical', 'num_categories': 2, 'name': 'aromatic'},      # 0/1
    {'type': 'categorical', 'num_categories': 2, 'name': 'in_ring'},       # 0/1
    {'type': 'categorical', 'num_categories': 7, 'name': 'hybridization'},
]

PROTEIN_EDGE_SCHEMA = [
    {'type': 'categorical', 'num_categories': 2, 'name': 'bond_type'},     # 0=spatial contact, 1=peptide bond
    {'type': 'continuous', 'distance': True, 'name': 'ca_distance'},       # Ca-Ca distance in angstrom
]

LIGAND_EDGE_SCHEMA = [
    {'type': 'categorical', 'num_categories': 5, 'name': 'bond_type'},     # 1=single, 2=double, 3=triple, 4=aromatic, 0=virtual/distance
    {'type': 'categorical', 'num_categories': 2, 'name': 'conjugated'},    # 0/1
    {'type': 'continuous', 'distance': True, 'name': 'distance'},          # 3D distance in angstrom
]

# ---------------------------------------------------------------------------
# Element vocabulary -> the first ligand node feature is this index, not the raw
# atomic number. ligand.py applies the mapping when the graph is generated, and
# that is the ONLY place it is applied: a second application would corrupt the
# column (index 3 = C would be re-read as Z = 3 = Li, hence OTHER_ELEMENT).
#
# Measured on 2,720 PDBbind v2020 ligands: these 12 elements cover 99.999% of
# the atoms, and only 0.11% of the ligands contain anything else (Fe, Ru, Zn,
# Cu, Pt, Co, As, Be), which falls back to OTHER_ELEMENT.
# ---------------------------------------------------------------------------

OTHER_ELEMENT = 0        # metals and anything not listed below
ELEMENTS = {             # atomic number -> index
    1: 1,    # H
    5: 2,    # B
    6: 3,    # C
    7: 4,    # N
    8: 5,    # O
    9: 6,    # F
    15: 7,   # P
    16: 8,   # S
    17: 9,   # Cl
    34: 10,  # Se
    35: 11,  # Br
    53: 12,  # I
}

DATASET_SCHEMAS = {
    'protein_node': PROTEIN_NODE_SCHEMA,
    'protein_edge': PROTEIN_EDGE_SCHEMA,
    'ligand_node': LIGAND_NODE_SCHEMA,
    'ligand_edge': LIGAND_EDGE_SCHEMA
}


# ---------------------------------------------------------------------------
# Distance ranges -> the interval the edge distances actually span, needed to
# place the centers of the radial basis expansion in FeatureEncoder.
# ---------------------------------------------------------------------------

# d_min: minimum distance that can physically occur (not in the config: it is chemistry)
PROTEIN_D_MIN = 3.5      # consecutive Ca are ~3.8 angstrom apart
LIGAND_D_MIN = 1.0       # shortest covalent bond
LIGAND_BOND_MAX = 1.8    # used when distance_cutoff is null (bonds only)


def distance_ranges(processed_dir):
    """(d_min, d_max) for the protein and ligand edge distances, from the config
    that generated this data version (data/processed/<version>/meta.json)."""
    cfg = json.loads((Path(processed_dir) / "meta.json").read_text())["config"]
    prot_max = cfg["protein"]["edges"]["distance_threshold"]
    lig_cutoff = cfg["ligand"]["distance_cutoff"]
    return {
        "protein_edge": (PROTEIN_D_MIN, prot_max),
        "ligand_edge": (LIGAND_D_MIN, lig_cutoff if lig_cutoff else LIGAND_BOND_MAX),
    }
