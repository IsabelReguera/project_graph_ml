"""
Embedding extraction for 01_embeddings.ipynb.

Unlike the one in experiments/embedding_thresholds, this version extracts the
node states **after every propagation layer**, not only after the last one:

    "encoder"   output of the feature encoders + LayerNorm, before any message passing
    "layer_1"   after the first propagation layer
    ...
    "layer_N"   after the last one, i.e. the state that is pooled and sent to the head

With num_layers = 3 that is four points per run, and the similarity measured at
each of them says directly whether depth makes the nodes collapse into each
other - which is the open question of this experiment, since three layers are
worse than one in 10 paired comparisons out of 12.

Rather than attaching hooks, `extract_embeddings` replays the model's own
forward with its own submodules, so the extraction points are explicit.
`check_forward` verifies the replay against `model(prot, lig)`: if the
prediction matches, the intermediate states are the ones the model really uses.
"""
from pathlib import Path

import numpy as np
import torch
from torch_geometric.nn import global_mean_pool

from gmnbind.data.complex_dataset import ComplexDataset, complex_collate_fn
from gmnbind.training import MODELS

GRAPHS = ("protein", "ligand")


# ---------------------------------------------------------------------------
# models and graphs
# ---------------------------------------------------------------------------

def load_model(logs_dir, name, model_type):
    """Trained model of one run, in eval mode on the CPU."""
    ckpt = Path(logs_dir) / name / "version_0" / "best.ckpt"
    if not ckpt.exists():
        raise FileNotFoundError(f"missing checkpoint for run '{name}': {ckpt}")
    model = MODELS[model_type].load_from_checkpoint(ckpt, map_location="cpu")
    model.eval()
    return model


def load_complex(processed_dir, code):
    """(protein, ligand) of one complex as a batch of size 1, so that `.batch` exists."""
    protein, ligand = ComplexDataset(processed_dir, [code])[0]
    return complex_collate_fn([(protein, ligand)])


def points_of(model):
    """The extraction points this model offers, in order."""
    n = len(model.gmn_layers) if hasattr(model, "gmn_layers") else len(model.prot_gnn_layers)
    return ["encoder"] + [f"layer_{i}" for i in range(1, n + 1)]


# ---------------------------------------------------------------------------
# extraction
# ---------------------------------------------------------------------------

@torch.no_grad()
def extract_embeddings(model, prot_batch, lig_batch):
    """
    Node embeddings at every extraction point.

    Returns ({(point, graph): array [N_nodes, dim]}, prediction), the prediction
    being the one obtained by continuing from the last extracted state.
    """
    prot, lig = model.tokenizer(prot_batch, lig_batch)        # returns clones
    out = {("encoder", "protein"): prot.x.clone(),
           ("encoder", "ligand"): lig.x.clone()}

    if hasattr(model, "gmn_layers"):                          # GraphMatchingNetwork
        for i, layer in enumerate(model.gmn_layers, start=1):
            prot.x, lig.x = layer(prot.x, prot.edge_index, prot.edge_attr, prot.batch,
                                  lig.x, lig.edge_index, lig.edge_attr, lig.batch)
            out[(f"layer_{i}", "protein")] = prot.x.clone()
            out[(f"layer_{i}", "ligand")] = lig.x.clone()
    else:                                                     # BaselineGNN
        for i, (p_layer, l_layer) in enumerate(
                zip(model.prot_gnn_layers, model.lig_gnn_layers), start=1):
            prot.x = p_layer(prot.x, prot.edge_index, prot.edge_attr)
            lig.x = l_layer(lig.x, lig.edge_index, lig.edge_attr)
            out[(f"layer_{i}", "protein")] = prot.x.clone()
            out[(f"layer_{i}", "ligand")] = lig.x.clone()

    pooled = torch.cat([global_mean_pool(prot.x, prot.batch),
                        global_mean_pool(lig.x, lig.batch)], dim=-1)
    prediction = model.mlp(pooled).squeeze(-1)

    return {k: v.numpy() for k, v in out.items()}, float(prediction)


@torch.no_grad()
def check_forward(model, prot_batch, lig_batch):
    """Absolute difference between the replayed prediction and the model's own one."""
    _, replayed = extract_embeddings(model, prot_batch, lig_batch)
    reference = model(prot_batch, lig_batch)
    reference = reference[0] if isinstance(reference, tuple) else reference
    return abs(replayed - float(reference.squeeze()))


# ---------------------------------------------------------------------------
# similarity
# ---------------------------------------------------------------------------

def cosine_map(embeddings):
    """[N, d] -> [N, N] matrix of cosine similarities between node embeddings."""
    x = np.asarray(embeddings, dtype=np.float64)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    unit = x / norms
    return unit @ unit.T


def off_diagonal(matrix):
    """The upper-triangle entries of a square matrix, flattened."""
    i, j = np.triu_indices(matrix.shape[0], k=1)
    return matrix[i, j]


def effective_rank(embeddings):
    """
    (sum s)^2 / sum s^2 of the singular values of the node matrix.

    1 means every node collapsed on the same direction, d means the embeddings
    spread evenly over all d dimensions. It is bounded by d, so it only compares
    within one width - which is why this notebook keeps small and big apart.
    """
    s = np.linalg.svd(np.asarray(embeddings, dtype=np.float64), compute_uv=False)
    return float(s.sum() ** 2 / (s ** 2).sum())


def row_statistics(attention):
    """
    Per-row selectivity of one attention matrix [rows, columns].

    norm_entropy      H / log(N): 1 is a uniform row, 0 a single spike. This is
                      what decides whether every node receives the same context.
    max_over_uniform  largest weight of a row, against the 1/N of a uniform one.
    top5_mass         mass on the 5% most attended nodes; 0.05 under uniform attention.
    """
    n = attention.shape[1]
    with np.errstate(divide="ignore", invalid="ignore"):
        entropy = -np.nansum(np.where(attention > 0, attention * np.log(attention), 0.0), axis=1)
    k = max(1, int(round(0.05 * n)))
    return {"norm_entropy": float((entropy / np.log(n)).mean()),
            "max_over_uniform": float((attention.max(axis=1) * n).mean()),
            "top5_mass": float(np.sort(attention, axis=1)[:, -k:].sum(axis=1).mean())}


def spatial_enrichment(attention, pos_rows, pos_columns, within):
    """
    How concentrated the attention is on pairs that are actually close.

    Returns (mass on pairs under `within`, share of pairs under `within`, their
    ratio). 1 means the weights ignore the geometry, 10 means they are ten times
    as concentrated on contacts as chance would give.
    """
    distances = np.linalg.norm(np.asarray(pos_rows)[:, None, :]
                               - np.asarray(pos_columns)[None, :, :], axis=-1)
    near = distances <= within
    mass = float(attention[near].sum() / attention.sum())
    share = float(near.mean())
    return mass, share, (mass / share if share else float("nan"))


def similarity_by_distance(embeddings, pos, bins):
    """
    Binned sums and counts of the pairwise cosine similarity against the
    distance in space between the two nodes, so several complexes can be
    accumulated before dividing.
    """
    cosines = off_diagonal(cosine_map(embeddings))
    pos = np.asarray(pos, dtype=np.float64)
    i, j = np.triu_indices(len(pos), k=1)
    distances = np.linalg.norm(pos[i] - pos[j], axis=1)

    which = np.digitize(distances, bins) - 1
    valid = (which >= 0) & (which < len(bins) - 1)
    sums = np.bincount(which[valid], weights=cosines[valid], minlength=len(bins) - 1)
    counts = np.bincount(which[valid], minlength=len(bins) - 1)
    return sums, counts.astype(np.float64)
