"""
Embedding extraction and similarity analysis for notebook 02_embeddings.ipynb.

The node embeddings are taken at two points of the forward pass:

    "encoder"      output of the four feature encoders + LayerNorm
                   (DualGraphTokenizer), i.e. before any message passing
    "propagation"  after the propagation layers, i.e. the state that is pooled
                   and sent to the prediction head

Rather than attaching hooks, `extract_embeddings` replays the few lines of the
model's own forward with its own submodules, which makes the extraction point
explicit. `check_forward` verifies the replay against `model(prot, lig)`: if the
prediction matches, the intermediate states are the ones the model really uses.
"""
from pathlib import Path

import numpy as np
import torch
from torch_geometric.nn import global_mean_pool

from gmnbind.data.complex_dataset import ComplexDataset, complex_collate_fn
from gmnbind.training import MODELS

POINTS = ("encoder", "propagation")
GRAPHS = ("protein", "ligand")


# ---------------------------------------------------------------------------
# models and graphs
# ---------------------------------------------------------------------------

def load_model(logs_dir, name, model_type):
    """Trained model of one run, in eval mode on the CPU.

    The hyperparameters (including the distance ranges of the radial basis) are
    restored from the checkpoint, so no config or meta.json is needed here.
    """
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


# ---------------------------------------------------------------------------
# extraction
# ---------------------------------------------------------------------------

def _propagate(model, prot, lig):
    """Run the propagation layers in place, exactly as the model's forward does."""
    if hasattr(model, "gmn_layers"):                       # GraphMatchingNetwork
        for layer in model.gmn_layers:
            prot.x, lig.x = layer(prot.x, prot.edge_index, prot.edge_attr, prot.batch,
                                  lig.x, lig.edge_index, lig.edge_attr, lig.batch)
    else:                                                  # BaselineGNN
        for layer in model.prot_gnn_layers:
            prot.x = layer(prot.x, prot.edge_index, prot.edge_attr)
        for layer in model.lig_gnn_layers:
            lig.x = layer(lig.x, lig.edge_index, lig.edge_attr)
    return prot, lig


@torch.no_grad()
def extract_embeddings(model, prot_batch, lig_batch):
    """
    Node embeddings at both extraction points.

    Returns {("encoder"|"propagation", "protein"|"ligand"): array [N_nodes, dim]}
    plus the prediction obtained by continuing from the extracted state.
    """
    prot, lig = model.tokenizer(prot_batch, lig_batch)      # returns clones
    out = {("encoder", "protein"): prot.x.clone(),
           ("encoder", "ligand"): lig.x.clone()}

    prot, lig = _propagate(model, prot, lig)
    out[("propagation", "protein")] = prot.x.clone()
    out[("propagation", "ligand")] = lig.x.clone()

    # same readout and head as the model's forward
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
    """The off-diagonal entries of a square matrix, flattened (upper triangle)."""
    i, j = np.triu_indices(matrix.shape[0], k=1)
    return matrix[i, j]


def effective_rank(embeddings):
    """
    (sum s_i)^2 / sum s_i^2 of the singular values of the node matrix.

    1 means every node collapsed on the same direction, d means the embeddings
    spread evenly over all d dimensions. Same definition used in the earlier
    dense-embedding experiment, so the numbers are comparable with it.
    """
    s = np.linalg.svd(np.asarray(embeddings, dtype=np.float64), compute_uv=False)
    return float(s.sum() ** 2 / (s ** 2).sum())


def similarity_by_distance(embeddings, pos, bins):
    """
    Mean cosine similarity of the node pairs, binned by their distance in space.

    This is the quantitative counterpart of the similarity maps: a flat, high
    curve means nodes look alike no matter how far apart they are, a decaying
    curve means the representation keeps distant nodes distinguishable.

    Returns (sums, counts) per bin, so that several molecules can be accumulated
    before dividing.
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
