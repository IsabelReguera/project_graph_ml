"""
Min-max normalization of the raw node/edge features, applied BEFORE the feature encoders.

EVERY column is scaled to [0, 1]:

  * continuous columns -> (x - train_min) / (train_max - train_min), clamped to [0, 1].
    The statistics come from the TRAIN split only (scripts/compute_feature_stats.py), so
    no validation/test information leaks into the scaling.

  * categorical columns -> index / (num_categories - 1), i.e. the categories become
    evenly spaced scalars in [0, 1].

IMPORTANT consequence of scaling the categorical columns: they can no longer be used as
indices into an nn.Embedding, which only accepts integers (both FeatureTokenizer and
DenseFeatureEmbedding call `x[:, i].long()`, which would collapse any value in [0, 1] to
0 or 1). So when normalization is enabled, DualGraphTokenizer builds its encoders from a
schema where every feature is declared continuous (see `as_continuous_schema`): the
categorical features are then fed to the first Linear as ordinal scalars.

The trade-off this implies is deliberate: an ordinal scalar imposes an ordering between
categories (ALA < LEU < VAL) that has no chemical meaning. It is the price of having every
feature in [0, 1] with a single linear path.

Statistics are stored as buffers, so they travel with the checkpoint and inference applies
exactly the same scaling as training.
"""
import json
from pathlib import Path

import torch
import torch.nn as nn


def as_continuous_schema(schema):
    """
    Same length as `schema`, with every feature declared continuous.

    Used to build the encoders when normalization is on: after scaling, the categorical
    columns are scalars in [0, 1], so no Embedding lookup is possible (or needed).
    """
    return [{"type": "continuous"} for _ in schema]


class MinMaxFeatureNormalizer(nn.Module):
    """
    Scales every column of a [N, n_features] feature tensor to [0, 1].

    Args:
      schema: list of dicts {'type': 'continuous'|'categorical', ['num_categories': int]}
        (see data/schemas.py). The ORIGINAL schema, not the continuous-ified one: the
        categorical entries are what provide `num_categories`.
      col_min, col_max: per-column train-set statistics, used for the continuous columns
        only (categorical columns are divided by num_categories - 1). If None, continuous
        columns pass through unchanged until a checkpoint restores the buffers.
    """

    def __init__(self, schema, col_min=None, col_max=None):
        super().__init__()
        offset, scale = [], []
        for i, feat in enumerate(schema):
            if feat["type"] == "categorical":
                # categories 0 .. num_categories-1  ->  evenly spaced in [0, 1]
                offset.append(0.0)
                scale.append(float(max(feat["num_categories"] - 1, 1)))
            else:
                lo = float(col_min[i]) if col_min is not None else 0.0
                hi = float(col_max[i]) if col_max is not None else 1.0
                offset.append(lo)
                # a constant feature has max == min: keep the denominator at 1 -> maps to 0
                scale.append(max(hi - lo, 1e-8))
        self.register_buffer("col_min", torch.tensor(offset, dtype=torch.float32))
        self.register_buffer("col_range", torch.tensor(scale, dtype=torch.float32))

    def forward(self, x):
        # clamp: values outside the train range (val/test) would otherwise leave [0, 1]
        return ((x - self.col_min) / self.col_range).clamp(0.0, 1.0)

    def extra_repr(self):
        return f"n_features={self.col_min.numel()}"


def load_feature_stats(path):
    """
    Read the JSON written by scripts/compute_feature_stats.py.
    Returns None if `path` is empty or the file does not exist (continuous columns then
    pass through unscaled, and the checkpoint's buffers take over on load_from_checkpoint).
    """
    if not path:
        return None
    p = Path(path)
    if not p.exists():
        print(f"WARNING: feature stats not found at {p}; continuous features left unscaled")
        return None
    return json.loads(p.read_text(encoding="utf-8"))
