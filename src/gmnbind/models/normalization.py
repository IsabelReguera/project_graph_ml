"""
Min-max normalization of the raw node/edge features, applied BEFORE the feature encoders.

Three modes, selected by `model.normalize_mode` and threaded down to DualGraphTokenizer:

  "none"
      No scaling at all. Features reach the encoder as they are stored on disk, and the
      categorical columns are used as nn.Embedding indices (the original behaviour).

  "all"
      Every column is scaled to [0, 1]: continuous via (x - train_min) / (train_max - train_min),
      categorical via index / (num_categories - 1). Since the categorical columns then stop
      being integer indices, DualGraphTokenizer builds its encoders from an all-continuous
      schema (`as_continuous_schema`): no Embedding is used and every feature enters the first
      Linear as a scalar. This imposes an ordering between categories (ALA < LEU < VAL) that
      has no chemical meaning -- the deliberate price of having everything in [0, 1].

  "continuous"
      Hybrid: only the continuous columns are scaled to [0, 1]; the categorical ones pass
      through untouched and keep their Embedding. This isolates the effect of the rescaling
      from the effect of dropping the embeddings, so it is the control arm for "all".

Continuous statistics come from the TRAIN split only (scripts/compute_feature_stats.py), so
no validation/test information leaks into the scaling. They live in buffers, so they travel
with the checkpoint and inference applies exactly the same scaling as training.
"""
import json
from pathlib import Path

import torch
import torch.nn as nn

NORMALIZE_MODES = ("none", "all", "continuous")


def as_continuous_schema(schema):
    """
    Same length as `schema`, with every feature declared continuous.

    Used to build the encoders in mode "all": after scaling, the categorical columns are
    scalars in [0, 1], so no Embedding lookup is possible (or meaningful).
    """
    return [{"type": "continuous"} for _ in schema]


class MinMaxFeatureNormalizer(nn.Module):
    """
    Scales the columns of a [N, n_features] feature tensor to [0, 1].

    Args:
      schema: list of dicts {'type': 'continuous'|'categorical', ['num_categories': int]}
        (see data/schemas.py). Always the ORIGINAL schema: the categorical entries are what
        provide `num_categories`.
      col_min, col_max: per-column train-set statistics, used for the continuous columns.
        If None, the continuous columns pass through unchanged until a checkpoint restores
        the buffers.
      scale_categorical: if True the categorical columns become index/(num_categories-1);
        if False they are passed through untouched, so they remain valid Embedding indices.

    Columns that are not scaled are also NOT clamped, otherwise a categorical index of 7
    would be clipped to 1.0.
    """

    def __init__(self, schema, col_min=None, col_max=None, scale_categorical=True):
        super().__init__()
        offset, scale, scaled = [], [], []
        for i, feat in enumerate(schema):
            if feat["type"] == "categorical":
                offset.append(0.0)
                if scale_categorical:
                    # categories 0 .. num_categories-1 -> evenly spaced in [0, 1]
                    scale.append(float(max(feat["num_categories"] - 1, 1)))
                    scaled.append(True)
                else:
                    scale.append(1.0)          # identity: keep the integer index
                    scaled.append(False)
            else:
                lo = float(col_min[i]) if col_min is not None else 0.0
                hi = float(col_max[i]) if col_max is not None else 1.0
                offset.append(lo)
                # a constant feature has max == min: keep the denominator at 1 -> maps to 0
                scale.append(max(hi - lo, 1e-8))
                scaled.append(True)
        self.register_buffer("col_min", torch.tensor(offset, dtype=torch.float32))
        self.register_buffer("col_range", torch.tensor(scale, dtype=torch.float32))
        self.register_buffer("scaled_mask", torch.tensor(scaled, dtype=torch.bool))

    def forward(self, x):
        out = (x - self.col_min) / self.col_range
        # clamp only the scaled columns: values outside the train range (val/test) would
        # otherwise leave [0, 1]. Pass-through columns keep their raw value.
        return torch.where(self.scaled_mask, out.clamp(0.0, 1.0), out)

    def extra_repr(self):
        return f"n_features={self.col_min.numel()}, scaled={int(self.scaled_mask.sum())}"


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
