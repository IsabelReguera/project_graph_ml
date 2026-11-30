# Feature embedders

The three interchangeable feature encoders in `src/gmnbind/models/tokenizer.py`,
selected by `model.embedding_type` in the experiment config:

| `embedding_type` | class | idea |
|---|---|---|
| `"tokenizer"` | `FeatureTokenizer` | every feature is projected to the same `token_dim`, tokens are concatenated and mixed by an MLP |
| `"dense"` | `DenseFeatureEmbedding` | categoricals get a small embedding, continuous features stay scalars, one MLP mixes everything |
| `"encoder"` | `FeatureEncoder` | each feature is handled according to what it is: standardized scalar, binary scalar, sized embedding, or radial basis for distances |

They all live inside `DualGraphTokenizer`, which builds **four** independent
encoders (protein nodes, protein edges, ligand nodes, ligand edges) and is the
first layer of both models (`BaselineGNN` and `GraphMatchingNetwork`).

```
Data (.pt)  ->  DualGraphTokenizer  ->  propagation      ->  pooling -> head -> pAffinity
                 4 encoders + LayerNorm   GINEConv / GMNLayer
```

---

## 1. What arrives at the encoders

The raw columns come from `src/gmnbind/data/{protein,ligand}.py` and their order
is declared in `src/gmnbind/data/schemas.py`. Categorical columns are stored as
floats and cast to `long` inside the encoder.

### `protein.x` — [N_res, 9]

| # | feature | type | raw range |
|---|---|---|---|
| 0-6 | `meiler_0..6` | continuous | roughly 0-10, one different scale per descriptor |
| 7 | `b_factor` | continuous | ~0-100 (crystallographic, long tail) |
| 8 | `residue_type` | categorical, 21 | 0-20 (20 standard + 1 unknown) |

### `protein.edge_attr` — [E, 2]

| # | feature | type | raw range |
|---|---|---|---|
| 0 | `bond_type` | categorical, 2 | 0 = spatial contact, 1 = peptide bond |
| 1 | `ca_distance` | continuous, **distance** | 3.5 Å to `protein.edges.distance_threshold` |

The protein graphs as saved also contain one self-loop per residue, with distance
0 and bond type 0, because `long_interaction_threshold` was 0 when they were
generated. `ComplexDataset` drops them on load (`drop_self_loops`), so the
encoders never see them. `RBFExpansion` clamps a distance into the range of its
centers anyway, so an out-of-range value reads as "at the boundary" instead of
producing an all-zero vector with no gradient.

### `ligand.x` — [N_atoms, 7]

| # | feature | type | raw range |
|---|---|---|---|
| 0 | `element` | categorical, 13 | index in `schemas.ELEMENTS`, 0 = other |
| 1 | `degree` | continuous | 1-4 |
| 2 | `total_hs` | continuous | 0-3 |
| 3 | `formal_charge` | continuous | -1 to +1 mostly |
| 4 | `aromatic` | categorical, 2 | 0/1 |
| 5 | `in_ring` | categorical, 2 | 0/1 |
| 6 | `hybridization` | categorical, 7 | 0-6 |

The element column is **not** the atomic number. `schemas.ELEMENTS` maps Z to a
small index (H, B, C, N, O, F, P, S, Se, Cl, Br, I, + `0 = other`). Measured on
2,720 PDBbind v2020 ligands those 12 elements cover 99.999% of the atoms and
only 0.11% of the ligands contain anything else (Fe, Ru, Zn, Cu, Pt, Co, As, Be).
A 13-row embedding table is learnable from ~9k complexes; a 120-row one is not,
because 108 of its rows would never receive a gradient, and the rare elements
that do appear (Pt in 1 ligand out of 2,720) would keep an embedding that is
still at its initialization value. Pooling them into a trained `other` row also
means an element seen only in the test set gets a meaningful vector instead of
noise.

**Where the mapping happens.** The `.pt` files store the raw atomic number:
`ligand.py` writes `atom.GetAtomicNum()`, so what is on disk is the physical
quantity and the choice of vocabulary stays on the model side. The conversion is
applied once, when a graph is loaded, in `ComplexDataset.__getitem__`:

```python
ligand.x[:, 0] = ELEMENT_LUT[ligand.x[:, 0].long()]
```

This is the **only** place it is applied, and it must stay that way: applying it
twice would silently corrupt the column (index 3 = C would be re-read as
Z = 3 = Li, hence `other`). The consequence is that the data on disk and the
data the model sees differ in this one column, which `meta.json` does not
record — the upside is that changing the vocabulary costs nothing and never
requires reprocessing the complexes.

### `ligand.edge_attr` — [E, 3]

| # | feature | type | raw range |
|---|---|---|---|
| 0 | `bond_type` | categorical, 5 | 0 = virtual, 1 = single, 2 = double, 3 = triple, 4 = aromatic |
| 1 | `conjugated` | categorical, 2 | 0/1 |
| 2 | `distance` | continuous, **distance** | 1.0 Å to `ligand.distance_cutoff` |

---

## 2. Shared contract

Every encoder maps `[N, n_features] -> [N, hidden_sizes[-1]]`, with
`hidden_sizes` = `node_embedding_dims` or `edge_embedding_dims` from the config
(currently `[32, 16]`, so **16 dimensions out**). The MLP is always
`Linear(input_dim, 32) -> ReLU -> Linear(32, 16)`.

After the encoder, `DualGraphTokenizer.forward` applies one `nn.LayerNorm(16)`
per tensor:

```python
prot_batch.x = self.norm_prot_nodes(self.protein_node_enc(prot_batch.x))
```

LayerNorm normalizes **along the 16 features of each row**: after it, every node
(and every edge) has mean 0 and standard deviation 1 across its own 16
dimensions, hence a fixed vector norm of `sqrt(16) = 4`. Only the *direction* of
the embedding survives; its magnitude does not. It then rescales with a
learnable gain and bias (32 parameters per LayerNorm, 128 in total).

This is also the reason why raw-scale differences between features are not fatal
for any of the three encoders — but they are paid for in optimization: a column
with range 0-100 next to columns with range 0-1 dominates the gradient of the
first `Linear` until the weights adapt.

---

## 3. `"tokenizer"` — `FeatureTokenizer`

Every feature, whatever it is, is projected to the same `token_dim` (64):

```
continuous  ->  Linear(1, 64)
categorical ->  nn.Embedding(num_categories, 64)
concat all tokens  ->  [N, n_features * 64]  ->  MLP -> [N, 16]
```

### Worked example — one aromatic C-C bond of the ligand

Raw row: `[4.0, 1.0, 1.42]` (aromatic bond, conjugated, 1.42 Å)

| column | handling | output |
|---|---|---|
| `bond_type = 4` | `Embedding(5, 64)` row 4 | 64 values |
| `conjugated = 1` | `Embedding(2, 64)` row 1 | 64 values |
| `distance = 1.42` | `Linear(1, 64)`: `w * 1.42 + b` | 64 values |

concat -> `[192]` -> `Linear(192, 32)` -> ReLU -> `Linear(32, 16)` -> LayerNorm -> `[16]`

### Remarks

- The distance enters as **one scalar multiplied by a vector**: all 64 values of
  that token are perfectly collinear in the distance. The token adds no
  information over the scalar itself.
- Since there is **no nonlinearity between the per-feature projection and the
  aggregator MLP**, the whole continuous branch is a linear map of a linear map:
  `Linear(192, 32) . concat(Linear(1,64) x 3)` can be rewritten exactly as a
  single `Linear(3, 32)`. The tokenizer is therefore a *reparameterization* with
  ~10x more parameters, not a more expressive model. This is the explanation of
  the ablation result (dense matches tokenizer with far fewer parameters).
- It is the configuration used for the exam paper, kept as the reference.

---

## 4. `"dense"` — `DenseFeatureEmbedding`

```
continuous  ->  kept as a scalar (raw value, no scaling)
categorical ->  nn.Embedding(num_categories, cat_emb_dim)   # cat_emb_dim = 8
concat      ->  [N, input_dim]  ->  MLP -> [N, 16]
```

### Worked example — same bond `[4.0, 1.0, 1.42]`

| column | handling | output |
|---|---|---|
| `bond_type = 4` | `Embedding(5, 8)` row 4 | 8 values |
| `conjugated = 1` | `Embedding(2, 8)` row 1 | 8 values |
| `distance = 1.42` | passthrough | `1.42` |

concat -> `[17]` -> `Linear(17, 32)` -> ReLU -> `Linear(32, 16)` -> LayerNorm -> `[16]`

### Remarks

- Mathematically equivalent to the tokenizer (see above) at a tenth of the cost.
- Every categorical gets the same 8 dimensions regardless of cardinality: the
  binary `conjugated` is described by 8 numbers (16 parameters for what 1 bit
  carries), and so is `residue_type` with 21 values.
- Continuous features are **not** normalized: `b_factor` (~0-100) enters the
  same `Linear` as `formal_charge` (~-1 to 1).

---

## 5. `"encoder"` — `FeatureEncoder`

Each column is handled according to what it actually is:

| detected as | condition in the schema | handling | width |
|---|---|---|---|
| `distance` | `'distance': True` and `n_rbf > 0` | radial basis over `[d_min, d_max]` | `n_rbf` (16) |
| `binary` | `'categorical'` with `num_categories == 2` | kept as a 0/1 scalar | 1 |
| `categorical` | `'categorical'` | `nn.Embedding(num_categories, embedding_dim(num_categories))` | 2-16 |
| `continuous` | `'continuous'` | standardized by `BatchNorm1d(affine=False)`, kept as a scalar | 1 |

- **Embedding size from the cardinality**: `embedding_dim(nc) = min(16, max(2, nc // 2))`,
  so 21 residues -> 10, 13 elements -> 6, 7 hybridizations -> 3, 5 bond types -> 2.
- **Binary as a scalar**: an `Embedding(2, d)` applied to a 0/1 feature produces
  only two possible vectors, `e_0` and `e_1`; the following `Linear` sees
  `e_0 + x (e_1 - e_0)`, which is exactly what it computes from the scalar `x`
  with its own weight and bias. The embedding is `d` times the parameters for
  the same function.
- **Standardization**: `BatchNorm1d` over the continuous columns only, with
  `affine=False` (pure zero-mean/unit-variance; the `Linear` right after already
  has its own weights and bias). This is what removes the `b_factor` vs
  `formal_charge` scale problem at the source, using running statistics of the
  dataset instead of the model having to learn the rescaling.

### The radial basis (RBF)

A distance in angstrom is a magnitude, not a quantity to be mixed linearly:
4.0 Å and 4.5 Å are two different contacts, not "one a bit more than the other".
`RBFExpansion` places `n_rbf` Gaussian centers over `[d_min, d_max]` and returns
how close the distance is to each center:

```
gamma = 1 / spacing^2           spacing = (d_max - d_min) / (n_rbf - 1)
rbf_k(d) = exp(-gamma * (d - center_k)^2)
```

The range comes from the config that generated the data, read by
`gmnbind.data.schemas.distance_ranges(processed_dir)` out of
`data/processed/<version>/meta.json`:

- `protein_edge`: `(3.5, protein.edges.distance_threshold)` — 3.5 Å because two
  consecutive Cα are ~3.8 Å apart, so nothing shorter can occur.
- `ligand_edge`: `(1.0, ligand.distance_cutoff)` — 1.0 Å is the shortest
  covalent bond; when `distance_cutoff` is `null` (bonds only) the max is 1.8 Å.

The centers are placed over the interval the distances **actually span**, not
from 0: with `v3_smaller_thresholds` (protein 6.5 Å, ligand 3.5 Å) a basis
starting at 0 would waste half of its functions on distances that never occur.

With `n_rbf: 0` the expansion is disabled and the distance becomes an ordinary
standardized scalar — this is the "encoder without RBF" ablation variant.

### Worked example — same bond `[4.0, 1.0, 1.42]`, data version `v3_smaller_thresholds`

| column | handling | output |
|---|---|---|
| `bond_type = 4` | `Embedding(5, 2)` row 4 | 2 values |
| `conjugated = 1` | binary scalar | `1.0` |
| `distance = 1.42` | RBF, range (1.0, 3.5), 16 centers, spacing 0.167, gamma 36 | 16 values |

RBF of 1.42 Å (centers 1.00, 1.17, 1.33, 1.50, ... 3.50):

```
0.00 0.10 0.76 0.79 0.11 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00
```

and the same column for a virtual contact at 3.10 Å:

```
0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.08 0.70 0.85 0.14 0.00
```

Two or three active values locate the distance, the rest are zero: the layer
after it can give a specific weight to "1.4 Å" without having to approximate a
nonlinear function of a scalar.

concat -> `[19]` -> `Linear(19, 32)` -> ReLU -> `Linear(32, 16)` -> LayerNorm -> `[16]`

### Second example — one aromatic carbon of the ligand

Raw row `[3.0, 2.0, 1.0, 0.0, 1.0, 1.0, 2.0]` (C, degree 2, 1 H, charge 0,
aromatic, in ring, SP2):

| column | handling | output |
|---|---|---|
| `element = 3` (C) | `Embedding(13, 6)` row 3 | 6 values |
| `degree = 2` | BatchNorm -> scalar | ~`-0.3` (dataset mean ~2.3) |
| `total_hs = 1` | BatchNorm -> scalar | ~`+0.6` |
| `formal_charge = 0` | BatchNorm -> scalar | ~`0.0` |
| `aromatic = 1` | binary scalar | `1.0` |
| `in_ring = 1` | binary scalar | `1.0` |
| `hybridization = 2` | `Embedding(7, 3)` row 2 | 3 values |

concat -> `[14]` -> `Linear(14, 32)` -> ReLU -> `Linear(32, 16)` -> LayerNorm -> `[16]`

(The three standardized values depend on the running statistics of the dataset:
the numbers above are indicative.)

---

## 6. Input width and parameters

With the current config (`token_dim: 64`, `cat_emb_dim: 8`, `max_emb_dim: 16`,
`n_rbf: 16`, `node_embedding_dims: [32, 16]`, `edge_embedding_dims: [32, 16]`):

| encoder | MLP input width | | | parameters | | |
|---|---|---|---|---|---|---|
| | `tokenizer` | `dense` | `encoder` | `tokenizer` | `dense` | `encoder` |
| protein nodes | 576 | 16 | 18 | 21,360 | 1,240 | 1,346 |
| protein edges | 128 | 9 | 17 | 4,912 | 864 | 1,104 |
| ligand nodes | 448 | 35 | 14 | 16,816 | 1,872 | 1,107 |
| ligand edges | 192 | 17 | 19 | 7,280 | 1,160 | 1,178 |
| **total** | | | | **50,368** | **5,136** | **4,735** |

Plus 128 parameters of the four LayerNorms, identical in the three cases.

`encoder` is the cheapest of the three while being the only one that treats
distances nonlinearly: the RBF widens the edge inputs (17 and 19 instead of 9
and 17) but the savings on the categoricals more than pay for it.

---

## 7. Configuration

```yaml
model:
  embedding_type: "tokenizer"  # "tokenizer" | "dense" | "encoder"
  cat_emb_dim: 8               # only for "dense"
  max_emb_dim: 16              # only for "encoder"
  n_rbf: 16                    # only for "encoder", 0 disables the RBF
```

`"encoder"` needs the distance ranges of the data version it is trained on:
`build_model(model_cfg, processed_dir)` reads them from
`data/processed/<version>/meta.json` and they are stored in the
hyperparameters of the checkpoint, so `load_from_checkpoint` does not need
`meta.json` again. In a notebook, `build_model(cfg["model"])` without
`processed_dir` works for the other two encoders and raises an explicit error
for `"encoder"`.

### Ablation variants

| variant | config | question |
|---|---|---|
| 1 | `embedding_type: "tokenizer"` | reference (exam paper) |
| 2 | `embedding_type: "dense"` | do the per-feature tokens buy anything? |
| 3 | `embedding_type: "encoder"`, `n_rbf: 0` | does per-type handling + standardization help? |
| 4 | `embedding_type: "encoder"`, `n_rbf: 16` | does the nonlinear treatment of distance help? |

3 vs 4 isolates the contribution of the RBF; 2 vs 3 that of standardization and
of the sized embeddings.

---

## 8. Note — edge features and spatial information

All three encoders process the **edge** features, not only the nodes:
`edge_attr` is embedded to 16 dimensions and consumed during propagation
(`GINEConv(..., edge_dim=...)` in the baseline, `GMNLayer` in the GMN). So the
geometry is never ignored: with `tokenizer` and `dense` the distance is used as
a raw scalar, with `encoder` it is expanded on the radial basis. The difference
between them is *how well* the distance can be used, not *whether* it is.
