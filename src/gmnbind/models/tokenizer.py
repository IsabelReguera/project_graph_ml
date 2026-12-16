import torch
import torch.nn as nn
from gmnbind.data.schemas import DATASET_SCHEMAS

ACTIVATIONS = {"relu": nn.ReLU, "gelu": nn.GELU}


def make_activation(name="relu"):
    """A new activation module. Every MLP of the models goes through this, so the
    choice is one config key instead of a dozen hard-coded nn.ReLU()."""
    if name not in ACTIVATIONS:
        raise ValueError(f"Unknown activation: {name}. Available: {list(ACTIVATIONS)}")
    return ACTIVATIONS[name]()

PROTEIN_NODE_SCHEMA = DATASET_SCHEMAS['protein_node']
LIGAND_NODE_SCHEMA = DATASET_SCHEMAS['ligand_node']
PROTEIN_EDGE_SCHEMA = DATASET_SCHEMAS['protein_edge']
LIGAND_EDGE_SCHEMA = DATASET_SCHEMAS['ligand_edge']


class FeatureTokenizer(nn.Module):
    """
    Projects each feature individually into a token_dim space,
    concatenates the tokens and aggregates them with a variable-depth MLP.

    Continuous features:   Linear(1, token_dim)
    Categorical features:  nn.Embedding(num_categories, token_dim)

    Aggregation: Linear(N·token_dim, hidden_dim) -> ReLU -> ... -> Linear(..., hidden_dim[-1])
    Output: [N_nodes, hidden_dim[-1]]
    """

    def __init__(self, schema, token_dim, mlp_hidden_layers=None, activation="relu"):
        """
        Args:
          schema: list of dicts {'type': 'continuous'|'categorical', ['num_categories': int]}
          token_dim: projection dimension for each individual feature.
          mlp_hidden_layers: list of ints for the MLP aggregator layer sizes (optional).
            If None, forward returns the raw token concatenation [N, n_features * token_dim].
        """
        super().__init__()
        self.schema = schema
        n = len(schema)

        projectors = []
        for feat in schema:
            if feat['type'] == 'continuous':
                projectors.append(nn.Linear(1, token_dim))
            elif feat['type'] == 'categorical':
                projectors.append(nn.Embedding(feat['num_categories'], token_dim))
            else:
                raise ValueError(f"Unknown feature type: {feat['type']}")
        self.projectors = nn.ModuleList(projectors)

        if mlp_hidden_layers is not None:
            mlp_input_dim = n * token_dim
            n_layers = len(mlp_hidden_layers)
            layers = [nn.Linear(mlp_input_dim, mlp_hidden_layers[0])]
            for i in range(1, n_layers):
                layers.append(make_activation(activation))
                layers.append(nn.Linear(mlp_hidden_layers[i - 1], mlp_hidden_layers[i]))
            self.mlp = nn.Sequential(*layers)
            
        else:
            self.mlp = None
    
    def forward(self, x):
        """
        Args:
          x: [N, n_features] float tensor. Categorical columns are float
             but are cast to long internally.
        Returns:
          [N, mlp_hidden_layers[-1]] if MLP is present, else [N, n_features * token_dim].
        """
        tokens = []
        for i, (feat, proj) in enumerate(zip(self.schema, self.projectors)):
            if feat['type'] == 'categorical':
                tokens.append(proj(x[:, i].long()))
            else:
                tokens.append(proj(x[:, i:i + 1]))

        out = torch.cat(tokens, dim=-1)
        return self.mlp(out) if self.mlp is not None else out


class DenseFeatureEmbedding(nn.Module):
    """
    Alternative to FeatureTokenizer, selected in DualGraphTokenizer via
    embedding_type="dense".

    Instead of projecting each feature individually to token_dim and then
    aggregating them with an MLP, this module:
      1) Embeds every categorical feature with a small nn.Embedding
         (dimension `cat_emb_dim`).
      2) Keeps every continuous feature as a scalar.
      3) Concatenates the resulting vector and passes it through a single
         feed-forward MLP that projects it to the final hidden dimension.

    Output shape matches FeatureTokenizer, so the two encoders are
    interchangeable inside DualGraphTokenizer.
    """

    def __init__(self, schema, hidden_sizes, cat_emb_dim=8, activation="relu"):
        """
        Args:
          schema: list of dicts {'type': 'continuous' | 'categorical',
                                 ['num_categories': int]}
          hidden_sizes: list of ints for the MLP (same convention as
                        FeatureTokenizer; last element is the output dim).
          cat_emb_dim: embedding size used for every categorical feature.
        """
        super().__init__()
        self.schema = schema

        # Per-feature preprocessing: one Embedding per categorical feature,
        # continuous features pass through as scalars.
        self.cat_embeddings = nn.ModuleDict()
        input_dim = 0
        for i, feat in enumerate(schema):
            if feat['type'] == 'categorical':
                # Keys are stringified indices (ModuleDict requires string keys).
                self.cat_embeddings[str(i)] = nn.Embedding(feat['num_categories'], cat_emb_dim)
                input_dim += cat_emb_dim
            elif feat['type'] == 'continuous':
                input_dim += 1
            else:
                raise ValueError(f"Unknown feature type: {feat['type']}")

        # Final MLP that mixes all features together and projects to hidden_sizes[-1].
        layers = [nn.Linear(input_dim, hidden_sizes[0])]
        for i in range(1, len(hidden_sizes)):
            layers.append(make_activation(activation))
            layers.append(nn.Linear(hidden_sizes[i - 1], hidden_sizes[i]))
        self.mlp = nn.Sequential(*layers)

    def forward(self, x):
        """
        Args:
          x: [N, n_features] float tensor. Categorical columns are stored as
             floats but cast to long before being passed to nn.Embedding.
        Returns:
          [N, hidden_sizes[-1]] tensor.
        """
        parts = []
        for i, feat in enumerate(self.schema):
            if feat['type'] == 'categorical':
                # Lookup embedding for each categorical index.
                parts.append(self.cat_embeddings[str(i)](x[:, i].long()))
            else:
                # Keep continuous feature as-is (shape [N, 1]).
                parts.append(x[:, i:i + 1])

        # Concatenate [continuous scalars + categorical embeddings] along feature dim,
        # then project to final hidden space.
        concat = torch.cat(parts, dim=-1)
        return self.mlp(concat)


class RBFExpansion(nn.Module):
    """
    Gaussian radial basis expansion: one distance becomes n_rbf local activations.

    A distance in angstrom is a magnitude, not a quantity to be mixed linearly:
    "4.0 vs 4.5 angstrom" is a different contact, not twice something. The centers
    are spread over the interval the distances actually span, [d_min, cutoff],
    and each basis function answers "how close is this distance to my center?".
    """

    def __init__(self, d_min, cutoff, n_rbf=16):
        super().__init__()
        if n_rbf < 2:
            raise ValueError(f"n_rbf must be >= 2, got {n_rbf}")
        if not cutoff > d_min:
            raise ValueError(f"empty distance range: d_min={d_min}, cutoff={cutoff}")
        centers = torch.linspace(d_min, cutoff, n_rbf)
        self.register_buffer("centers", centers)
        # width of one basis function = spacing of the centers
        self.gamma = 1.0 / (centers[1] - centers[0]).item() ** 2

    def forward(self, d):
        """[N, 1] -> [N, n_rbf]"""
        # A distance outside [d_min, cutoff] would fall far from every center and give
        # an all-zero vector, i.e. an edge silently carrying no distance information.
        # Clamping makes it read as "at the boundary" instead, which is honest and
        # keeps a gradient. It only ever touches values the data should not contain:
        # run lightning_logs/_verify/check_distances.py to see whether it does.
        d = d.clamp(self.centers[0], self.centers[-1])
        return torch.exp(-self.gamma * (d - self.centers) ** 2)


def embedding_dim(num_categories, max_dim=16):
    """Embedding size from the cardinality: a 7-valued feature does not need 64 dimensions."""
    return min(max_dim, max(2, num_categories // 2))


class FeatureEncoder(nn.Module):
    """
    Third feature encoder, selected in DualGraphTokenizer via embedding_type="encoder".

    Unlike FeatureTokenizer (same treatment for every feature) and
    DenseFeatureEmbedding (one embedding size for every categorical), it handles
    each feature according to what it actually is:

      continuous   -> standardized (BatchNorm over the raw column), kept as a scalar
      binary       -> kept as a 0/1 scalar (an Embedding(2, d) is an equivalent
                      reparameterization of it, with d times more parameters)
      categorical  -> nn.Embedding, size derived from the cardinality
      distance     -> radial basis expansion over [d_min, d_max]

    Everything is concatenated and projected by one MLP, so the output shape
    matches the other two encoders and they stay interchangeable.

    A categorical feature with num_categories == 2 is detected as binary; a
    continuous feature marked 'distance': True in the schema is expanded with the
    radial basis (and needs `distance_range`). With n_rbf=0 the expansion is
    disabled and the distance is treated as an ordinary standardized scalar,
    which gives the "encoder without RBF" ablation variant.
    """

    def __init__(self, schema, hidden_sizes, distance_range=None, max_emb_dim=16,
                 n_rbf=16, activation="relu"):
        """
        Args:
          schema: list of dicts {'type': 'continuous' | 'categorical',
                                 ['num_categories': int], ['distance': bool]}
          hidden_sizes: list of ints for the MLP (same convention as the other
                        encoders; the last element is the output dimension).
          distance_range: (d_min, d_max) in angstrom for the distance columns of this
                        schema, from gmnbind.data.schemas.distance_ranges(processed_dir).
                        Required if the schema has a 'distance' feature and n_rbf > 0.
          max_emb_dim: upper bound on the size of a categorical embedding.
          n_rbf: number of radial basis functions per distance (0 disables the expansion).
        """
        super().__init__()
        self.schema = schema
        self.embeddings = nn.ModuleDict()
        self.rbfs = nn.ModuleDict()
        self.kinds = []          # how each column is actually handled
        n_scalar, input_dim = 0, 0

        for i, feat in enumerate(schema):
            kind = feat['type']
            if feat.get('distance', False) and n_rbf > 0:
                if distance_range is None:
                    raise ValueError(
                        f"feature {i} ({feat.get('name', '?')}) is a distance but no "
                        "distance_range was given: pass "
                        "gmnbind.data.schemas.distance_ranges(processed_dir)[<schema>]"
                    )
                d_min, d_max = distance_range
                self.rbfs[str(i)] = RBFExpansion(d_min, d_max, n_rbf)
                self.kinds.append('distance')
                input_dim += n_rbf
            elif kind == 'categorical' and feat['num_categories'] == 2:
                # a 0/1 scalar carries the same information as an Embedding(2, d)
                self.kinds.append('binary')
                input_dim += 1
            elif kind == 'categorical':
                d = embedding_dim(feat['num_categories'], max_emb_dim)
                # Keys are stringified indices (ModuleDict requires string keys).
                self.embeddings[str(i)] = nn.Embedding(feat['num_categories'], d)
                self.kinds.append('categorical')
                input_dim += d
            elif kind == 'continuous':
                self.kinds.append('continuous')
                n_scalar += 1
                input_dim += 1
            else:
                raise ValueError(f"Unknown feature type: {kind}")

        # Columns standardized together by the BatchNorm (affine=False: pure
        # standardization, the MLP right after already has weights and bias).
        self.cont_idx = [i for i, k in enumerate(self.kinds) if k == 'continuous']
        self.scaler = nn.BatchNorm1d(n_scalar, affine=False) if n_scalar else None

        # Final MLP that mixes all features together and projects to hidden_sizes[-1].
        layers = [nn.Linear(input_dim, hidden_sizes[0])]
        for i in range(1, len(hidden_sizes)):
            layers.append(make_activation(activation))
            layers.append(nn.Linear(hidden_sizes[i - 1], hidden_sizes[i]))
        self.mlp = nn.Sequential(*layers)

    def forward(self, x):
        """
        Args:
          x: [N, n_features] float tensor. Categorical columns are stored as
             floats but cast to long before being passed to nn.Embedding.
        Returns:
          [N, hidden_sizes[-1]] tensor.
        """
        scaled = self.scaler(x[:, self.cont_idx]) if self.scaler is not None else None

        parts, k = [], 0
        for i, kind in enumerate(self.kinds):
            if kind == 'categorical':
                parts.append(self.embeddings[str(i)](x[:, i].long()))
            elif kind == 'distance':
                parts.append(self.rbfs[str(i)](x[:, i:i + 1]))
            elif kind == 'continuous':
                parts.append(scaled[:, k:k + 1])
                k += 1
            else:                                  # binary: kept as a 0/1 scalar
                parts.append(x[:, i:i + 1])

        return self.mlp(torch.cat(parts, dim=-1))


class DualGraphTokenizer(nn.Module):
    """
    Tokenizes nodes and edges of both protein and ligand graphs into the same
    latent space using one FeatureTokenizer per tensor.
    Receives and returns PyG Data/Batch objects with updated .x and .edge_attr.
    """

    def __init__(self, token_dim,
                 node_hidden_sizes, edge_protein_hidden_sizes, edge_ligand_hidden_sizes,
                 embedding_type="tokenizer", cat_emb_dim=8,
                 distance_ranges=None, max_emb_dim=16, n_rbf=16, activation="relu"):
        """
        Args:
          token_dim: individual projection dimension for each feature.
            The last element is the final protein node embedding dimension.
          node_hidden_sizes: list of ints for the single node MLP.
          edge_protein_hidden_sizes: list of ints for the protein edge MLP.
          edge_ligand_hidden_sizes: list of ints for the ligand edge MLP.
          embedding_type: feature encoder to use, "tokenizer" (FeatureTokenizer),
            "dense" (DenseFeatureEmbedding) or "encoder" (FeatureEncoder).
            The three are interchangeable.
          cat_emb_dim: categorical embedding size, used only when embedding_type="dense".
          distance_ranges: {'protein_edge': (d_min, d_max), 'ligand_edge': (d_min, d_max)}
            from gmnbind.data.schemas.distance_ranges(processed_dir); used only when
            embedding_type="encoder" (and only if n_rbf > 0).
          max_emb_dim: upper bound on a categorical embedding, only for "encoder".
          n_rbf: radial basis functions per distance, only for "encoder" (0 disables them).
        """
        super().__init__()

        self.norm_prot_nodes = nn.LayerNorm(node_hidden_sizes[-1])
        self.norm_lig_nodes = nn.LayerNorm(node_hidden_sizes[-1])
        self.norm_prot_edges = nn.LayerNorm(edge_protein_hidden_sizes[-1])
        self.norm_lig_edges  = nn.LayerNorm(edge_ligand_hidden_sizes[-1])

        # make_enc(schema, hidden_sizes, distance_range): distance_range is used
        # only by FeatureEncoder, the other two encoders ignore it.
        if embedding_type == "tokenizer":
            def make_enc(schema, hidden_sizes, distance_range=None):
                return FeatureTokenizer(schema, token_dim, mlp_hidden_layers=hidden_sizes,
                                        activation=activation)
        elif embedding_type == "dense":
            def make_enc(schema, hidden_sizes, distance_range=None):
                return DenseFeatureEmbedding(schema, hidden_sizes=hidden_sizes,
                                             cat_emb_dim=cat_emb_dim, activation=activation)
        elif embedding_type == "encoder":
            def make_enc(schema, hidden_sizes, distance_range=None):
                return FeatureEncoder(schema, hidden_sizes, distance_range=distance_range,
                                      max_emb_dim=max_emb_dim, n_rbf=n_rbf,
                                      activation=activation)
        else:
            raise ValueError(f"Unknown embedding_type: {embedding_type}")

        ranges = distance_ranges or {}
        self.protein_node_enc = make_enc(PROTEIN_NODE_SCHEMA, node_hidden_sizes)
        self.protein_edge_enc = make_enc(PROTEIN_EDGE_SCHEMA, edge_protein_hidden_sizes,
                                         ranges.get("protein_edge"))
        self.ligand_node_enc  = make_enc(LIGAND_NODE_SCHEMA,  node_hidden_sizes)
        self.ligand_edge_enc  = make_enc(LIGAND_EDGE_SCHEMA,  edge_ligand_hidden_sizes,
                                         ranges.get("ligand_edge"))

    def forward(self, prot_batch_in, lig_batch_in):
        """
        Args:
          prot_batch_in, lig_batch_in: PyG Data or Batch with .x and .edge_attr.
        Returns:
          prot_batch, lig_batch: copies with .x [N, node_dim] and .edge_attr [E, edge_dim] replaced by embeddings.
        """
        prot_batch = prot_batch_in.clone()
        lig_batch  = lig_batch_in.clone()

        prot_batch.x         = self.norm_prot_nodes(self.protein_node_enc(prot_batch.x))
        prot_batch.edge_attr = self.norm_prot_edges(self.protein_edge_enc(prot_batch.edge_attr))
        lig_batch.x          = self.norm_lig_nodes(self.ligand_node_enc(lig_batch.x))
        lig_batch.edge_attr  = self.norm_lig_edges(self.ligand_edge_enc(lig_batch.edge_attr))

        return prot_batch, lig_batch
