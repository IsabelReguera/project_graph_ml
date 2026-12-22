# Results - embedding and thresholds

**Grid** `{gmn, baseline}` x `{v2, v3}` x `{tokenizer, dense, encoder}`, 1 layer, split
`v2020_casf` (7,885 / 1,391 / 285). 12 runs, 15.5 h. Single seed (47).

**Question** which feature encoder, and do the contact thresholds matter.

## All runs

| run | params | val_loss | MAE | Pearson | Spearman | CI | SD |
|---|---:|---:|---:|---:|---:|---:|---:|
| gmn_v2_encoder | 31,520 | **1.8498** | 1.0670 | **0.7086** | 0.6986 | 0.7556 | 1.3563 |
| gmn_v3_encoder | 31,520 | 1.8770 | 1.0713 | 0.7037 | 0.6924 | 0.7530 | 1.3656 |
| baseline_v3_encoder | 22,016 | 1.8896 | 1.0674 | 0.7036 | 0.6937 | 0.7541 | 1.3659 |
| baseline_v2_encoder | 22,016 | 1.8966 | 1.0757 | 0.7074 | 0.7017 | **0.7563** | 1.3586 |
| baseline_v3_dense | 22,705 | 2.0623 | 1.1261 | 0.6655 | 0.6531 | 0.7358 | 1.4347 |
| baseline_v3_tokenizer | 40,129 | 2.0963 | 1.1354 | 0.6611 | 0.6497 | 0.7339 | 1.4422 |
| baseline_v2_dense | 22,705 | 2.1012 | 1.1305 | 0.6596 | 0.6492 | 0.7346 | 1.4446 |
| gmn_v3_tokenizer | 49,633 | 2.1018 | 1.1376 | 0.6591 | 0.6470 | 0.7335 | 1.4456 |
| baseline_v2_tokenizer | 40,129 | 2.1561 | 1.1324 | 0.6566 | 0.6407 | 0.7320 | 1.4498 |
| gmn_v3_dense | 32,209 | 2.1594 | 1.1607 | 0.6491 | 0.6413 | 0.7303 | 1.4622 |
| gmn_v2_dense | 32,209 | 2.2023 | 1.1735 | 0.6366 | 0.6323 | 0.7258 | 1.4823 |
| gmn_v2_tokenizer | 49,633 | 2.2028 | 1.1553 | 0.6430 | 0.6328 | 0.7279 | 1.4720 |

## Mean over the four model x version cells

| encoder | val_loss | Pearson | params (gmn / baseline) |
|---|---:|---:|---|
| **encoder** | **1.8783** | **0.7058** | **31,520 / 22,016** |
| dense | 2.1313 | 0.6527 | 32,209 / 22,705 |
| tokenizer | 2.1393 | 0.6550 | 49,633 / 40,129 |

## Findings

1. **`encoder` wins decisively**: 0.25 val_loss and 0.05 Pearson over both alternatives,
   in all four cells, with the fewest parameters.
2. **`tokenizer` == `dense`** (2.1393 vs 2.1313). With no nonlinearity between the
   per-feature projection and the aggregator MLP, the tokenizer is a redundant
   reparameterization of dense: 20k extra parameters buy nothing.
3. **Mechanism** (notebook `02_embeddings.ipynb`): the BatchNorm standardization of the
   continuous columns keeps the protein branch from collapsing. Protein node cosine
   similarity 0.037-0.056 with `encoder` against 0.316-0.955 with the others; effective
   rank 13.8-15.2 against 1.4-6.3. Without it `b_factor` (range 0-100) dominates the
   projection.
4. **Noise floor.** The four `encoder` runs are four independent configurations within
   0.005 Pearson. That 0.005 is the bar later experiments use: a difference smaller than
   it is not a result at single seed.
5. **Thresholds v2 vs v3: no winner** (1.8498/1.8966 against 1.8770/1.8896). Motivated
   redoing the thresholds as a wider sweep, v4/v5/v6.
6. Cross-attention is worth 0.03 (v2) and 0.013 (v3) val_loss here - at or below the
   noise floor, so not a claim.

## Limits

Single seed, validation only on a random split with protein leakage. CASF-2016 never
evaluated. Data versions v2/v3 still carried the two feature bugs (raw atomic numbers,
16.4% self-loops) fixed at load time, so these runs are not comparable with v4/v5/v6.

## Led to

`encoder` fixed for everything after; thresholds re-run as v4/v5/v6 in `capacity_depth`.
