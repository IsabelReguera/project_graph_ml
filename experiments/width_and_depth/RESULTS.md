# Results - width and depth

Two blocks, 16 runs, 8.8 h. Single seed (47). Encoder + GELU, `decay_power` 1,
100 epochs, early stopping off, warmup 5%, batch 64, max_lr 1e-3, min_lr 2e-5.

- **A** - v4, 1 layer, four width/regularization levels
- **B** - v6, `small` width, four depths

`small` [64,32] n_rbf 16 drop 0.10 l2 0.005 | `medium` [128,64] 24 / 0.25 / 0.02 |
`big` [256,128] 32 / 0.45 / 0.05 | `xl` [384,192] 40 / 0.45 / 0.05 (big's regularization
on purpose, so xl against big isolates the width alone).

## Block A - width, on v4

| level | model | params | val_loss | MAE | Pearson | Spearman | CI | SD | best ep |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| small | gmn | 31,520 | 1.7910 | 1.0369 | 0.7273 | 0.7170 | 0.7651 | 1.3191 | 86 |
| small | baseline | 22,016 | 1.9564 | 1.0734 | 0.6907 | 0.6863 | 0.7512 | 1.3900 | 69 |
| medium | gmn | 115,968 | 1.8788 | 1.0554 | 0.7161 | 0.7113 | 0.7621 | 1.3417 | 63 |
| medium | baseline | 78,528 | 1.8789 | 1.0459 | 0.7111 | 0.7084 | 0.7621 | 1.3514 | 63 |
| big | gmn | 440,512 | 1.7987 | 1.0303 | **0.7338** | **0.7232** | **0.7681** | **1.3057** | 66 |
| big | baseline | 291,904 | **1.7582** | **1.0242** | 0.7281 | 0.7199 | 0.7661 | 1.3176 | 56 |
| xl | gmn | 973,952 | 1.9818 | 1.0965 | 0.6817 | 0.6736 | 0.7451 | 1.4063 | 47 |
| xl | baseline | 640,448 | 1.8771 | 1.0582 | 0.7093 | 0.7017 | 0.7578 | 1.3549 | 49 |

### Findings

1. **Width is finished at `big`.** xl keeps big's regularization, so this is the one clean
   comparison in the ladder: doubling the parameters costs **+0.183 val_loss / -0.052
   Pearson** on the gmn and +0.119 / -0.019 on the baseline. `xl` is dropped.
   `gmn_xl` has the earliest best epoch of the grid (47) with `train_at_best` 1.624 - it
   peaks on validation before fitting the training set, then train falls 1.39 while val
   rises 0.31. The extra width buys memorization, not representation.
2. **Parameter efficiency is the real result.** `gmn_small` (31,520 params, val_loss
   1.7910, Pearson 0.7273) matches `baseline_big` (291,904 params, 1.7582, 0.7281) with
   **9x fewer parameters**, Pearson equal to within 0.0008.
3. **The gmn advantage collapses as capacity grows**, gmn - baseline:

   | level | val_loss | MAE | Pearson | Spearman | CI | SD |
   |---|---:|---:|---:|---:|---:|---:|
   | small | **-0.1654** | -0.0365 | **+0.0366** | +0.0307 | +0.0139 | -0.0709 |
   | medium | -0.0000 | +0.0095 | +0.0049 | +0.0029 | +0.0000 | -0.0096 |
   | big | +0.0406 | +0.0062 | +0.0058 | +0.0034 | +0.0020 | -0.0119 |
   | xl | +0.1047 | +0.0383 | -0.0276 | -0.0281 | -0.0127 | +0.0515 |

4. **The ladder is not monotone, and only for the gmn** (1.7910 -> 1.8788 -> 1.7987):
   `medium` is worse than `small`. Since each level moves width, dropout and l2 together,
   the dominant term is the regularization, not the width.
5. **Metric split at `big`**: the baseline wins loss/MAE/RMSE, the gmn wins
   Pearson/Spearman/CI **and SD**. SD is the error after a linear fit, so better-SD with
   worse-RMSE means the gmn predictions are better correlated but mis-scaled. CASF-2016
   measures scoring power with Pearson R and SD, not MSE.

## Block B - depth, on v6

| layers | gmn | baseline | gmn - baseline |
|---:|---:|---:|---:|
| 1 | 2.0084 | 1.9413 | +0.0671 |
| 2 | 1.9633 | 1.9432 | +0.0201 |
| 3 | **1.8641** | 1.9360 | **-0.0719** |
| 5 | 1.9872 | 2.1602 | -0.1730 |

Pearson, same order: gmn 0.6860 / 0.6974 / **0.7100** / 0.6892, baseline 0.6938 / 0.6961 /
0.6951 / 0.6485.

### Findings

1. **Depth pays on a sparse graph, and only for the gmn.** The gmn traces a clean inverted
   U with its optimum at 3 layers (+0.024 Pearson over 1 layer); the baseline is flat at
   ~1.94 from 1 to 3 (+0.001) and then collapses at 5.
   This reverses the "depth hurts in 10/12" result of `capacity_depth`, which was a
   property of v4's density (mean degree ~10) and not of the architecture. On v6 both
   graphs are chains (mean degree ~1.6 protein, ~1.9 ligand), so the receptive field grows
   linearly with depth. Each extra layer is also an extra cross-graph exchange, which is
   why depth compounds for the gmn and not for two independent GNNs.
2. **Crossover between 2 and 3 layers**: at 1 and 2 the gmn is *worse* than the baseline on
   v6 - one hop of matching on a chain is not enough.
3. At 5 layers the gmn only "wins" because the baseline collapses; 1.9872 is worse than its
   own L3. Nothing deeper was tried: `GMNLayer` has no explicit residual, and past ~8
   layers an optimization failure would be indistinguishable from oversmoothing.
4. **Depth does not recover the deleted contacts.** v6 at 3 layers (1.8641) still loses to
   v4 at 1 layer (1.7910). Propagation substitutes for part of the spatial information,
   not all of it.
5. Cost: the gmn pays 2.5x the baseline at depth (L5: 55.5 vs 22.5 min).

## What survives the noise floor

Four independent runs in `embedding_thresholds` sat within **0.005 Pearson**. At single
seed that is the bar.

**Supported**: gmn over baseline at low capacity on v4 (+0.037 Pearson, 7x the floor);
depth helps the gmn on a sparse graph and not the baseline (+0.024 against +0.001);
`xl` below `big` for both models; v4 above v6.

**Not supported**: gmn against baseline at `medium` and `big` (+0.005 and +0.006 Pearson,
with `medium` at 1.8788 against 1.8789). Presenting those as an advantage would not survive
review.

## Open question

`gmn_v4_big_L1` here (1.7987) is worse on **every** metric than its twin
`gmn_v4_L1_big` in `capacity_depth` (1.7009), at identical architecture, data and seed.
Four things differ: dropout 0.35 -> 0.45, `l2_norm` 0.01 -> 0.05, `decay_power` 2 -> 1,
epochs 150 -> 100. The baseline instead improved slightly (1.7796 -> 1.7582), so the effect
is asymmetric. One run of gmn at `big` with dropout 0.35 and `l2_norm` 0.01 under the
current schedule separates regularization from schedule (~40 min).

## Limits and next steps

Single seed; validation only, on a random split with protein leakage; **CASF-2016 has never
been evaluated** - `train()` only fits.

1. Three seeds on `gmn_small` and `baseline_big` (v4) for error bars on the main claim.
2. Test-set evaluation on CASF-2016.
3. The regularization probe above.

## Schedule note

`decay_power` 1 moved the best epochs from 23-75% of the budget (`capacity_depth`) to
47-87%, as intended. No run has its best past 90%, so 100 epochs were enough -
`gmn_v4_small_L1` and `gmn_v6_small_L1` at 86 are the closest to the limit.
