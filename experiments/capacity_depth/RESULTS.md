# Results - capacity and depth

**Grid** `{gmn, baseline}` x `{v4, v5, v6}` x `{1, 3} layers` x `{small, big}`, encoder +
GELU, dropout 0.35, `l2_norm` 0.01, 150 epochs, patience 30, `decay_power` 2.
24 runs, 14.35 h. Single seed (47).
`small` = dims [64,32], n_rbf 16. `big` = dims [256,128], n_rbf 32.

**Question** does the model want more width, more depth, and which contact thresholds.

## val_loss by cell

| model | layers | size | v4 | v5 | v6 |
|---|---:|---|---:|---:|---:|
| gmn | 1 | small | 1.8868 | 1.9055 | 1.9172 |
| gmn | 1 | big | **1.7009** | 1.9054 | 2.0017 |
| gmn | 3 | small | 1.8836 | 1.9173 | 1.9203 |
| gmn | 3 | big | 1.8923 | 1.8925 | 2.0281 |
| baseline | 1 | small | 2.0738 | 1.9667 | 1.9390 |
| baseline | 1 | big | 1.7796 | 1.8780 | 1.9788 |
| baseline | 3 | small | 2.1205 | 1.9750 | 2.0029 |
| baseline | 3 | big | 1.9274 | 2.1027 | 2.0746 |

**Winner** `gmn_v4_L1_big` - val_loss 1.7009, MAE 1.0058, Pearson 0.7396,
Spearman 0.7334, CI 0.7718, SD 1.2936. 440,512 parameters, 37.6 min.
Still the best number of the whole project.

## Findings

1. **Thresholds: wider is better.** Mean val_loss v4 1.9081 < v5 1.9429 < v6 1.9828.
   The 8 A / 5 A contacts carry information the narrower graphs do not.
2. **Depth hurts, 10 paired comparisons out of 12**, mean +0.067. On v4 the mean degree is
   ~10, so one hop already covers the neighbourhood and a second only mixes it.
3. **Capacity helps only where there is information.** `big` beats `small` on v4, loses on
   v6 in 4 comparisons out of 4. On a graph that is almost pure topology there is nothing
   for the extra width to encode.
4. **Cross-attention ahead in 10 of 12**, mean -0.081 val_loss - above the 0.005 Pearson
   noise floor only on the v4 cells.
5. **No run completed its schedule.** All 24 stopped exactly `patience` = 31 epochs after
   their best (n_epochs = best_epoch + 31), with the LR still at a third to a half of
   max_lr. The cosine tail was never reached, so `epochs: 150` acted as a schedule
   parameter the runs never spent.
6. **The `big` runs overfit.** Gap (val - train at the best epoch) 0.10-1.69, with
   `val_rise` and `train_fall` both positive. Worst: `gmn_v5_L3_big`, train 0.1998
   against val 1.8925. The `small` runs are flat instead (gap -0.33 to 0.68).
   Note: a negative gap is a dropout artifact, since the train loss is computed with
   dropout on.

## Limits

Single seed, validation only on a random split with protein leakage. CASF-2016 never
evaluated. Dropout and weight decay are fixed across both sizes, so `big` against
`small` conflates capacity with being under-regularized at the larger size.

## Led to

`width_and_depth`: per-level regularization, early stopping off, `decay_power` 1,
width pushed to `xl` and depth re-tested on the sparse version.
