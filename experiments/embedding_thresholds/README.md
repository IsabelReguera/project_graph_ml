# Embedding and threshold analysis

Self-contained experiment: everything it needs and everything it produces lives
in this folder, except the data (`data/processed/`) and the package (`src/gmnbind`).

Two questions:

1. **Thresholds** - what changes in the graphs between `v2` (protein 8.0 A,
   ligand 5.0 A) and `v3_smaller_thresholds` (6.5 A, 3.5 A). The two versions
   hold exactly the same 9,561 complexes, so every comparison is paired.
2. **Encoders** - how `tokenizer`, `dense` and `encoder` represent nodes, before
   and after message passing, on both data versions and on both models.

## Files

```
config.yaml        the only config: hyperparameters shared by all the runs
run_training.py    trains the 12-run grid, resume-safe
00_runs.ipynb      training curves run by run (dropdown) and all runs together
01_complexes.ipynb v2 vs v3: graph statistics, drawings and contact maps
02_embeddings.ipynb the three encoders: similarity maps, differences, curves
03_attention.ipynb  cross-graph attention of the gmn runs: heatmaps, 3D links,
                    selectivity and whether it lands on the binding site
extraction.py      embedding extraction and similarity maps used by notebook 02
runs.csv           one row per finished run: configuration + best-epoch metrics
logs/<name>/version_0/
    metrics.csv    per-epoch metrics
    hparams.yaml   the exact hyperparameters of that run
    best.ckpt      weights of the best epoch (local only, see .gitignore)
cache/             derived artifacts, small and tracked: per-complex statistics
                   and extracted embeddings, so the figures can be rebuilt
                   without the checkpoints and without re-reading the .pt files
figures/           exported PNGs
```

## The grid

12 runs, `{gmn, baseline} x {v2, v3} x {tokenizer, dense, encoder}`, one run
each, named `<model>_<version>_<encoder>`.

```bash
python experiments/embedding_thresholds/run_training.py --list   # show the grid
python experiments/embedding_thresholds/run_training.py          # train what is missing
```

`runs.csv` is rewritten after every run, and a relaunch skips what is already in
there, so an interrupted grid costs only the run in flight. To change a
hyperparameter, edit `config.yaml`, delete `runs.csv` and redo the whole grid:
runs trained with different settings are not comparable, which is the only thing
this experiment is about.

Only four keys change between runs (`data.processed_dir`, `model.model_type`,
`model.embedding_type`, `model.experiment_name`); `run_training.py` patches them
in memory, so there is a single config file and no duplication.

With one run per configuration there are no error bars: `runs.csv` is a
descriptive table, not a significance test. What makes it informative is that
the same comparison is repeated across 6 paired settings instead of being
measured once.

## Notes

- `num_layers = 1`, as in the reference architecture. The "after the model"
  extraction point of part 2 is therefore a single message-passing step: it
  shows the encoder plus a local aggregation, not deep propagation.
- `embedding_type: "encoder"` places its radial basis over the distance range of
  the version it is trained on (v2: 3.5-8.0 A and 1.0-5.0 A; v3: 3.5-6.5 and
  1.0-3.5). This is read from each version's `meta.json` by `build_model`, and is
  a deliberate difference, not an inconsistency.
- The example molecules of part 2 are picked from the **test** split, so the maps
  show how the architecture represents an unseen complex rather than how well it
  memorized a training one.
- Checkpoints are not tracked by git: 12 x ~800 KB that would be kept forever at
  every retrain. `cache/` holds what the figures actually need.
