# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Common Commands

```bash
# All-in-one runner: model + splitting + scaling + uncertainty from a single YAML
python scripts/run.py configs/run_template.yaml   # edit the template first
# Outputs: parity_{target}.png, calibration_{target}.png, metrics.json, y_*.npy

# Smoke-test all models (minimal 2-fold CV, uses data/xyz/ and data/properties.csv)
python scripts/test_pipeline.py

# Train a single model with LOOCV (default)
python scripts/train.py --model schnet --target Mw --config configs/schnet.yaml
python scripts/train.py --model rf     --target Mw Mn comonomer_affinity --config configs/baseline.yaml

# Scaffold-stratified CV (tests generalisation to unseen scaffolds)
python scripts/train.py --model mpnn --target Mw --config configs/mpnn.yaml \
    --cv scaffold --scaffold-col scaffold

# Benchmark all models and produce comparison_table.csv
python scripts/compare.py --targets Mw Mn comonomer_affinity

# Train Graph VAE for inverse design
python scripts/train_vae.py --config configs/vae.yaml --targets Mw Mn comonomer_affinity

# Propose new catalyst candidates
python scripts/inverse_design.py --Mw 200000 --comonomer_affinity 0.4 --n-candidates 10

# HPC (SLURM)
sbatch slurm/train_job.sh schnet "Mw Mn" configs/schnet.yaml
sbatch slurm/array_job.sh   # all 6 models in parallel
```

## Dependency Install Order

PyTorch and PyG must be installed before `requirements.txt`:

1. `pip install torch --index-url https://download.pytorch.org/whl/cu118`  (or cpu/cu121)
2. `pip install torch-geometric`
3. `pip install torch-scatter torch-sparse torch-cluster -f https://data.pyg.org/whl/torch-<VER>+cu<CUDA>.html`
4. `pip install -r requirements.txt`

DimeNet++ requires torch-cluster (step 3). All other models run without it.

## Architecture

### Data Flow

```
data/xyz/<id>.xyz  +  data/properties.csv
        │
        ▼
src/data/featurize.py → xyz_to_data()     ← unified PyG Data object
        │
        ▼ (GNN path)                         (Baseline path)
src/data/dataset.py                      src/data/soap_features.py
CatalystGraphDataset                     compute_soap_batch()
(caches to data/processed_graphs/)       ↓
        │                                load_soap_arrays() in dataset.py
        ▼
src/training/trainer.py → train_gnn_cv()    src/models/baseline.py → BaselineModel
        │
        ▼
results/<model>/<target>/
  metrics.json, parity_*.png, y_true.npy, y_pred.npy
```

### Unified PyG Data Object (featurize.py)

Every GNN model consumes the same `Data` object produced by `xyz_to_data()`:
- `z` [N] — atomic numbers (long)
- `pos` [N, 3] — 3D Cartesian positions (Å)
- `x` [N, 14] — hand-crafted atom features: period one-hot (7) + block S/P/D/F one-hot (4) + scaled EN, cov_r, log_mass (3); `ATOM_FEAT_DIM = 14`
- `edge_index` [2, E] — directed edges, both directions, cutoff-based (ASE neighbor_list)
- `edge_attr` [E, n_gaussians] — Gaussian basis expansion of distances
- `rev_idx` [E] — reverse edge indices (used by D-MPNN to subtract the back-message)

### Critical Coupling: `n_gaussians`

`edge_attr` width is determined by the **data config** (`data.n_gaussians` in YAML), not the model section. `build_gnn_model()` in `scripts/train.py` receives `n_gaussians` from the data config and passes it explicitly to the model constructor as `edge_feat_dim`. Never read it from `cfg["model"]`.

### Model Summary

| File | Class | Notes |
|---|---|---|
| `src/models/schnet_model.py` | `SchNetRegressor` | Custom MessagePassing; no torch-cluster needed |
| `src/models/schnet_model.py` | `DimeNetPPRegressor` | Thin PyG wrapper; requires torch-cluster |
| `src/models/cgcnn_model.py` | `CGCNNRegressor` | CGConv layers + global_mean_pool |
| `src/models/mpnn_model.py` | `DMPNNRegressor` | Directed MPNN with edge hidden states |
| `src/models/baseline.py` | `BaselineModel` | RF/XGBoost; one model per target; NaN-safe |
| `src/models/vae.py` | `GraphVAE` | Encoder→(mu,logvar); Decoder→atom-type logits |

### Key Implementation Details

- **torch_scatter not used**: `_scatter_sum()` in `mpnn_model.py` uses `torch.zeros(...).scatter_add_()` instead.
- **torch-cluster not needed for SchNet**: `SchNetRegressor` reads pre-built `edge_index` from the dataset; it does not call `radius_graph`.
- **Lazy torch imports**: `dataset.py` and `featurize.py` import `torch` and `torch_geometric` only inside functions/`__init__`, so `load_soap_arrays()` works without PyTorch installed.
- **NaN-safe multi-task loss**: `masked_mse()` in `trainer.py` ignores NaN targets per-element; baselines handle missing targets per-column.
- **Graph cache**: `CatalystGraphDataset` hashes (cutoff, n_gaussians, targets) and caches to `data/processed_graphs/data_<hash>.pt`. Delete this directory when changing featurisation parameters.
- **D-MPNN reverse exclusion**: `m = agg[src] - h[rev]` (line 89 of `mpnn_model.py`) subtracts the back-message for each directed edge.

### CV Modes (`src/data/split.py`)

- `loocv` — default; recommended for N ≤ 200
- `kfold` — faster; use with `--k`
- `scaffold` — StratifiedKFold on a scaffold label column; requires `--scaffold-col`

### Configs

Each YAML has three sections: `model:`, `data:`, `training:`. The `data.cutoff` and `data.n_gaussians` control graph construction. If you change either, delete `data/processed_graphs/` to force rebuilding.
