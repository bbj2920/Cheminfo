# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Common Commands

```bash
# All-in-one runner: model + splitting + scaling + uncertainty from a single YAML
python scripts/run.py configs/run_template.yaml   # edit the template first
# Outputs: parity_{target}.png, calibration_{target}.png, metrics.json, y_*.npy

# SMALL DATA (N ≤ 200) — recommended path: descriptors + GPR or TabPFN,
# repeated k-fold CV, log-standard target scaling, bootstrap CIs, dummy baseline
python scripts/run.py configs/gpr.yaml      # GPR on metal-centered SOAP (+ features)
python scripts/run.py configs/tabpfn.yaml   # TabPFN directly on the descriptor table

# Generate MACE embedding feature columns (needs mace-torch). Writes mace_* columns
# into a CSV → list them in data.features to fuse a frozen-MACE fingerprint into a
# trainable GNN (option 2, for larger datasets) or feed the baselines.
python scripts/generate_mace_features.py \
    --xyz-dir data/xyz --properties data/properties.csv \
    --output data/properties_mace.csv --model mace_mp --pool mean+metal --pca 32
# Inference on new structures: reuse the saved transform for identical featurisation
python scripts/generate_mace_features.py --xyz-dir data/new_xyz \
    --output data/new_mace.csv --transform data/properties_mace_mace_transform.joblib

# Smoke-test all models (minimal 2-fold CV, uses data/xyz/ and data/properties.csv)
python scripts/test_pipeline.py

# Train a single model with LOOCV (default, recommended for N ≤ 200)
# Produces fold*_checkpoint.pt files → used as ensemble for inference
python scripts/train.py --model schnet --target Mw --config configs/schnet.yaml
python scripts/train.py --model rf     --target Mw Mn comonomer_affinity --config configs/baseline.yaml

# Holdout split (recommended for N > 500) — produces a SINGLE best_checkpoint.pt
# 80% train / 10% val (early stopping) / 10% test (final R², RMSE)
python scripts/train.py --model schnet --target Mw --config configs/schnet.yaml \
    --split holdout --val-frac 0.1 --test-frac 0.1

# Scaffold-stratified CV (tests generalisation to unseen scaffolds)
python scripts/train.py --model mpnn --target Mw --config configs/mpnn.yaml \
    --split cv --cv scaffold --scaffold-col scaffold

# Benchmark all models and produce comparison_table.csv
python scripts/compare.py --targets Mw Mn comonomer_affinity

# GNN + TabPFN stacking — two-stage (N > 200)
# Step 1: train GNN with holdout split (standard MSE head)
python scripts/train.py --model schnet --target Mw --config configs/schnet.yaml \
    --split holdout --val-frac 0.1 --test-frac 0.1
# Step 2: extract GNN embeddings; TabPFN does in-context regression on test set
python scripts/gnn_tabpfn.py --config configs/schnet.yaml \
    --results-dir results/schnet/Mw --output-dir results/gnn_tabpfn/Mw
# Optional: append tabular features (reaction conditions, DFT descriptors)
python scripts/gnn_tabpfn.py --config configs/schnet.yaml \
    --results-dir results/schnet/Mw --extra-features temperature_K pressure_bar

# GNN + TabPFN end-to-end (N > 200) — trains GNN via meta-learning so the encoder
# is optimised directly for TabPFN in-context regression (not a standard MSE head).
# Gradients flow from TabPFN MSE → SPSA approximation → GNN encoder weights.
python scripts/train_gnn_tabpfn.py \
    --model schnet --target Mw xH --config configs/schnet.yaml
# Tune SPSA budget (more directions → less gradient noise, more TabPFN calls):
python scripts/train_gnn_tabpfn.py \
    --model schnet --target Mw --config configs/schnet.yaml \
    --n-spsa 16 --meta-query-frac 0.25
# The output checkpoint is drop-in compatible with gnn_tabpfn.py for inference.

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
3. (optional) `pip install torch-scatter torch-sparse -f https://data.pyg.org/whl/torch-<VER>+cu<CUDA>.html`
4. `pip install -r requirements.txt`

No model requires torch-cluster: all GNNs (including DimeNet++, SphereNet, CoMENet) are custom
implementations that read pre-built `edge_index` / triplet indices from the dataset instead of
calling `radius_graph`. PyG publishes no prebuilt torch-cluster wheel for recent torch versions,
so installing it means a source build — skip it.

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
src/training/trainer.py → train_gnn_cv()     src/models/baseline.py → BaselineModel
                        → train_gnn_holdout()  (--split holdout)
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
| `src/models/dimenet_model.py` | `DimeNetPPRegressor` | Custom DimeNet++; uses precomputed triplets (`idx_kj`/`idx_ji`) from `featurize.py`; no torch-cluster needed |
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

### Training Modes

**`--split cv`** (default): cross-validation — trains K models, saves `fold*_checkpoint.pt`, inference uses ensemble.
- `loocv` — recommended for N ≤ 200
- `kfold` — faster; use with `--k`; recommended for 200 < N ≤ 1000
- `scaffold` — StratifiedKFold on a scaffold label column; requires `--scaffold-col`

**`--split holdout`**: single train/val/test split — trains 1 model, saves `best_checkpoint.pt` (selected by lowest val loss), inference uses that one file. Recommended for N > 500. `predict.py` auto-detects `best_checkpoint.pt` and skips the ensemble logic.

**`train_gnn_tabpfn.py` (end-to-end meta-learning)**: replaces the standard MSE head with a TabPFN in-context regression objective. Each epoch, train is split into support (context) and query; the GNN encoder is updated to minimize TabPFN's MSE on the query via SPSA gradient estimation (2·K TabPFN calls per target per step). Saves `best_checkpoint.pt` compatible with `gnn_tabpfn.py`. Key difference from two-stage stacking: the GNN embedding is trained directly for TabPFN, not for a surrogate MSE head. SPSA is needed because TabPFN's sklearn API does not expose a differentiable PyTorch interface.

### Configs

Each YAML has three sections: `model:`, `data:`, `training:`. The `data.cutoff` and `data.n_gaussians` control graph construction. If you change either, delete `data/processed_graphs/` to force rebuilding.

### Small-data (N ≤ 200) workflow — scripts/run.py

From-scratch GNN training needs N ≳ 1000; below that, use the descriptor path:

- **Models**: `model.name: gpr` (Matérn GPR, native uncertainty — usually best) or
  `tabpfn` (in-context tabular transformer), alongside `rf` / `xgboost`.
  `model.pca_components: 32` reduces wide descriptors per fold (no leakage).
- **Descriptors** (`run_baseline` path only): `data.descriptor: soap` with
  `soap.center: metal` (SOAP averaged over metal atoms only, `METAL_Z` in
  `soap_features.py`), `data.descriptor: pretrained` (frozen MACE encoder via
  `src/data/pretrained_embed.py`, needs `pip install mace-torch`), or
  `data.descriptor: tabular` (NO structures — the `data.features` CSV columns
  ARE the model input; no `xyz_dir` needed; see `configs/tabpfn_tabular.yaml`;
  non-numeric columns are one-hot encoded).
  `data.features:` columns (reaction conditions, DFT descriptors) are appended
  to the descriptor matrix — and concatenated post-pooling for GNNs, z-scored
  with train-fold statistics persisted to `global_feat_scaler.json` for inference.
- **Splits**: `split.mode: repeated_kfold` with `k` and `n_repeats` (5×5 default);
  predictions are pooled across repeats (mean per sample).
- **Scaling**: `scaling.targets: log-standard` for Mw/Mn (log-distributed).
  `TargetScaler.inverse_transform_std()` requires `y_ref` for log methods.
- **Honest metrics**: `metrics.json` includes bootstrap 95% CIs, per-repeat R²
  spread, and a `dummy_baseline` (train-fold-mean predictor) — a model that
  doesn't beat the dummy learned nothing. n < 30 OOF points triggers a warning.
- `scripts/train_gnn_tabpfn.py` (SPSA end-to-end) aborts when N < 200 unless
  `--force` — it cannot work at that scale.
