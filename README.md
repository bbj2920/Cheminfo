# Cheminfo — Catalyst Structure–Property ML Pipeline

Predict experimental catalyst properties (Mw, Mn, comonomer affinity) from DFT-optimised 3D
structures, and propose new catalyst candidates via inverse design.

## Methods compared

| Model | Description |
|---|---|
| `rf` | Random Forest on SOAP descriptors |
| `xgboost` | XGBoost on SOAP descriptors |
| `schnet` | SchNet (3D GNN, distance-based) |
| `dimenet` | DimeNet++ (3D GNN + angular); custom pure-PyTorch, no `torch-cluster` needed |
| `cgcnn` | Crystal Graph CNN |
| `mpnn` | Directed MPNN (D-MPNN) |
| VAE | Graph VAE + Bayesian Optimisation for inverse design |

---

## Installation

### 1. Create and activate a conda environment

```bash
conda create -n cheminfo python=3.10
conda activate cheminfo
```

### 2. Install PyTorch

Choose the command that matches your hardware.

**CUDA 11.8**
```bash
pip install torch --index-url https://download.pytorch.org/whl/cu118
```

**CUDA 12.1**
```bash
pip install torch --index-url https://download.pytorch.org/whl/cu121
```

**CPU only**
```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

### 3. Install PyTorch Geometric (PyG)

`torch-geometric` itself is on PyPI and requires no C++ extensions:

```bash
pip install torch-geometric
```

> **Note:** `torch-scatter`, `torch-sparse`, and `torch-cluster` are **not required**
> by any model in this codebase. DimeNet++ uses a custom pure-PyTorch implementation
> that precomputes triplet indices with NumPy at graph-build time — no C++ extensions needed.
> This makes the pipeline fully compatible with isolated cluster environments that only
> allow standard PyPI packages.

### 4. Install remaining dependencies

```bash
pip install -r requirements.txt
```

### 5. Optional packages

| Package | Required for |
|---|---|
| `xgboost` | XGBoost model |
| `shap` | SOAP feature importance (RF / XGBoost) |
| `optuna` | Hyperparameter optimisation (`scripts/hpo.py`) |
| `botorch gpytorch` | Inverse design (Bayesian optimisation) |
| `umap-learn` | Latent space UMAP visualisation (VAE) |

```bash
pip install xgboost shap optuna botorch gpytorch umap-learn
```

---

## Data layout

```
data/
├── xyz/
│   ├── cat001.xyz     # one file per catalyst, named by catalyst_id
│   ├── cat002.xyz
│   └── ...
└── properties.csv     # columns: catalyst_id, Mw, Mn, comonomer_affinity, [scaffold]
```

`properties.csv` example:
```
catalyst_id,Mw,Mn,comonomer_affinity,scaffold
cat001,150000,72000,0.35,scaffold_A
cat002,210000,105000,0.41,scaffold_A
cat003,98000,49000,0.22,scaffold_B
```

---

## Usage

### Train a single model

```bash
# SchNet, predict Mw with leave-one-out CV
python scripts/train.py --model schnet --target Mw --config configs/schnet.yaml

# Random Forest, predict all targets
python scripts/train.py --model rf --target Mw Mn comonomer_affinity --config configs/rf.yaml

# D-MPNN, scaffold-stratified CV
python scripts/train.py --model mpnn --target Mw --config configs/mpnn.yaml \
    --cv scaffold --scaffold-col scaffold
```

### Benchmark all models

```bash
python scripts/compare.py --targets Mw Mn comonomer_affinity
```

Produces `results/comparison/comparison_table.csv` and bar-chart plots.

### Train the VAE (inverse design)

```bash
python scripts/train_vae.py --config configs/vae.yaml --targets Mw Mn comonomer_affinity
```

### Inverse design: propose new catalysts

```bash
python scripts/inverse_design.py \
    --Mw 200000 \
    --comonomer_affinity 0.4 \
    --n-candidates 10
```

Output: `results/inverse_design/candidates.json` with atom compositions and predicted properties.

### Hyperparameter optimisation

`scripts/hpo.py` uses [Optuna](https://optuna.readthedocs.io/) (TPE sampler + median pruner)
to search the hyperparameter space for any supported model. GNN trials report fold-level
RMSE so unpromising trials are pruned early. RF/XGBoost trials co-optimise SOAP descriptor
parameters alongside model parameters, with an internal cache to avoid redundant descriptor
recomputation.

```bash
# Optimise SchNet for Mw (50 trials, 5-fold CV)
python scripts/hpo.py --model schnet --target Mw --config configs/schnet.yaml --n-trials 50

# Optimise DimeNet++ for Mw + Mn, resumable across interruptions
python scripts/hpo.py --model dimenet --target Mw Mn --config configs/dimenet.yaml \
    --n-trials 60 --storage sqlite:///hpo.db --study-name dimenet_hpo

# Optimise Random Forest (searches SOAP params too)
python scripts/hpo.py --model rf --target Mw Mn comonomer_affinity \
    --config configs/baseline.yaml --n-trials 80

# Train with the best config (written automatically after HPO)
python scripts/train.py --model schnet --target Mw --config configs/schnet_best.yaml
```

HPO outputs:

| File | Description |
|---|---|
| `results/<model>/hpo/best_params.json` | Flat dict of best hyperparameter values |
| `configs/<model>_best.yaml` | Fully-resolved config ready for `train.py` |
| `results/<model>/hpo/optimization_history.png` | Trial-by-trial objective value |
| `results/<model>/hpo/param_importance.png` | fANOVA hyperparameter importance |

### HPC cluster (SLURM)

```bash
# Single model
sbatch slurm/train_job.sh schnet "Mw Mn" configs/schnet.yaml

# All models in parallel
sbatch slurm/array_job.sh
```

---

## Output structure

```
results/
├── schnet/Mw/
│   ├── metrics.json          # R², RMSE, MAE per target
│   ├── parity_Mw.png         # predicted vs actual
│   ├── y_true.npy
│   └── y_pred.npy
├── schnet/hpo/               # written by scripts/hpo.py
│   ├── best_params.json
│   ├── optimization_history.png
│   └── param_importance.png
├── comparison/
│   ├── comparison_table.csv  # all models × all targets
│   └── comparison_R2.png
└── vae/
    ├── vae_checkpoint.pt
    ├── latent_vectors.npy
    └── umap/

configs/
└── schnet_best.yaml          # best config written after HPO
```

---

## CV modes

| Flag | When to use |
|---|---|
| `--cv loocv` | Default. Recommended for N ≤ 200 |
| `--cv kfold --k 5` | Faster alternative to LOOCV |
| `--cv scaffold --scaffold-col scaffold` | Tests generalisation to unseen scaffold families |

---

## Inverse design caveats

- Candidates are atom-type **compositions**, not DFT-ready xyz files.
- After selecting a candidate, you must construct a 3D geometry (Avogadro, GaussView, etc.)
  and run DFT optimisation before experimental synthesis.
- With N ≤ 200, the VAE latent space is coarse. Treat outputs as hypotheses, not predictions.
