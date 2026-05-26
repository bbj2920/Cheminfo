# Cheminfo — Catalyst Structure–Property ML Pipeline

Predict experimental catalyst properties (Mw, Mn, comonomer affinity) from DFT-optimised 3D
structures, and propose new catalyst candidates via inverse design.

## Methods compared

| Model | Description |
|---|---|
| `rf` | Random Forest on SOAP descriptors |
| `xgboost` | XGBoost on SOAP descriptors |
| `schnet` | SchNet (3D GNN, distance-based) |
| `dimenet` | DimeNet++ (3D GNN + angular) |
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

PyG's C++ extensions (`torch-scatter`, `torch-sparse`, `torch-cluster`) are normally
served from the PyG wheel server. If you cannot access it, choose one of the two
alternatives below.

#### Option A — conda (recommended if PyG wheel server is blocked)

```bash
conda install pyg pytorch-scatter pytorch-sparse pytorch-cluster -c pyg
```

#### Option B — pip, no C++ extensions (skip DimeNet++)

All models except DimeNet++ run without any C++ extensions. `torch-geometric` itself
is available on PyPI:

```bash
pip install torch-geometric
```

> **Note:** `torch-scatter` and `torch-sparse` are not used anywhere in this
> codebase. `torch-cluster` is only required by DimeNet++. If you do not need
> DimeNet++, this option covers everything else.

#### Option C — build from source (fully offline)

Requires a C++ compiler and a CUDA toolkit version that matches your PyTorch install.

```bash
pip install torch-cluster --no-build-isolation
```

### 4. Install remaining dependencies

```bash
pip install -r requirements.txt
```

### 5. Optional packages

| Package | Required for |
|---|---|
| `xgboost` | XGBoost model |
| `shap` | SOAP feature importance (RF / XGBoost) |
| `botorch gpytorch` | Inverse design (Bayesian optimisation) |
| `umap-learn` | Latent space UMAP visualisation (VAE) |

```bash
pip install xgboost shap botorch gpytorch umap-learn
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
├── comparison/
│   ├── comparison_table.csv  # all models × all targets
│   └── comparison_R2.png
└── vae/
    ├── vae_checkpoint.pt
    ├── latent_vectors.npy
    └── umap/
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
