# Cheminfo — Catalyst Structure–Property ML Pipeline

Predict experimental catalyst properties (Mw, Mn, comonomer affinity) from DFT-optimised 3D
structures, and propose new catalyst candidates via inverse design.

## Methods compared

| Model | Description |
|---|---|
| `rf` | Random Forest on SOAP descriptors |
| `xgboost` | XGBoost on SOAP descriptors |
| `schnet` | SchNet (3D GNN, distance-based) |
| `dimenet` | DimeNet++ (3D GNN, distance + angle); custom pure-PyTorch, no `torch-cluster` needed |
| `cgcnn` | Crystal Graph CNN |
| `mpnn` | Directed MPNN (D-MPNN) |
| `spherenet` | SphereNet (distance + angle + dihedral torsion via explicit quads); custom pure-PyTorch |
| `comenet` | CoMENet (distance + angle + twist angle per triplet via local frame); custom pure-PyTorch |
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
> by any model in this codebase. DimeNet++, SphereNet, and CoMENet all use custom
> pure-PyTorch implementations that precompute triplet/quad/reference indices with NumPy
> at graph-build time — no C++ extensions needed. This makes the pipeline fully compatible
> with isolated cluster environments that only allow standard PyPI packages.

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
└── properties.csv     # columns: catalyst_id, targets, [scaffold], [optional feature columns]
```

`properties.csv` example (with optional reaction-condition feature columns):
```
catalyst_id,Mw,Mn,comonomer_affinity,scaffold,temperature_K,pressure_bar,reaction_time_h
cat001,150000,72000,0.35,scaffold_A,373.0,20.0,8.0
cat002,210000,105000,0.41,scaffold_A,398.0,50.0,12.0
cat003,98000,49000,0.22,scaffold_B,323.0,5.0,2.0
```

Any numeric column in the CSV can be used as an input feature to the GNN (e.g. reaction temperature, pressure, HOMO/LUMO energies, binding energies). Missing values are imputed as the column mean.

---

## Usage

### Add reaction conditions or computed properties as input features

Any numeric column in `properties.csv` can be fused into the GNN as an additional input feature by listing it under `data.features` in the YAML config. The pipeline z-scores the listed columns across the full dataset (no leakage for input features) and concatenates the scaled vector with the graph embedding immediately before the output head (mid-fusion).

```yaml
data:
  xyz_dir: data/xyz
  properties_csv: data/properties.csv
  targets:
    - Mw
  features:              # optional — omit or leave empty to use structure only
    - temperature_K
    - pressure_bar
    - reaction_time_h
    # any other numeric column: HOMO, LUMO, binding_energy, ...
```

When `features` is omitted the model behaves exactly as before. This option is supported by all six GNN models (SchNet, DimeNet++, CGCNN, D-MPNN, SphereNet, CoMENet).

---

### Train a single model

```bash
# SchNet, predict Mw with leave-one-out CV
python scripts/train.py --model schnet --target Mw --config configs/schnet.yaml

# Random Forest, predict all targets
python scripts/train.py --model rf --target Mw Mn comonomer_affinity --config configs/rf.yaml

# D-MPNN, scaffold-stratified CV
python scripts/train.py --model mpnn --target Mw --config configs/mpnn.yaml \
    --cv scaffold --scaffold-col scaffold

# SphereNet (distance + angle + dihedral torsion)
python scripts/train.py --model spherenet --target Mw --config configs/spherenet.yaml

# CoMENet (distance + angle + local-frame twist angle)
python scripts/train.py --model comenet --target Mw --config configs/comenet.yaml
```

### Benchmark all models

```bash
python scripts/compare.py --targets Mw Mn comonomer_affinity
```

Produces `results/comparison/comparison_table.csv` and bar-chart plots.

### Train the VAE (inverse design)

Targets are read from `data.targets` in the config; `--targets` overrides them on the CLI.

```bash
python scripts/train_vae.py --config configs/vae.yaml
# or override the config:
python scripts/train_vae.py --config configs/vae.yaml --targets Mw Mn comonomer_affinity
```

### Inverse design: propose new catalysts

Desired property values are given as repeatable `--target NAME=VALUE` pairs, where each
`NAME` must be one of the model's targets (`data.targets` in the VAE config, or `--targets`).

```bash
python scripts/inverse_design.py \
    --vae-config configs/vae.yaml \
    --target Mw=200000 \
    --target comonomer_affinity=0.4 \
    --n-candidates 10
```

Output: `results/inverse_design/candidates.json` with atom compositions and predicted properties.

**Element restriction.** Out-of-distribution latent vectors can decode into elements the
training data never contained. To prevent this, `train_vae.py` records the training element
set to `results/vae/allowed_elements.json`, and `inverse_design.py` restricts decoded
compositions to those elements by default. Override or disable it:

```bash
# restrict to an explicit set (symbols or atomic numbers)
python scripts/inverse_design.py --vae-config configs/vae.yaml --target Mw=200000 \
    --allowed-elements C H O Ti
# disable restriction entirely (decoder may emit any element)
python scripts/inverse_design.py --vae-config configs/vae.yaml --target Mw=200000 \
    --allow-all-elements
```

Resolution order: `--allow-all-elements` > `--allowed-elements` > `allowed_elements.json` >
unrestricted. VAEs trained before this feature have no `allowed_elements.json`; pass
`--allowed-elements` explicitly or retrain.

### Build starting structures from candidates

`candidates.json` holds only an elemental *composition* per candidate — no bonds, no
geometry — and a composition does not define a unique molecule. `scripts/build_structures.py`
does the reliable part: it converts each candidate into a Hill-notation formula and a rough
`.xyz` (atoms on a loose grid), plus a `summary.csv`.

```bash
python scripts/build_structures.py \
    --candidates results/inverse_design/candidates.json \
    --output-dir results/inverse_design/structures \
    --spacing 2.0
```

The `.xyz` files are **placeholder scaffolds, not physical geometries**: open each in
Avogadro/GaussView, set the correct connectivity, and run a DFT geometry optimisation before
use. (This VAE does not produce trustworthy connectivity — its edge head is untrained — so
geometry generation is intentionally left to the chemist + DFT.)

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

#### GNN + TabPFN end-to-end HPO

`scripts/hpo_gnn_tabpfn.py` tunes the meta-learning pipeline
(`scripts/train_gnn_tabpfn.py`) instead of a standard MSE head. On top of the
GNN architecture + `lr`/`weight_decay` search space (reused from `hpo.py`), it
also searches the TabPFN knobs `meta_query_frac`, `n_spsa`, and `spsa_eps`. Each
trial runs one full holdout training and is scored by its **best validation
loss** (read from that trial's `loss_curves.json`) — the test split is never
used for tuning. There is no fold-level pruning (the trainer is holdout, not CV);
control cost with `--hpo-epochs` and `--n-trials`.

```bash
# Optimise SchNet+TabPFN for Mw (30 trials, 60 epochs/trial)
python scripts/hpo_gnn_tabpfn.py --model schnet --target Mw --n-trials 30

# Multi-target, resumable across interruptions
python scripts/hpo_gnn_tabpfn.py --model schnet --target Mw Mn \
    --hpo-epochs 60 --n-trials 40 \
    --storage sqlite:///results/schnet_tabpfn_e2e/hpo/study.db

# Then train the final model at the full epoch budget with the printed TabPFN
# flags; point model.config in configs/gnn_tabpfn.yaml at configs/<model>_tabpfn_best.yaml
python scripts/train_gnn_tabpfn.py --model schnet --target Mw \
    --config configs/gnn_tabpfn.yaml \
    --meta-query-frac 0.3 --n-spsa 8 --spsa-eps 0.01
```

Outputs mirror `hpo.py` under `results/<model>_tabpfn_e2e/hpo/` plus a
`configs/<model>_tabpfn_best.yaml` holding the best architecture (the TabPFN
knobs stay in `best_params.json` and are passed as CLI flags at train time).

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
