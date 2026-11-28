# Cheminfo — Catalyst Structure–Property ML Pipeline

Predict experimental catalyst properties (Mw, Mn, comonomer affinity / incorporation, ΔΔG‡)
from DFT-optimised 3D structures — or from a plain table of descriptors — and propose new
catalyst candidates via enumeration screening or VAE inverse design.

![Pipeline overview](doc/pipeline_overview.png)

A full reference for every YAML option is in [`doc/config_manual.html`](doc/config_manual.html).

---

## Which path should I use?

Dataset size decides the method. From-scratch GNN training needs N ≳ 1000 structures;
below that, a descriptor + small-data model almost always wins.

| Dataset size | Recommended path | Entry point |
|---|---|---|
| **N ≤ 200** | Descriptors (metal-centred SOAP / frozen MACE / tabular columns) + **GPR** or **TabPFN**, repeated k-fold CV | `scripts/run.py configs/gpr.yaml` |
| No structures at all | TabPFN / GPR on CSV columns only | `scripts/run.py configs/tabpfn_tabular.yaml` |
| 200 < N ≤ 1000 | GNN with k-fold CV, or GNN embeddings + TabPFN | `scripts/train.py --split cv --cv kfold` |
| N > 500 | GNN with a holdout split; optional TabPFN stacking | `scripts/train.py --split holdout` |

---

## Models

| Model | Type | Description |
|---|---|---|
| `gpr` | descriptor | Matérn Gaussian Process; native calibrated uncertainty — usually best for N ≤ 200 |
| `tabpfn` | descriptor | In-context tabular transformer (no training loop) |
| `rf` | descriptor | Random Forest |
| `xgboost` | descriptor | XGBoost |
| `schnet` | 3D GNN | SchNet (distance-based) |
| `dimenet` | 3D GNN | DimeNet++ (distance + angle) |
| `spherenet` | 3D GNN | SphereNet (distance + angle + dihedral torsion via explicit quads) |
| `comenet` | 3D GNN | CoMENet (distance + angle + twist angle per triplet via local frame) |
| `cgcnn` | GNN | Crystal Graph CNN |
| `mpnn` | GNN | Directed MPNN (D-MPNN) |
| GNN + TabPFN | hybrid | GNN embeddings → TabPFN, two-stage or end-to-end (SPSA meta-learning) |
| VAE | generative | Graph VAE + Bayesian optimisation for inverse design |

All GNNs are custom implementations that read pre-built `edge_index` / triplet / quad
indices from the dataset — **no `torch-cluster`, `torch-scatter` or `torch-sparse` needed**.

---

## Installation

### 1. Create and activate a conda environment

```bash
conda create -n cheminfo python=3.10
conda activate cheminfo
```

### 2. Install PyTorch (pick your hardware)

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu118   # CUDA 11.8
pip install torch --index-url https://download.pytorch.org/whl/cu121   # CUDA 12.1
pip install torch --index-url https://download.pytorch.org/whl/cpu     # CPU only
```

### 3. Install PyTorch Geometric

```bash
pip install torch-geometric
```

> PyG publishes no prebuilt `torch-cluster` wheel for recent torch versions, so installing
> it means a source build — skip it, nothing here uses it. This keeps the pipeline usable on
> isolated clusters that only allow standard PyPI packages.

### 4. Install remaining dependencies

```bash
pip install -r requirements.txt
```

### 5. Optional packages

| Package | Required for |
|---|---|
| `mace-torch` | `data.descriptor: pretrained` and `scripts/generate_mace_features.py` |
| `molsimplify openbabel pymatgen` (conda-forge) | Enumeration screening (`scripts/screen_library.py`) |
| `pdfplumber` | Parsing SI tables (`scripts/parse_dataset.py`, `scripts/parse_papers.py`) |
| `rdkit` | Building literature structures (`scripts/build_literature_xyz.py`) |

```bash
pip install mace-torch pdfplumber rdkit
conda install -c conda-forge molsimplify openbabel pymatgen
```

`tabpfn` is pinned to `<6.0` in `requirements.txt` (v6+ requires a paid account).

### 6. Smoke test

```bash
python scripts/test_pipeline.py                      # all models, minimal 2-fold CV
python scripts/test_pipeline.py --models rf xgboost  # baselines only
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

Missing target values (NaN) are fine: GNN losses and baselines ignore them per target.
With `data.descriptor: tabular` no `xyz/` directory is needed at all.

---

## Data sources

The experimental and computed data in `data/literature/` come from published work. All
credit for these measurements and calculations goes to the original authors. If you use these
data, cite the original papers below.

| File | Content | Source |
|---|---|---|
| `SI1_S5.csv` | 40 Spaleck-type ansa-zirconocenes (M1–M40): rE, ΔΔG‡(EH–EE), %V<sub>Bur</sub> QSAR descriptors | Ehm *et al.* 2020, SI Table S5 [1] |
| `SI2_S4-S8_combined.csv` | C1-symmetric (2-indenyl)(1-indenyl) zirconocenes: geometric, NBO orbital, %V<sub>Bur</sub> and charge descriptors | Uborsky *et al.* 2020, SI Tables S4–S8 [2] |
| `cgc_hte_properties.csv`, `xyz/CGC_HTE_*.xyz` | Permethylindenyl CGC Ti catalysts: activity, Mw, Đ, 1-hexene mol% from high-throughput screening | Williams *et al.* 2021 [3] |
| `cgc_heteroatom_properties.csv`, `xyz/CGC_HA_*.xyz` | Heteroatom-substituted CGC Ti catalysts: Mw | Du *et al.* 2024 [4] |
| `zirconocene_copolymerization.csv` | Zirconocenes: TOF and copolymerisation ratio | Kim *et al.* 2025 [5] |

`scripts/parse_papers.py` reads Mw, xH and reactivity ratios from the SIs of [1] and [2].
`scripts/parse_dataset.py` splits the multi-structure XYZ from the ESI of [6] and reads ΔΔG‡ from
its SI tables.

> The `CGC_*.xyz` files are **not** published geometries. `scripts/build_literature_xyz.py` built
> them from the reported ligand structures with RDKit embedding plus Ti placement. They are pre-DFT
> approximations and must be optimised before use.

**References**

1. C. Ehm, A. Vittoria, G. P. Goryunov, V. V. Izmer, D. S. Kononovich, O. V. Samsonov,
   P. H. M. Budzelaar, A. Z. Voskoboynikov, V. Busico, D. V. Uborsky, R. Cipullo,
   "On the limits of tuning comonomer affinity of 'Spaleck-type' ansa-zirconocenes in
   ethene/1-hexene copolymerization: a high-throughput experimentation/QSAR approach",
   *Dalton Trans.* **2020**, 49 (29), 10162–10172. [doi:10.1039/D0DT01967D](https://doi.org/10.1039/D0DT01967D)
2. D. V. Uborsky *et al.*, "C1-Symmetric Si-bridged (2-indenyl)(1-indenyl) ansa-metallocenes as
   efficient ethene/1-hexene copolymerization catalysts", *Dalton Trans.* **2020**, 49 (9),
   3015–3025. [doi:10.1039/C9DT04896K](https://doi.org/10.1039/C9DT04896K)
3. T. J. Williams, J. V. Lamb, J.-C. Buffet, T. Khamnaen, D. O'Hare, "Synthesis of ultra-high
   molecular weight poly(ethylene)-co-(1-hexene) copolymers through high-throughput catalyst
   screening", *RSC Adv.* **2021**, 11 (10), 5644–5650.
   [doi:10.1039/D1RA00446H](https://doi.org/10.1039/D1RA00446H) (PMC8694734)
4. X. Du, C. Ren, X. Hong, J. Wang, Y. Yang, Z. Liao, "Theoretical Study on the High Polymer
   Molecular Weight of Heteroatom-Substituted Constrained Geometry Catalyst", *Polymers* **2024**,
   16 (23), 3251. [doi:10.3390/polym16233251](https://doi.org/10.3390/polym16233251) (PMC11644101)
5. Y. Kim *et al.*, "Machine-Learning-Based Design of Metallocene Catalysts for Controlled Olefin
   Copolymerization", *Chem. Eur. J.* **2025**, 31 (32), e202500316.
   [doi:10.1002/chem.202500316](https://doi.org/10.1002/chem.202500316) (PMC12144874)
6. Z. Chen *et al.*, "The structure–property relationship of metallocene-based ethylene
   oligomerization catalysts using DFT and graph neural networks", *Dalton Trans.* **2025**,
   54 (10), 4069–4081. [doi:10.1039/D4DT03065F](https://doi.org/10.1039/D4DT03065F)

---

## Quick start — `scripts/run.py` (config-driven)

`run.py` does model + splitting + target scaling + uncertainty from one YAML file, for both
descriptor models and GNNs:

```bash
python scripts/run.py configs/gpr.yaml             # GPR on metal-centred SOAP (+ features)
python scripts/run.py configs/tabpfn.yaml          # TabPFN on the descriptor table
python scripts/run.py configs/tabpfn_tabular.yaml  # TabPFN on CSV columns only, no structures
python scripts/run.py configs/schnet.yaml          # a GNN, with log target scaling if needed
```

### Key config options

```yaml
model:
  name: gpr              # gpr | tabpfn | rf | xgboost | schnet | dimenet | ...
  pca_components: 32     # reduce wide descriptors, fit per fold (no leakage)

data:
  descriptor: soap       # soap | pretrained (frozen MACE) | tabular (CSV columns only)
  features:              # extra CSV columns appended to the descriptor / GNN embedding
    - temperature_K
    - pressure_bar

split:
  mode: repeated_kfold   # loocv | kfold | repeated_kfold | scaffold
  k: 5
  n_repeats: 5           # predictions pooled across repeats (mean per sample)

scaling:
  targets: log-standard  # standard | minmax | log | log-standard | none
                         # log-standard recommended for Mw/Mn

soap:
  center: metal          # all | metal — average SOAP over metal atoms only

uncertainty:
  method: native         # native (GPR/TabPFN) | mc_dropout | ensemble (GNN) | none
```

### Descriptors

- **`soap`** — SOAP via `dscribe`. `soap.center: metal` keeps the catalytic centre from being
  averaged away over the whole ligand.
- **`pretrained`** — frozen MACE encoder embedding (`src/data/pretrained_embed.py`); a
  QM-free stand-in for electronic descriptors. Needs `mace-torch`.
- **`tabular`** — the `data.features` columns *are* the model input. Numeric columns are used
  as-is (NaN → column mean); non-numeric columns are one-hot encoded.

### Honest metrics

Each run writes to a timestamped directory `<output.dir>/<YYYY-MM-DD_HHMMSS>/`:

| File | Content |
|---|---|
| `metrics.json` | R², RMSE, MAE with **bootstrap 95% CIs**, per-repeat R² spread, calibration metrics, and a **`dummy_baseline`** (train-fold-mean predictor) |
| `parity_{target}.png` | Out-of-fold parity plot with uncertainty error bars |
| `calibration_{target}.png` | Coverage curve + miscalibration |
| `y_true.npy`, `y_pred.npy`, `y_std.npy` | Out-of-fold values `[N, T]` |
| `config.yaml`, `run_meta.json` | Exact config snapshot + featurisation version |
| `fold{i}_checkpoint.pt`, `scaler.json`, `global_feat_scaler.json` | GNN runs: what `predict.py` needs |

A model that does not beat `dummy_baseline` learned nothing. Fewer than 30 out-of-fold points
triggers a warning — CIs at that size are wide.

---

## GNN training — `scripts/train.py`

```bash
# Leave-one-out CV (default; recommended for N ≤ 200) → fold*_checkpoint.pt ensemble
python scripts/train.py --model schnet --target Mw --config configs/schnet.yaml

# k-fold CV (200 < N ≤ 1000)
python scripts/train.py --model dimenet --target Mw Mn --config configs/dimenet.yaml \
    --split cv --cv kfold --k 5

# Scaffold-stratified CV (generalisation to unseen scaffold families)
python scripts/train.py --model mpnn --target Mw --config configs/mpnn.yaml \
    --split cv --cv scaffold --scaffold-col scaffold

# Holdout (N > 500): 80% train / 10% val (early stopping) / 10% test → best_checkpoint.pt
python scripts/train.py --model schnet --target Mw --config configs/schnet.yaml \
    --split holdout --val-frac 0.1 --test-frac 0.1

# Descriptor baselines work here too
python scripts/train.py --model rf --target Mw Mn comonomer_affinity --config configs/rf.yaml
```

Output goes to `results/<model>/<targets>/` unless `--output-dir` is given.

| Flag | When to use |
|---|---|
| `--split cv --cv loocv` | Default. N ≤ 200 |
| `--split cv --cv kfold --k 5` | Faster; 200 < N ≤ 1000 |
| `--split cv --cv scaffold --scaffold-col scaffold` | Tests generalisation to unseen scaffolds |
| `--split holdout` | N > 500; single model, honest test-set score |

> **Log targets:** `train.py` and `hpo.py` scale targets with a linear tensor op and **reject**
> `log` / `log-standard`. For log-scaled Mw/Mn on a GNN, run the config through `scripts/run.py`.

> **Featurisation cache:** graphs are cached in `processed_graphs/` next to the properties CSV, keyed by
> (cutoff, n_gaussians, targets). Delete that directory after changing featurisation
> parameters. `data.n_gaussians` (not the model section) sets the edge-feature width.

### Adding reaction conditions or computed properties as features

List any CSV columns under `data.features`. For GNNs they are z-scored and concatenated to the
pooled graph embedding just before the output head (mid-fusion); for descriptor models they
are appended to the descriptor matrix. Scaling statistics are fitted on the **training fold
only** and saved to `global_feat_scaler.json`, so inference uses identical scaling.

```yaml
data:
  features:              # omit or [] for structure only
    - temperature_K
    - pressure_bar
    - reaction_time_h    # or HOMO, LUMO, binding_energy, mace_000 … mace_031, ...
```

### Frozen-MACE fingerprints as feature columns

```bash
# Fit on the training structures → writes mace_000 … mace_031 columns
python scripts/generate_mace_features.py \
    --xyz-dir data/xyz --properties data/properties.csv \
    --output data/properties_mace.csv --model mace_mp --pool mean+metal --pca 32

# New structures: reuse the saved transform for identical featurisation
python scripts/generate_mace_features.py --xyz-dir data/new_xyz \
    --output data/new_mace.csv --transform data/properties_mace_mace_transform.joblib
```

List the `mace_*` columns in `data.features` to fuse a MACE fingerprint into a trainable GNN,
or feed them to the descriptor models.

---

## GNN + TabPFN (N > 200)

**Two-stage stacking** — train a GNN normally, then let TabPFN regress on its embeddings:

```bash
python scripts/train.py --model schnet --target Mw --config configs/schnet.yaml \
    --split holdout --val-frac 0.1 --test-frac 0.1
python scripts/gnn_tabpfn.py --config configs/schnet.yaml \
    --results-dir results/schnet/Mw --output-dir results/gnn_tabpfn/Mw \
    --extra-features temperature_K pressure_bar      # optional
```

**End-to-end meta-learning** — the GNN encoder is trained directly for TabPFN in-context
regression. TabPFN's MSE on a query split is back-propagated to the encoder via an SPSA
gradient estimate (2·K TabPFN calls per target per step):

```bash
python scripts/train_gnn_tabpfn.py --model schnet --target Mw xH --config configs/schnet.yaml
python scripts/train_gnn_tabpfn.py --model schnet --target Mw --config configs/schnet.yaml \
    --n-spsa 16 --meta-query-frac 0.25    # more directions → less gradient noise, more calls
```

It aborts when N < 200 unless `--force`; it cannot work at that scale. Its checkpoint is
drop-in compatible with `gnn_tabpfn.py`.

**Inference on new structures** with either checkpoint:

```bash
python scripts/predict_tabpfn.py --config configs/schnet.yaml \
    --results-dir results/schnet/Mw --new-xyz-dir data/new_xyz \
    [--new-labels data/new_properties.csv] [--include-val]
```

---

## Prediction on new structures — `scripts/predict.py`

Applies a run's saved fold checkpoints (as an ensemble) or `best_checkpoint.pt` to a separate
set of `.xyz` files. Pass the run's own `config.yaml` snapshot for an exact featurisation match.

```bash
python scripts/predict.py \
    --model-config results/schnet/2026-06-17_150958/config.yaml \
    --results-dir  results/schnet/2026-06-17_150958 \
    --xyz-dir      data/test_xyz \
    --output-dir   results/predict \
    --labels       data/test_properties.csv     # optional → metrics.json + parity plots
```

---

## Benchmark all models

```bash
python scripts/compare.py --targets Mw Mn comonomer_affinity
python scripts/compare.py --targets Mw --cv kfold --k 5 --models rf schnet --skip-existing
```

Produces `results/comparison/comparison_table.csv` and bar-chart plots. Covers `rf`,
`xgboost`, `schnet`, `dimenet`, `cgcnn`, `mpnn`; run `gpr` / `tabpfn` via `run.py`.

---

## Hyperparameter optimisation

`scripts/hpo.py` uses [Optuna](https://optuna.readthedocs.io/) (TPE sampler + median pruner).
The config is the source of truth: `model.name` and `data.targets` are read from it, as in
`run.py`. GNN trials report fold-level RMSE so bad trials are pruned early. Descriptor-model
trials tune the SOAP parameters jointly with the model and honour `scaling.targets`
(log-standard included).

```bash
python scripts/hpo.py --config configs/gpr.yaml    --n-trials 50
python scripts/hpo.py --config configs/tabpfn.yaml --n-trials 30
python scripts/hpo.py --config configs/schnet.yaml --n-trials 50
python scripts/hpo.py --config configs/rf.yaml --target Mw Mn --cv-folds 5   # override targets

# Resumable across interruptions
python scripts/hpo.py --model schnet --target Mw --n-trials 100 \
    --storage sqlite:///results/schnet/hpo/study.db

# Train with the best config (written automatically after HPO)
python scripts/train.py --model schnet --target Mw --config configs/schnet_best.yaml
```

| Output | Description |
|---|---|
| `results/<model>/hpo/best_params.json` | Best hyperparameter values |
| `configs/<model>_best.yaml` | Fully-resolved config ready for training |
| `results/<model>/hpo/optimization_history.png` | Trial-by-trial objective |
| `results/<model>/hpo/param_importance.png` | fANOVA hyperparameter importance |

### GNN + TabPFN end-to-end HPO

`scripts/hpo_gnn_tabpfn.py` tunes `train_gnn_tabpfn.py`: GNN architecture + `lr` /
`weight_decay`, plus `meta_query_frac`, `n_spsa` and `spsa_eps`. Each trial is one full holdout
training scored by its **best validation loss** — the test split is never used for tuning.

```bash
python scripts/hpo_gnn_tabpfn.py --model schnet --target Mw Mn \
    --hpo-epochs 60 --n-trials 40 \
    --storage sqlite:///results/schnet_tabpfn_e2e/hpo/study.db

# Then train at the full epoch budget with the printed TabPFN flags; point model.config in
# configs/gnn_tabpfn.yaml at configs/<model>_tabpfn_best.yaml
python scripts/train_gnn_tabpfn.py --model schnet --target Mw \
    --config configs/gnn_tabpfn.yaml \
    --meta-query-frac 0.3 --n-spsa 8 --spsa-eps 0.01
```

---

## Diagnosing a poor result

| Script | Use when |
|---|---|
| `scripts/diagnose.py --config configs/dimenet.yaml [--cutoff 6.0]` | Low CV R² on a GNN. Checks triplet starvation (angular models), target skew / outliers, and train-vs-CV gap — without training |
| `scripts/diagnose_flatline.py results/xgboost/<run_id> --target xH` | Flat parity line: model ≈ dummy? near-duplicate rows? repeat pooling? |
| `scripts/diagnose_flat.py configs/xgboost.yaml --target xH` | Full hypothesis test for a flat line: row collisions, pipeline damage, feature dilution in SOAP, shuffle-null, target pathology |
| `scripts/diagnose_descriptor.py configs/xgboost.yaml` | Model can't fit its own training data: are descriptor rows distinguishable after scaling / PCA? |

---

## Inverse design

### Enumeration screening (recommended)

`scripts/screen_library.py` enumerates candidates from `configs/design_space.yaml`, builds each
as a real 3D organometallic structure with molSimplify, scores it with a trained forward model,
and ranks by distance to the requested properties. Every candidate is a valid structure built
from real building blocks — no decoder hallucination.

```bash
python scripts/screen_library.py \
    --design-space configs/design_space.yaml \
    --model-config configs/schnet.yaml \
    --results-dir  results/schnet/2026-06-17_150958 \
    --properties   data/properties.csv \
    --target Mw=200000 --target comonomer_affinity=0.4 \
    --top-k 10 --output-dir results/screen        # add --limit N while testing
```

### Graph VAE + Bayesian optimisation

```bash
# Train (targets from data.targets in the config; --targets overrides)
python scripts/train_vae.py --config configs/vae.yaml

# Propose candidates
python scripts/inverse_design.py \
    --vae-config configs/vae.yaml \
    --target Mw=200000 --target comonomer_affinity=0.4 \
    --n-candidates 10
```

Output: `results/inverse_design/candidates.json` with atom compositions and predicted properties.

**Element restriction.** `train_vae.py` records the training element set to
`results/vae/allowed_elements.json`, and `inverse_design.py` restricts decoded compositions to
it by default. Override with `--allowed-elements C H O Ti`, or disable with
`--allow-all-elements`. Resolution order: `--allow-all-elements` > `--allowed-elements` >
`allowed_elements.json` > unrestricted.

**Starting structures.** `candidates.json` holds only an elemental *composition* — no bonds, no
geometry. `scripts/build_structures.py` writes a Hill formula, a placeholder `.xyz` (atoms on a
loose grid) and a `summary.csv`:

```bash
python scripts/build_structures.py \
    --candidates results/inverse_design/candidates.json \
    --output-dir results/inverse_design/structures --spacing 2.0
```

**Caveats:**
- The `.xyz` files are placeholders, not physical geometries. Set the connectivity in
  Avogadro / GaussView and run a DFT optimisation before use (the VAE edge head is untrained).
- With N ≤ 200 the latent space is coarse. Treat outputs as hypotheses, not predictions.

---

## Dataset-building utilities

| Script | Purpose |
|---|---|
| `scripts/parse_dataset.py` | Split a multi-structure XYZ into per-compound files and extract ΔΔG from SI tables |
| `scripts/parse_papers.py` | Parse Mw / 1-hexene incorporation / reactivity ratios from the Ehm 2020 and Uborsky 2020 SIs |
| `scripts/build_literature_xyz.py` | Approximate xyz structures for literature CGC Ti catalysts (RDKit + Ti placement; pre-DFT) |
| `scripts/plot_pipeline.py` | Regenerate the pipeline overview figure |
| `scripts/merge_files.py` | Merge the project's text files into one file, or restore them |

---

## HPC cluster (SLURM)

```bash
sbatch slurm/train_job.sh schnet "Mw Mn" configs/schnet.yaml   # single model
sbatch slurm/array_job.sh                                       # all models in parallel
```
