"""
Dataset classes for GNN models and SOAP-based baselines.

Two separate interfaces:
  CatalystGraphDataset  — PyG Dataset, requires torch + torch-geometric
                          Used by: SchNet, DimeNet++, CGCNN, D-MPNN
  load_soap_arrays()    — plain numpy, no torch needed
                          Used by: Random Forest, XGBoost

CSV format:
    catalyst_id, Mw, Mn, comonomer_affinity, [scaffold], ...
"""

from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

from .featurize import xyz_to_data, FEATURIZE_VERSION
from .soap_features import compute_soap_batch, _all_species
from ..training.scaler import GlobalFeatScaler


# ---------------------------------------------------------------------------
# SOAP loader — no torch dependency
# ---------------------------------------------------------------------------

def _intersect_ids(xyz_dir: Path, csv_ids: list[str]) -> tuple[list[str], list[str], set[str]]:
    """Return (common_ids, csv_only, xyz_only) for reporting and filtering."""
    xyz_stems = {p.stem for p in xyz_dir.glob("*.xyz")}
    csv_set   = set(csv_ids)
    common    = [cid for cid in csv_ids if cid in xyz_stems]   # preserves CSV order
    csv_only  = [cid for cid in csv_ids if cid not in xyz_stems]
    xyz_only  = xyz_stems - csv_set
    return common, csv_only, xyz_only


def _report_intersection(common: list[str], csv_only: list[str], xyz_only: set[str]) -> None:
    if csv_only:
        ex = ", ".join(csv_only[:3]) + (" …" if len(csv_only) > 3 else "")
        print(f"  Skipping {len(csv_only)} CSV entr{'y' if len(csv_only)==1 else 'ies'} "
              f"with no matching .xyz file: {ex}")
    if xyz_only:
        print(f"  Ignoring {len(xyz_only)} .xyz file(s) with no CSV entry.")
    if not common:
        raise ValueError(
            "No catalysts found in both the CSV and the xyz directory. "
            "Ensure xyz filenames match the catalyst_id column exactly."
        )


def _append_feature_cols(
    X: np.ndarray, df_common: pd.DataFrame, feature_cols: Sequence[str] | None
) -> np.ndarray:
    """Append raw CSV feature columns (reaction conditions, DFT descriptors …)
    to a descriptor matrix. NaNs are imputed with the column mean so tree /
    kernel models can consume the matrix; standardisation happens downstream
    inside the model (per CV fold, so no split leakage)."""
    if not feature_cols:
        return X
    missing = [c for c in feature_cols if c not in df_common.columns]
    if missing:
        raise ValueError(f"feature columns not in CSV: {missing}")
    F = df_common[list(feature_cols)].values.astype(np.float32)  # [N, k]
    col_mean = np.nanmean(F, axis=0)
    nan_r, nan_c = np.where(np.isnan(F))
    F[nan_r, nan_c] = col_mean[nan_c]
    return np.concatenate([X, F], axis=1)


def load_soap_arrays(
    xyz_dir: str,
    csv_path: str,
    targets: Sequence[str],
    rcut: float = 6.0,
    nmax: int = 8,
    lmax: int = 6,
    sigma: float = 0.5,
    n_jobs: int = -1,
    center: str = "all",
    feature_cols: Sequence[str] | None = None,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Load SOAP descriptors (+ optional CSV feature columns) + targets.

    Only catalysts present in BOTH the CSV and the xyz directory are used.
    Any mismatch is reported and the intersection is processed silently.

    Parameters
    ----------
    center       : 'all' (whole-complex average) or 'metal' (metal-centered SOAP)
    feature_cols : CSV columns appended to the descriptor matrix — reaction
                   conditions, DFT/steric descriptors, etc.

    Returns
    -------
    X    : [N, D(+k)] float32 descriptor matrix
    y    : [N, n_targets] float32 (NaN for missing values)
    ids  : list of N catalyst ID strings
    """
    xyz_dir_path = Path(xyz_dir)
    df = pd.read_csv(csv_path)
    all_ids = df["catalyst_id"].astype(str).tolist()

    common, csv_only, xyz_only = _intersect_ids(xyz_dir_path, all_ids)
    _report_intersection(common, csv_only, xyz_only)

    df_idx = df.set_index("catalyst_id")
    df_idx.index = df_idx.index.astype(str)
    df_common = df_idx.loc[common]

    xyz_paths = [str(xyz_dir_path / f"{cid}.xyz") for cid in common]
    species = _all_species(xyz_paths)
    X = compute_soap_batch(
        xyz_paths, rcut=rcut, nmax=nmax, lmax=lmax, sigma=sigma,
        species=species, n_jobs=n_jobs, center=center,
    )
    X = _append_feature_cols(X, df_common, feature_cols)
    y = df_common[list(targets)].values.astype(np.float32)
    return X, y, common


def load_pretrained_arrays(
    xyz_dir: str,
    csv_path: str,
    targets: Sequence[str],
    model: str = "mace_off",
    pool: str = "mean+metal",
    device: str = "cpu",
    feature_cols: Sequence[str] | None = None,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Like load_soap_arrays, but the structure descriptor comes from a frozen
    pretrained MACE encoder (see src/data/pretrained_embed.py) instead of SOAP.
    The right choice when N is too small to train a GNN from scratch."""
    from .pretrained_embed import compute_pretrained_embeddings

    xyz_dir_path = Path(xyz_dir)
    df = pd.read_csv(csv_path)
    all_ids = df["catalyst_id"].astype(str).tolist()

    common, csv_only, xyz_only = _intersect_ids(xyz_dir_path, all_ids)
    _report_intersection(common, csv_only, xyz_only)

    df_idx = df.set_index("catalyst_id")
    df_idx.index = df_idx.index.astype(str)
    df_common = df_idx.loc[common]

    xyz_paths = [str(xyz_dir_path / f"{cid}.xyz") for cid in common]
    X = compute_pretrained_embeddings(xyz_paths, model=model, pool=pool, device=device)
    X = _append_feature_cols(X, df_common, feature_cols)
    y = df_common[list(targets)].values.astype(np.float32)
    return X, y, common


def load_tabular_arrays(
    csv_path: str,
    targets: Sequence[str],
    feature_cols: Sequence[str],
) -> tuple[np.ndarray, np.ndarray, list[str], list[str]]:
    """Build the descriptor matrix from CSV columns alone — no structures.

    For datasets whose inputs are already tabulated (reaction conditions, DFT /
    steric descriptors, ligand identities) and where no xyz geometry exists.
    Unlike load_soap_arrays / load_pretrained_arrays, this never touches an xyz
    directory, so every CSV row is kept.

    Non-numeric feature columns (ligand type, substituent, …) are one-hot
    encoded. Numeric NaNs are mean-imputed, matching _append_feature_cols.

    Returns
    -------
    X     : [N, D] float32 descriptor matrix
    y     : [N, n_targets] float32 (NaN for missing values)
    ids   : list of N row IDs (catalyst_id if present, else the row index)
    names : D column names of X, after one-hot expansion
    """
    df = pd.read_csv(csv_path)
    feature_cols = list(feature_cols or [])
    if not feature_cols:
        raise ValueError(
            "data.features must list at least one CSV column when "
            "data.descriptor: tabular — there is no structural descriptor to fall back on."
        )
    missing = [c for c in feature_cols + list(targets) if c not in df.columns]
    if missing:
        raise ValueError(f"columns not in CSV: {missing}")

    feat = df[feature_cols]
    cat_cols = [c for c in feature_cols if not pd.api.types.is_numeric_dtype(feat[c])]
    if cat_cols:
        feat = pd.get_dummies(feat, columns=cat_cols)
        print(f"  One-hot encoded {len(cat_cols)} categorical column(s): {cat_cols}")

    X = feat.values.astype(np.float32)
    col_mean = np.nanmean(X, axis=0)
    nan_r, nan_c = np.where(np.isnan(X))
    X[nan_r, nan_c] = col_mean[nan_c]

    y = df[list(targets)].values.astype(np.float32)
    ids = (df["catalyst_id"].astype(str).tolist()
           if "catalyst_id" in df.columns else [str(i) for i in range(len(df))])
    return X, y, ids, list(feat.columns)


# ---------------------------------------------------------------------------
# PyG graph dataset (requires torch + torch-geometric)
# ---------------------------------------------------------------------------

class CatalystGraphDataset:
    """Graph dataset for GNN models.

    Processed graphs are cached to `{csv_dir}/processed_graphs/` on first load.
    Delete that directory to force reprocessing (e.g. after changing cutoff).

    Parameters
    ----------
    xyz_dir     : directory containing one <catalyst_id>.xyz per catalyst
    csv_path    : CSV with columns: catalyst_id, [targets...], [scaffold]
    targets     : list of CSV column names to use as y
    cutoff      : neighbour cutoff radius in Angstroms
    n_gaussians : Gaussian basis functions for edge features
    scaffold_col: optional CSV column for scaffold family labels
    """

    def __init__(
        self,
        xyz_dir: str,
        csv_path: str,
        targets: Sequence[str],
        cutoff: float = 6.0,
        n_gaussians: int = 64,
        scaffold_col: str | None = None,
        feature_cols: Sequence[str] | None = None,
        with_quads: bool = False,
    ):
        import torch  # deferred so class definition doesn't fail without torch

        self.xyz_dir = Path(xyz_dir)
        self.csv_path = Path(csv_path)
        self.targets = list(targets)
        self.cutoff = cutoff
        self.n_gaussians = n_gaussians
        self.scaffold_col = scaffold_col
        self.feature_cols = list(feature_cols) if feature_cols else []
        # Torsion quads are SphereNet-only and very expensive to build; off by default.
        self.with_quads = bool(with_quads)
        self._torch = torch

        # Cache paths — include feature_cols in hash so adding features invalidates cache.
        # Use a DETERMINISTIC hash (hashlib), NOT the builtin hash(): Python salts
        # string hashing per process (PYTHONHASHSEED), so hash() of a tuple containing
        # the target NAMES changes every run — the cache would then never be reused and
        # all graphs would be re-featurised on every launch.
        # with_quads is in the key so a SphereNet run (quads) and a CoMENet run (no
        # quads) at the same cutoff get separate caches instead of colliding.
        cache_dir = self.csv_path.parent / "processed_graphs"
        cache_dir.mkdir(exist_ok=True)
        key = json.dumps(
            [cutoff, n_gaussians, list(targets), list(self.feature_cols),
             self.with_quads, FEATURIZE_VERSION],
            sort_keys=True,
        )
        cfg_hash = hashlib.sha1(key.encode()).hexdigest()[:16]
        self._cache_data = cache_dir / f"data_{cfg_hash}.pt"
        self._cache_meta = cache_dir / f"meta_{cfg_hash}.json"

        self._load_or_process()

    def _load_or_process(self):
        if self._cache_data.exists() and self._cache_meta.exists():
            self._data_list = self._torch.load(self._cache_data, weights_only=False)
            with open(self._cache_meta) as f:
                meta = json.load(f)
            self._ids = meta["ids"]
        else:
            self._process()

        # Raw (unscaled) global features, [N, k]; NaNs intact.
        self._raw_global = None
        if self.feature_cols:
            self._raw_global = np.stack(
                [d.global_feat.numpy()[0] for d in self._data_list]
            ).astype(np.float32)
        # Default: fit on all N. This reproduces the historical behaviour but is
        # mildly leaky under CV — callers that report held-out metrics should call
        # fit_global_scaler(train_idx) and set_global_scaler() per fold. The
        # _gscaler_is_default flag drives a one-time notice in __getitem__ so a
        # consumer that forgot cannot leak silently.
        self._gscaler = (
            GlobalFeatScaler().fit(self._raw_global) if self.feature_cols else None
        )
        self._gscaler_is_default = True
        self._default_notice_shown = False

    def _process(self):
        df = pd.read_csv(self.csv_path)
        all_ids = df["catalyst_id"].astype(str).tolist()

        # Use only catalysts present in both the CSV and the xyz directory.
        ids, csv_only, xyz_only = _intersect_ids(self.xyz_dir, all_ids)
        _report_intersection(ids, csv_only, xyz_only)
        print(f"Processing {len(ids)} catalysts (cutoff={self.cutoff}Å) ...")

        # Re-index df on catalyst_id for fast row lookup.
        df_idx = df.set_index("catalyst_id")
        df_idx.index = df_idx.index.astype(str)

        # Global features are cached RAW (unscaled, NaNs intact). Z-scoring happens
        # at access time via the dataset's GlobalFeatScaler, so the statistics can
        # be fitted per CV fold instead of being baked into the cache from all N.
        raw_global = None
        if self.feature_cols:
            raw_global = df_idx.loc[ids, self.feature_cols].values.astype(np.float32)  # [N, k]

        data_list = []
        for i, cat_id in enumerate(ids):
            xyz_path = self.xyz_dir / f"{cat_id}.xyz"
            row = df_idx.loc[cat_id]
            y = np.array([row.get(t, float("nan")) for t in self.targets], dtype=np.float32)
            gfeat = raw_global[i] if self.feature_cols else None
            data = xyz_to_data(
                str(xyz_path), cutoff=self.cutoff,
                n_gaussians=self.n_gaussians, y=y, global_feat=gfeat, name=cat_id,
                with_quads=self.with_quads,
            )
            data_list.append(data)

        self._torch.save(data_list, self._cache_data)
        meta = {"ids": ids, "targets": self.targets, "feature_cols": self.feature_cols}
        with open(self._cache_meta, "w") as f:
            json.dump(meta, f)
        self._data_list = data_list
        self._ids = ids
        print(f"Processed and cached {len(ids)} graphs.")

    # ── global-feature scaling ────────────────────────────────────────────────

    def fit_global_scaler(self, idx) -> "GlobalFeatScaler | None":
        """Fit a GlobalFeatScaler on rows `idx` only (the training fold)."""
        if not self.feature_cols:
            return None
        return GlobalFeatScaler().fit(self._raw_global[np.asarray(idx)])

    def set_global_scaler(self, scaler: "GlobalFeatScaler | None") -> None:
        """Scaler applied to global_feat by __getitem__ from now on.

        Set this to a scaler fitted on the training fold BEFORE materialising that
        fold's DataLoaders — __getitem__ applies whatever is set at access time.
        """
        self._gscaler = scaler
        self._gscaler_is_default = False

    @property
    def global_scaler(self) -> "GlobalFeatScaler | None":
        return self._gscaler

    def __len__(self) -> int:
        return len(self._data_list)

    def __getitem__(self, idx):
        data = self._data_list[idx]
        if not self.feature_cols:
            return data
        if self._gscaler is None:
            raise RuntimeError(
                "This dataset has global features but no GlobalFeatScaler is set. "
                "Call set_global_scaler(dataset.fit_global_scaler(train_idx))."
            )
        if self._gscaler_is_default and not self._default_notice_shown:
            # Not an error — full-data statistics are correct for inference and
            # full-data training — but a CV/holdout consumer that forgot to set a
            # per-fold scaler would otherwise leak silently.
            print("  note: global features are z-scored with FULL-dataset statistics. "
                  "Fine for inference / full-data fits; for held-out metrics call "
                  "set_global_scaler(fit_global_scaler(train_idx)) per fold.")
            self._default_notice_shown = True
        # Clone so the cached graph keeps its raw values and folds don't bleed
        # scaling into each other. Cheap: __getitem__ runs once per fold, when the
        # DataLoader's list is materialised — not once per epoch.
        data = data.clone()
        z = self._gscaler.transform(self._raw_global[idx][None, :])   # [1, k]
        data.global_feat = self._torch.tensor(z, dtype=self._torch.float)
        return data

    @property
    def catalyst_ids(self) -> list[str]:
        return self._ids

    @property
    def scaffold_labels(self) -> list[str] | None:
        if self.scaffold_col is None:
            return None
        df = pd.read_csv(self.csv_path).set_index("catalyst_id")
        df.index = df.index.astype(str)
        return [str(df.loc[cid, self.scaffold_col]) for cid in self._ids]


# Alias so existing code still works
CatalystDataset = CatalystGraphDataset
