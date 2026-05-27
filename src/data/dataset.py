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
import json
import os
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

from .featurize import xyz_to_data, FEATURIZE_VERSION
from .soap_features import compute_soap_batch, _all_species


# ---------------------------------------------------------------------------
# SOAP loader — no torch dependency
# ---------------------------------------------------------------------------

def load_soap_arrays(
    xyz_dir: str,
    csv_path: str,
    targets: Sequence[str],
    rcut: float = 6.0,
    nmax: int = 8,
    lmax: int = 6,
    sigma: float = 0.5,
    n_jobs: int = -1,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Load SOAP descriptors + target properties as numpy arrays.

    Returns
    -------
    X    : [N, D] float32 SOAP descriptor matrix
    y    : [N, n_targets] float32 (NaN for missing values)
    ids  : list of N catalyst ID strings
    """
    df = pd.read_csv(csv_path)
    ids = df["catalyst_id"].astype(str).tolist()
    xyz_paths = [str(Path(xyz_dir) / f"{cid}.xyz") for cid in ids]

    missing = [p for p in xyz_paths if not Path(p).exists()]
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} xyz file(s) not found, e.g.: {missing[0]}\n"
            "Make sure xyz files are named <catalyst_id>.xyz and placed in --xyz-dir."
        )

    species = _all_species(xyz_paths)
    X = compute_soap_batch(
        xyz_paths, rcut=rcut, nmax=nmax, lmax=lmax, sigma=sigma,
        species=species, n_jobs=n_jobs,
    )
    y = df[list(targets)].values.astype(np.float32)
    return X, y, ids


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
    ):
        import torch  # deferred so class definition doesn't fail without torch

        self.xyz_dir = Path(xyz_dir)
        self.csv_path = Path(csv_path)
        self.targets = list(targets)
        self.cutoff = cutoff
        self.n_gaussians = n_gaussians
        self.scaffold_col = scaffold_col
        self._torch = torch

        # Cache paths
        cache_dir = self.csv_path.parent / "processed_graphs"
        cache_dir.mkdir(exist_ok=True)
        cfg_hash = abs(hash((cutoff, n_gaussians, tuple(targets), FEATURIZE_VERSION)))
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

    def _process(self):
        df = pd.read_csv(self.csv_path)
        data_list = []
        ids = []
        print(f"Processing {len(df)} catalysts (cutoff={self.cutoff}Å) ...")
        for _, row in df.iterrows():
            cat_id = str(row["catalyst_id"])
            xyz_path = self.xyz_dir / f"{cat_id}.xyz"
            if not xyz_path.exists():
                raise FileNotFoundError(
                    f"xyz file not found: {xyz_path}\n"
                    "Check that files are named <catalyst_id>.xyz"
                )
            y = np.array([row.get(t, float("nan")) for t in self.targets], dtype=np.float32)
            data = xyz_to_data(
                str(xyz_path), cutoff=self.cutoff,
                n_gaussians=self.n_gaussians, y=y, name=cat_id,
            )
            data_list.append(data)
            ids.append(cat_id)

        self._torch.save(data_list, self._cache_data)
        with open(self._cache_meta, "w") as f:
            json.dump({"ids": ids, "targets": self.targets}, f)
        self._data_list = data_list
        self._ids = ids
        print(f"Processed and cached {len(ids)} graphs.")

    def __len__(self) -> int:
        return len(self._data_list)

    def __getitem__(self, idx):
        return self._data_list[idx]

    @property
    def catalyst_ids(self) -> list[str]:
        return self._ids

    @property
    def scaffold_labels(self) -> list[str] | None:
        if self.scaffold_col is None:
            return None
        df = pd.read_csv(self.csv_path)
        return df[self.scaffold_col].astype(str).tolist()


# Alias so existing code still works
CatalystDataset = CatalystGraphDataset
