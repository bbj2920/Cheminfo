"""
Cross-validation splitting strategies.

Four modes:
  loocv          : leave-one-out (recommended for N ≤ 200)
  kfold          : random k-fold
  repeated_kfold : k-fold repeated with n_repeats different shuffles — the
                   recommended mode for small N (≤ 200) when LOOCV is too slow;
                   averaging over repeats removes the split-assignment luck that
                   dominates single-split metrics at this scale
  scaffold       : scaffold-stratified k-fold (tests generalisation to unseen
                   scaffold families)
"""

from __future__ import annotations
import numpy as np
from sklearn.model_selection import KFold, LeaveOneOut, StratifiedKFold


def loocv_splits(n: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return N (train_idx, test_idx) pairs for leave-one-out CV."""
    loo = LeaveOneOut()
    idx = np.arange(n)
    return [(train, test) for train, test in loo.split(idx)]


def kfold_splits(n: int, k: int = 5, seed: int = 42) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return k (train_idx, test_idx) pairs for random k-fold CV."""
    kf = KFold(n_splits=k, shuffle=True, random_state=seed)
    idx = np.arange(n)
    return [(train, test) for train, test in kf.split(idx)]


def repeated_kfold_splits(
    n: int, k: int = 5, n_repeats: int = 5, seed: int = 42
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return k·n_repeats (train_idx, test_idx) pairs: k-fold CV repeated with
    n_repeats different shuffles. Folds are ordered repeat-by-repeat, so
    splits[r*k : (r+1)*k] is one complete cover of the dataset (repeat r)."""
    out: list[tuple[np.ndarray, np.ndarray]] = []
    for r in range(n_repeats):
        out.extend(kfold_splits(n, k=k, seed=seed + r))
    return out


def scaffold_kfold_splits(
    scaffold_labels: list[str] | np.ndarray,
    k: int = 5,
    seed: int = 42,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Scaffold-stratified k-fold: ensure each fold has examples from all scaffold families.

    Each test fold contains samples from scaffold families proportionally,
    so the model is evaluated on seen scaffold families but unseen members.
    For a harder evaluation (unseen scaffolds), swap StratifiedKFold for
    a GroupKFold where each group = scaffold family.

    Parameters
    ----------
    scaffold_labels : array of scaffold family IDs (strings or ints), one per catalyst
    k               : number of folds
    """
    labels = np.asarray(scaffold_labels)
    # Encode string labels to ints
    unique = sorted(set(labels.tolist()))
    label_map = {s: i for i, s in enumerate(unique)}
    encoded = np.array([label_map[l] for l in labels])

    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
    idx = np.arange(len(labels))
    return [(train, test) for train, test in skf.split(idx, encoded)]


def get_splits(
    n: int,
    mode: str = "loocv",
    k: int = 5,
    seed: int = 42,
    scaffold_labels: "list | None" = None,
    n_repeats: int = 5,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Unified entry point.

    Parameters
    ----------
    n               : dataset size
    mode            : 'loocv' | 'kfold' | 'repeated_kfold' | 'scaffold'
    k               : folds (only for kfold / repeated_kfold / scaffold)
    seed            : random seed
    scaffold_labels : required when mode='scaffold'
    n_repeats       : shuffles (only for repeated_kfold)
    """
    if mode == "loocv":
        return loocv_splits(n)
    elif mode == "kfold":
        return kfold_splits(n, k=k, seed=seed)
    elif mode == "repeated_kfold":
        return repeated_kfold_splits(n, k=k, n_repeats=n_repeats, seed=seed)
    elif mode == "scaffold":
        if scaffold_labels is None:
            raise ValueError("scaffold_labels is required when mode='scaffold'")
        return scaffold_kfold_splits(scaffold_labels, k=k, seed=seed)
    else:
        raise ValueError(f"Unknown split mode: {mode!r}. "
                         "Choose from: loocv, kfold, repeated_kfold, scaffold")
