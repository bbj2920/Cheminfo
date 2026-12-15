"""Target scaling for multi-task regression.

Fit per CV fold on training targets only (avoids data leakage).
Supports NaN targets throughout.

Methods
-------
standard     : (y - mean) / std
minmax       : (y - min) / (max - min)
log          : log10(y)                     — for strictly positive, log-distributed
               targets such as Mw / Mn
log-standard : standardised log10(y)        — usually the best choice for Mw / Mn
none         : identity
"""

from __future__ import annotations
import numpy as np

_METHODS = ("standard", "minmax", "log", "log-standard", "none")
_LOG_METHODS = ("log", "log-standard")


class GlobalFeatScaler:
    """Z-score per-graph global features (reaction conditions, DFT descriptors).

    The input-side counterpart to TargetScaler: fit on the TRAINING fold only,
    then apply to train/val/test alike. Fitting on all N — as the graph cache
    used to — lets held-out rows shape the mean/std that scale the training
    rows, which biases held-out samples toward looking typical.

    NaNs are imputed to the fitted mean, i.e. 0 after standardisation.
    """

    def __init__(self):
        self.mean_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None

    def fit(self, raw: np.ndarray) -> "GlobalFeatScaler":
        """raw : [n, k] with NaN allowed."""
        raw = np.asarray(raw, dtype=np.float64)
        self.mean_ = np.nanmean(raw, axis=0)
        std = np.nanstd(raw, axis=0)
        # Floor tiny/NaN std to 1.0 (same rule as TargetScaler). A column constant
        # over the fit rows must NOT get scale≈0: it looks harmless in training
        # (every row z-scores to 0) but these stats are persisted and reloaded at
        # inference, where a new structure differing by Δ would explode to Δ/ε.
        self.scale_ = np.where(np.isnan(std) | (std < 1e-8), 1.0, std)
        # An all-NaN column yields NaN mean; fall back to a no-op for that column.
        self.mean_ = np.where(np.isnan(self.mean_), 0.0, self.mean_)
        return self

    def transform(self, raw: np.ndarray) -> np.ndarray:
        if self.mean_ is None:
            raise RuntimeError("GlobalFeatScaler.transform() before fit()")
        z = (np.asarray(raw, dtype=np.float64) - self.mean_) / self.scale_
        return np.where(np.isnan(z), 0.0, z).astype(np.float32)

    def to_dict(self) -> dict:
        return {"mean": self.mean_.tolist(), "scale": self.scale_.tolist()}

    @classmethod
    def from_dict(cls, d: dict) -> "GlobalFeatScaler":
        s = cls()
        s.mean_ = np.asarray(d["mean"], dtype=np.float64)
        s.scale_ = np.asarray(d["scale"], dtype=np.float64)
        return s


def save_global_feat_scalers(path, feature_cols, scalers) -> None:
    """Persist per-fold input-feature statistics to global_feat_scaler.json.

    global_feat is z-scored with statistics fitted on each fold's TRAINING rows,
    so fold i's checkpoint only makes sense against folds[i]. `folds[i]` must be
    aligned with fold{i}_checkpoint.pt (a holdout run writes a single entry, for
    best_checkpoint.pt). Inference (GNNScorer / gnn_tabpfn.py) reloads these
    rather than re-deriving scaling from the inference CSV — that would be
    train/serve skew. No-op when feature_cols is empty.
    """
    import json
    if not feature_cols:
        return
    obj = {
        "feature_cols": list(feature_cols),
        "folds": [None if s is None else s.to_dict() for s in scalers],
    }
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


def load_global_feat_scalers(path) -> "tuple[list[str], list[GlobalFeatScaler | None]]":
    """Inverse of save_global_feat_scalers: (feature_cols, per-fold scalers)."""
    import json
    with open(path) as f:
        obj = json.load(f)
    scalers = [None if d is None else GlobalFeatScaler.from_dict(d)
               for d in obj["folds"]]
    return list(obj["feature_cols"]), scalers


class TargetScaler:
    """Scale / inverse-scale [N, T] target arrays.

    Parameters
    ----------
    method : 'standard' | 'minmax' | 'log' | 'log-standard' | 'none'
    """

    def __init__(self, method: str = "standard"):
        if method not in _METHODS:
            raise ValueError(f"method must be one of {_METHODS}; got {method!r}")
        self.method = method
        self.mean_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None

    @staticmethod
    def _log10(y: np.ndarray) -> np.ndarray:
        """log10 of y; non-positive entries become NaN (reported by fit)."""
        y = np.atleast_2d(np.asarray(y, dtype=float))
        safe = np.where(y > 0, y, 1.0)
        return np.where(y > 0, np.log10(safe), np.nan)

    def fit(self, y: np.ndarray) -> "TargetScaler":
        """Fit on [N, T] training targets; NaN values are ignored."""
        if self.method == "none":
            return self
        y = np.atleast_2d(y)
        if self.method in _LOG_METHODS:
            yl = self._log10(y)
            n_bad = int(np.sum(np.isnan(yl) & ~np.isnan(y)))
            if n_bad:
                print(f"  TargetScaler({self.method}): {n_bad} non-positive target "
                      f"value(s) set to NaN (log requires y > 0)")
            if self.method == "log-standard":
                self.mean_ = np.nanmean(yl, axis=0)
                std = np.nanstd(yl, axis=0)
                self.scale_ = np.where(std < 1e-8, 1.0, std)
            return self
        if self.method == "standard":
            self.mean_ = np.nanmean(y, axis=0)
            std = np.nanstd(y, axis=0)
            self.scale_ = np.where(std < 1e-8, 1.0, std)
        else:  # minmax
            lo = np.nanmin(y, axis=0)
            hi = np.nanmax(y, axis=0)
            self.mean_ = lo
            rng = hi - lo
            self.scale_ = np.where(rng < 1e-8, 1.0, rng)
        return self

    def transform(self, y: np.ndarray) -> np.ndarray:
        """Scale [N, T] → normalised space."""
        if self.method == "none":
            return np.atleast_2d(y).copy()
        if self.method == "log":
            return self._log10(y)
        if self.method == "log-standard":
            return (self._log10(y) - self.mean_) / self.scale_
        if self.mean_ is None:
            return np.atleast_2d(y).copy()
        return (np.atleast_2d(y) - self.mean_) / self.scale_

    def inverse_transform(self, y: np.ndarray) -> np.ndarray:
        """Map normalised predictions back to original units."""
        if self.method == "none":
            return np.atleast_2d(y).copy()
        if self.method == "log":
            return np.power(10.0, np.atleast_2d(y))
        if self.method == "log-standard":
            return np.power(10.0, np.atleast_2d(y) * self.scale_ + self.mean_)
        if self.mean_ is None:
            return np.atleast_2d(y).copy()
        return np.atleast_2d(y) * self.scale_ + self.mean_

    def inverse_transform_std(
        self, std: np.ndarray, y_ref: np.ndarray | None = None
    ) -> np.ndarray:
        """Scale a standard-deviation array back to original units.

        For log methods the mapping is nonlinear, so the delta method is used:
        sigma_orig ~= |y_ref| * ln(10) * sigma_log, where y_ref are the
        predictions in ORIGINAL units. Pass y_ref whenever method is log-based.
        """
        std = np.atleast_2d(std)
        if self.method == "none":
            return std.copy()
        if self.method in _LOG_METHODS:
            if y_ref is None:
                raise ValueError(
                    f"inverse_transform_std with method={self.method!r} needs y_ref "
                    "(predictions in original units) for the delta-method mapping"
                )
            sigma_log = std * self.scale_ if self.method == "log-standard" else std
            return np.abs(np.atleast_2d(y_ref)) * np.log(10.0) * sigma_log
        if self.scale_ is None:
            return std.copy()
        return std * self.scale_
