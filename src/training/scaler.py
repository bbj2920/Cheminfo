"""Target scaling for multi-task regression.

Fit per CV fold on training targets only (avoids data leakage).
Supports NaN targets throughout.
"""

from __future__ import annotations
import numpy as np


class TargetScaler:
    """Scale / inverse-scale [N, T] target arrays.

    Parameters
    ----------
    method : 'standard' | 'minmax' | 'none'
    """

    def __init__(self, method: str = "standard"):
        if method not in ("standard", "minmax", "none"):
            raise ValueError(f"method must be 'standard', 'minmax', or 'none'; got {method!r}")
        self.method = method
        self.mean_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None

    def fit(self, y: np.ndarray) -> "TargetScaler":
        """Fit on [N, T] training targets; NaN values are ignored."""
        if self.method == "none":
            return self
        y = np.atleast_2d(y)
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
        if self.method == "none" or self.mean_ is None:
            return np.atleast_2d(y).copy()
        return (np.atleast_2d(y) - self.mean_) / self.scale_

    def inverse_transform(self, y: np.ndarray) -> np.ndarray:
        """Map normalised predictions back to original units."""
        if self.method == "none" or self.mean_ is None:
            return np.atleast_2d(y).copy()
        return np.atleast_2d(y) * self.scale_ + self.mean_

    def inverse_transform_std(self, std: np.ndarray) -> np.ndarray:
        """Scale a standard-deviation array (shift-free). [N, T] → original units."""
        if self.method == "none" or self.scale_ is None:
            return np.atleast_2d(std).copy()
        return np.atleast_2d(std) * self.scale_
