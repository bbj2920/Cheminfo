"""
Descriptor-based ML baselines: Random Forest, XGBoost, GPR, TabPFN.

Consumes any descriptor matrix (SOAP, pretrained embeddings, DFT descriptor
tables, or concatenations — see src/data/dataset.py). Supports single-target
and multi-task (one model per target) training.

Small-data guidance (N ≤ 200):
    gpr     — usually the strongest at this scale; calibrated uncertainty free
    tabpfn  — in-context tabular transformer, built exactly for N < 1000
    rf/xgboost — solid comparators
Use pca_components (e.g. 32) whenever the descriptor is wide (SOAP is
thousands of dims); PCA is fit inside .fit(), i.e. per CV fold — no leakage.
"""

from __future__ import annotations
import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler

MODEL_TYPES = ("rf", "xgboost", "gpr", "tabpfn")


def _make_estimator(model_type: str, **kwargs):
    if model_type == "rf":
        return RandomForestRegressor(
            n_estimators=kwargs.get("n_estimators", 500),
            max_depth=kwargs.get("max_depth", None),
            min_samples_leaf=kwargs.get("min_samples_leaf", 1),
            n_jobs=kwargs.get("n_jobs", -1),
            random_state=kwargs.get("seed", 42),
        )
    elif model_type == "xgboost":
        try:
            from xgboost import XGBRegressor
        except ImportError:
            raise ImportError("Install xgboost: pip install xgboost")
        params = dict(
            n_estimators=kwargs.get("n_estimators", 500),
            max_depth=kwargs.get("max_depth", 6),
            learning_rate=kwargs.get("learning_rate", 0.05),
            subsample=kwargs.get("subsample", 0.8),
            colsample_bytree=kwargs.get("colsample_bytree", 0.8),
            n_jobs=kwargs.get("n_jobs", -1),
            random_state=kwargs.get("seed", 42),
        )
        # Dropout analog for boosted trees: DART (Rashmi & Gilad-Bachrach, 2015)
        # drops a fraction of existing trees before adding each new one. `dropout`
        # is an alias for DART's `rate_drop`. Any rate > 0 switches the booster.
        rate_drop = kwargs.get("rate_drop", kwargs.get("dropout", 0.0))
        if rate_drop and rate_drop > 0:
            params["booster"]   = "dart"
            params["rate_drop"] = rate_drop
            params["skip_drop"] = kwargs.get("skip_drop", 0.0)
        return XGBRegressor(**params)
    elif model_type == "gpr":
        from sklearn.gaussian_process import GaussianProcessRegressor
        from sklearn.gaussian_process.kernels import (
            ConstantKernel, Matern, WhiteKernel,
        )
        kernel = (
            ConstantKernel(1.0, (1e-3, 1e3))
            * Matern(length_scale=1.0, length_scale_bounds=(1e-2, 1e3),
                     nu=kwargs.get("nu", 2.5))
            + WhiteKernel(noise_level=kwargs.get("noise_level", 1e-2),
                          noise_level_bounds=(1e-8, 1e1))
        )
        return GaussianProcessRegressor(
            kernel=kernel,
            normalize_y=True,
            n_restarts_optimizer=kwargs.get("n_restarts", 3),
            random_state=kwargs.get("seed", 42),
        )
    elif model_type == "tabpfn":
        try:
            from tabpfn import TabPFNRegressor
        except ImportError:
            raise ImportError("Install tabpfn: pip install tabpfn")
        import inspect
        # TabPFN has no trainable weights — the only knobs are inference-time:
        #   n_estimators        — members in the in-context ensemble (cost is linear)
        #   softmax_temperature — sharpness of the predicted output distribution
        # The constructor changed across TabPFN versions, so pass only what the
        # installed one actually accepts instead of guessing and catching TypeError.
        desired = {
            "device":              kwargs.get("device"),
            "random_state":        kwargs.get("seed", 42),
            "n_estimators":        kwargs.get("n_estimators"),
            "softmax_temperature": kwargs.get("softmax_temperature"),
        }
        accepted  = inspect.signature(TabPFNRegressor.__init__).parameters
        tp_kwargs = {k: v for k, v in desired.items()
                     if v is not None and k in accepted}
        return TabPFNRegressor(**tp_kwargs)
    else:
        raise ValueError(f"Unknown model_type: {model_type!r}. Choose from {MODEL_TYPES}.")


class BaselineModel:
    """Wrapper for RF / XGBoost / GPR / TabPFN on descriptor matrices.

    For multi-target regression, trains one model per target (NaN targets are
    skipped per target). Standardisation and optional PCA are fit in .fit(),
    so instantiating one BaselineModel per CV fold keeps them leakage-free.

    Parameters
    ----------
    model_type     : 'rf' | 'xgboost' | 'gpr' | 'tabpfn'
    pca_components : reduce the standardised descriptors to this many PCA
                     components before fitting (recommended for wide
                     descriptors at small N, e.g. 32)
    **kwargs       : hyperparameters forwarded to the underlying estimator
    """

    def __init__(self, model_type: str = "rf", pca_components: int | None = None, **kwargs):
        self.model_type = model_type
        self.pca_components = pca_components
        self.kwargs = kwargs
        self.models: list = []
        self.scaler = StandardScaler()
        self.pca: PCA | None = None
        self.n_targets: int = 0

    def _reduce(self, X_scaled: np.ndarray, fit: bool) -> np.ndarray:
        if not self.pca_components:
            return X_scaled
        if fit:
            n_comp = int(min(self.pca_components, *X_scaled.shape))
            self.pca = PCA(n_components=n_comp, random_state=self.kwargs.get("seed", 42))
            return self.pca.fit_transform(X_scaled)
        return self.pca.transform(X_scaled)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "BaselineModel":
        """Train one model per target, skipping NaN samples per target.

        Parameters
        ----------
        X : [N, D] descriptor matrix
        y : [N, T] target values (NaN for missing)
        """
        X_scaled = self._reduce(self.scaler.fit_transform(X), fit=True)
        self.n_targets = y.shape[1] if y.ndim == 2 else 1
        y2d = y.reshape(-1, self.n_targets)
        self.models = []
        for t in range(self.n_targets):
            mask = ~np.isnan(y2d[:, t])
            est = _make_estimator(self.model_type, **self.kwargs)
            est.fit(X_scaled[mask], y2d[mask, t])
            self.models.append(est)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Return [N, n_targets] predictions."""
        X_scaled = self._reduce(self.scaler.transform(X), fit=False)
        preds = np.stack([m.predict(X_scaled) for m in self.models], axis=1)
        return preds  # [N, T]

    def predict_with_std(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return ([N, T] mean, [N, T] std) predictive uncertainty.

        gpr    : native posterior std
        rf     : spread across trees
        tabpfn : half-width of the 16–84% predicted quantile interval
        other  : std = 0
        """
        X_scaled = self._reduce(self.scaler.transform(X), fit=False)
        means, stds = [], []
        for m in self.models:
            if self.model_type == "gpr":
                mu, sd = m.predict(X_scaled, return_std=True)
            elif self.model_type == "rf":
                tree_preds = np.stack([t.predict(X_scaled) for t in m.estimators_])
                mu, sd = tree_preds.mean(axis=0), tree_preds.std(axis=0)
            elif self.model_type == "tabpfn":
                mu = m.predict(X_scaled)
                try:
                    q = m.predict(X_scaled, output_type="quantiles",
                                  quantiles=[0.159, 0.841])
                    sd = (np.asarray(q[1]) - np.asarray(q[0])) / 2.0
                except Exception:
                    sd = np.zeros_like(mu)
            else:
                mu = m.predict(X_scaled)
                sd = np.zeros_like(mu)
            means.append(mu)
            stds.append(sd)
        return np.stack(means, axis=1), np.stack(stds, axis=1)

    def feature_importances(self) -> list[np.ndarray]:
        """Return list of [D] feature importance arrays (one per target)."""
        return [
            getattr(m, "feature_importances_", np.zeros(self.scaler.n_features_in_))
            for m in self.models
        ]
