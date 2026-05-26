"""
Descriptor-based ML baselines: Random Forest and XGBoost.

Uses SOAP descriptors (from src/data/soap_features.py) as molecular fingerprints.
Supports single-target and multi-task (one model per target) training.
"""

from __future__ import annotations
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.preprocessing import StandardScaler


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
        return XGBRegressor(
            n_estimators=kwargs.get("n_estimators", 500),
            max_depth=kwargs.get("max_depth", 6),
            learning_rate=kwargs.get("learning_rate", 0.05),
            subsample=kwargs.get("subsample", 0.8),
            colsample_bytree=kwargs.get("colsample_bytree", 0.8),
            n_jobs=kwargs.get("n_jobs", -1),
            random_state=kwargs.get("seed", 42),
        )
    else:
        raise ValueError(f"Unknown model_type: {model_type!r}. Choose 'rf' or 'xgboost'.")


class BaselineModel:
    """Wrapper for RF / XGBoost on SOAP descriptors.

    For multi-target regression, trains one model per target (because
    XGBoost and RF handle NaN differently).

    Parameters
    ----------
    model_type : 'rf' or 'xgboost'
    **kwargs   : hyperparameters forwarded to the underlying estimator
    """

    def __init__(self, model_type: str = "rf", **kwargs):
        self.model_type = model_type
        self.kwargs = kwargs
        self.models: list = []
        self.scaler = StandardScaler()
        self.n_targets: int = 0

    def fit(self, X: np.ndarray, y: np.ndarray) -> "BaselineModel":
        """Train one model per target, skipping NaN samples per target.

        Parameters
        ----------
        X : [N, D] SOAP descriptor matrix
        y : [N, T] target values (NaN for missing)
        """
        X_scaled = self.scaler.fit_transform(X)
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
        X_scaled = self.scaler.transform(X)
        preds = np.stack([m.predict(X_scaled) for m in self.models], axis=1)
        return preds  # [N, T]

    def feature_importances(self) -> list[np.ndarray]:
        """Return list of [D] feature importance arrays (one per target)."""
        return [
            getattr(m, "feature_importances_", np.zeros(self.scaler.n_features_in_))
            for m in self.models
        ]
