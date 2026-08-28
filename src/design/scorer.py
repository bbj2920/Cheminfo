"""Score a 3D structure with a trained forward GNN model.

Reuses the project's existing model builder (``scripts.run._build_gnn``) and
featuriser (``src.data.featurize.xyz_to_data``) so scoring is identical to the
forward pass used during training. Predictions from every saved CV-fold
checkpoint are averaged (ensemble), and their spread is reported as a simple
predictive uncertainty.

Note on scaling: ``run.py`` fits a per-fold ``TargetScaler`` in memory and does
not persist it. We therefore re-fit one scaler on the full ``properties.csv``
using the config's ``scaling.targets`` method. This is a close but not bit-exact
reproduction of any single fold's scaler — adequate for ranking candidates.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import yaml

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))


class GNNScorer:
    """Load trained fold checkpoints and predict target properties for an xyz."""

    def __init__(
        self,
        model_config: str | Path,
        results_dir: str | Path,
        properties_csv: str | Path | None = None,
        device: str = "cpu",
        features_csv: str | Path | None = None,
    ):
        import json
        import torch
        from scripts.run import _build_gnn
        from src.training.scaler import TargetScaler, load_global_feat_scalers

        with open(model_config) as f:
            self.cfg = yaml.safe_load(f)

        data_cfg = self.cfg["data"]
        self.targets = data_cfg["targets"]
        self.cutoff = data_cfg.get("cutoff", 6.0)
        self.n_gauss = data_cfg.get("n_gaussians", 64)
        self.device = device
        results_dir = Path(results_dir)

        # Global (reaction-condition) features. A model trained with them needs a
        # value per structure at inference, supplied by features_csv. Structures
        # invented by the generative pipeline have no such values — screening must
        # therefore use a structure-only model, which is what the error below says.
        self.feature_cols = list(data_cfg.get("features", []) or [])
        n_global = len(self.feature_cols)
        self._feat_df = None
        self.gscalers: list = []
        if n_global:
            if features_csv is None:
                raise ValueError(
                    f"Model config uses {n_global} global feature(s) "
                    f"({self.feature_cols}); pass features_csv with a catalyst_id column "
                    "and those columns, so each structure gets its conditions.\n"
                    "Generated structures have no conditions — for screening, train a "
                    "structure-only model (no data.features)."
                )
            import pandas as pd
            df = pd.read_csv(features_csv)
            missing = [c for c in self.feature_cols if c not in df.columns]
            if missing:
                raise ValueError(f"features_csv {features_csv} lacks column(s): {missing}")
            df = df.set_index("catalyst_id")
            df.index = df.index.astype(str)
            if not df.index.is_unique:
                dup = df.index[df.index.duplicated()].unique().tolist()[:5]
                raise ValueError(
                    f"features_csv {features_csv} has duplicate catalyst_id rows "
                    f"(e.g. {dup}); each structure needs exactly one row of conditions."
                )
            self._feat_df = df[self.feature_cols]

            # Reuse the TRAINING statistics. Re-deriving them from the inference CSV
            # would z-score against the wrong population (train/serve skew).
            gfs_path = results_dir / "global_feat_scaler.json"
            if not gfs_path.exists():
                raise FileNotFoundError(
                    f"{gfs_path} not found, but the model uses global features. It is "
                    "written at training time by run.py and train.py; re-run training "
                    "so the input-feature statistics are persisted."
                )
            gfs_cols, self.gscalers = load_global_feat_scalers(gfs_path)
            if gfs_cols != self.feature_cols:
                raise ValueError(
                    f"global_feat_scaler.json feature_cols {gfs_cols} != config "
                    f"data.features {self.feature_cols}; results dir does not match config."
                )
        self.n_global = n_global

        # Target scaler: prefer the one persisted at training time (exact match);
        # only re-fit from a CSV if the run predates scaler.json.
        scale_meth = self.cfg.get("scaling", {}).get("targets", "standard")
        scaler_file = results_dir / "scaler.json"
        if scaler_file.exists():
            with open(scaler_file) as f:
                sd = json.load(f)
            if sd.get("targets") and list(sd["targets"]) != list(self.targets):
                raise ValueError(
                    f"scaler.json targets {sd['targets']} != config targets {self.targets}; "
                    "the results dir does not match this config."
                )
            sc = TargetScaler(sd.get("method", scale_meth))
            sc.mean_ = None if sd.get("mean") is None else np.asarray(sd["mean"], dtype=float)
            sc.scale_ = None if sd.get("scale") is None else np.asarray(sd["scale"], dtype=float)
            self.scaler = sc
        elif properties_csv is not None:
            import warnings
            import pandas as pd
            warnings.warn(
                f"No scaler.json in {results_dir}; re-fitting the target scaler from "
                f"{properties_csv}. This can mismatch training if the CSV population "
                "differs. Retrain so run.py writes scaler.json for an exact match."
            )
            y = pd.read_csv(properties_csv)[self.targets].to_numpy(dtype=float)
            self.scaler = TargetScaler(scale_meth).fit(y)
        else:
            raise FileNotFoundError(
                f"No scaler.json in {results_dir} and no properties_csv provided. "
                "Retrain so run.py writes scaler.json, or pass a properties CSV."
            )

        # Prefer a single holdout checkpoint; fall back to CV-fold ensemble.
        # Fold checkpoints are sorted NUMERICALLY by fold index — a plain sorted()
        # is lexicographic (fold10 < fold2), which at ≥11 folds would silently
        # pair each model with another fold's scaler below.
        import re
        def _fold_num(p: Path) -> int:
            m = re.search(r"fold(\d+)_checkpoint\.pt$", p.name)
            return int(m.group(1)) if m else -1
        best_ckpt = results_dir / "best_checkpoint.pt"
        if best_ckpt.exists():
            ckpts = [best_ckpt]
        else:
            ckpts = sorted(results_dir.glob("fold*_checkpoint.pt"), key=_fold_num)
        if not ckpts:
            raise FileNotFoundError(
                f"No 'best_checkpoint.pt' or 'fold*_checkpoint.pt' found in {results_dir}. "
                "Train a model first with scripts/train.py."
            )
        self.models = []
        for ckpt in ckpts:
            model = _build_gnn(self.cfg, len(self.targets), self.n_gauss,
                               n_global_feat=n_global)
            model = model.to(device)
            model.load_state_dict(torch.load(ckpt, map_location=device))
            model.eval()
            self.models.append(model)
        self.n_models = len(self.models)

        if n_global:
            if ckpts[0].name == "best_checkpoint.pt":
                if len(self.gscalers) != 1:
                    raise ValueError(
                        f"global_feat_scaler.json has {len(self.gscalers)} fold entries but "
                        "best_checkpoint.pt is a single model — the results dir mixes runs."
                    )
            else:
                # Re-key scalers by each checkpoint's own fold number, so neither
                # lexicographic filename order nor a deleted fold file can shift
                # the pairing.
                bad = [c.name for c in ckpts if not 0 <= _fold_num(c) < len(self.gscalers)]
                if bad:
                    raise ValueError(
                        f"Checkpoint(s) {bad} have no matching entry in "
                        f"global_feat_scaler.json ({len(self.gscalers)} folds) — "
                        "the results dir does not match its scaler file."
                    )
                self.gscalers = [self.gscalers[_fold_num(c)] for c in ckpts]

    def score_xyz(self, xyz_path: str | Path) -> tuple[dict, dict]:
        """Return (mean, std) dicts keyed by target name, in real property units."""
        import torch
        from torch_geometric.loader import DataLoader
        from src.data.featurize import xyz_to_data

        data = xyz_to_data(str(xyz_path), cutoff=self.cutoff, n_gaussians=self.n_gauss)

        raw_feat = None
        if self.n_global:
            cid = Path(xyz_path).stem
            if cid not in self._feat_df.index:
                raise KeyError(
                    f"'{cid}' has no row in the features CSV, so its "
                    f"{self.feature_cols} are unknown."
                )
            raw_feat = self._feat_df.loc[cid].to_numpy(dtype=float)[None, :]  # [1, k]

        preds_scaled = []
        with torch.no_grad():
            for i, model in enumerate(self.models):
                # Each fold model expects global features scaled by ITS OWN training
                # statistics, so the batch is rebuilt per model.
                if self.n_global:
                    data.global_feat = torch.tensor(
                        self.gscalers[i].transform(raw_feat), dtype=torch.float)
                batch = next(iter(DataLoader([data], batch_size=1))).to(self.device)
                preds_scaled.append(model(batch).cpu().numpy())  # [1, T] scaled
        preds_scaled = np.concatenate(preds_scaled, axis=0)      # [n_models, T]

        preds_real = self.scaler.inverse_transform(preds_scaled)     # [n_models, T]
        mean = preds_real.mean(axis=0)
        std = preds_real.std(axis=0)
        return (
            {t: float(m) for t, m in zip(self.targets, mean)},
            {t: float(s) for t, s in zip(self.targets, std)},
        )
