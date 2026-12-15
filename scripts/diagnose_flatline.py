"""Diagnose a mean-collapsed regression run (flat parity line).

    python scripts/diagnose_flatline.py results/xgboost/<run_id> --target xH

Separates the three causes that all look like R^2 ~= 0:
  (a) model == dummy            -> no learnable signal in X
  (b) in-sample R^2 also ~= 0   -> descriptor rows are near-duplicates
  (c) per-repeat R^2 spread     -> noisy predictions flattened by repeat pooling
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np


def r2(a, b):
    m = ~(np.isnan(a) | np.isnan(b))
    a, b = a[m], b[m]
    ss = np.sum((a - a.mean()) ** 2)
    return float("nan") if ss == 0 else 1.0 - np.sum((a - b) ** 2) / ss


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--target", help="target name (default: all in metrics.json)")
    args = ap.parse_args()
    d = args.run_dir
    if not d.is_dir():
        sys.exit(f"no such run dir: {d}")

    met = json.loads((d / "metrics.json").read_text())
    targets = met["targets"]
    y_true = np.load(d / "y_true.npy")
    y_pred = np.load(d / "y_pred.npy")
    reps = np.load(d / "y_pred_repeats.npy") if (d / "y_pred_repeats.npy").exists() else None
    of = json.loads((d / "overfit_check.json").read_text()) if (d / "overfit_check.json").exists() else {}

    print(f"run     : {d}")
    print(f"scaling : {met.get('scaling', {}).get('targets')}")
    print(f"split   : {met.get('split')}\n")

    for i, t in enumerate(targets):
        if args.target and t != args.target:
            continue
        yt, yp = y_true[:, i], y_pred[:, i]
        m = met["metrics"][t]
        dm = met.get("dummy_baseline", {}).get(t, {})
        print(f"── {t} " + "─" * 50)
        print(f"  true : mean {np.nanmean(yt):.4g}  std {np.nanstd(yt):.4g}  "
              f"range {np.nanmin(yt):.4g}..{np.nanmax(yt):.4g}")
        print(f"  pred : mean {np.nanmean(yp):.4g}  std {np.nanstd(yp):.4g}  "
              f"range {np.nanmin(yp):.4g}..{np.nanmax(yp):.4g}")
        # (a) collapse ratio: how much of the target spread the model reproduces
        ratio = np.nanstd(yp) / max(np.nanstd(yt), 1e-12)
        print(f"  spread ratio std(pred)/std(true) = {ratio:.3f}"
              f"   {'<-- COLLAPSED to a constant' if ratio < 0.15 else ''}")
        print(f"  R2 model {m['R2']:+.3f}"
              + (f"   dummy {dm['R2']:+.3f}" if dm else "   (no dummy recorded)"))
        if dm and abs(m["R2"] - dm["R2"]) < 0.05:
            print("    -> model is statistically indistinguishable from the "
                  "train-mean predictor: NO SIGNAL LEARNED")
        # (b) in-sample
        ofm = of.get("metrics", of).get(t, {}) if of else {}
        if "R2" in ofm:
            print(f"  in-sample R2 (fit on all N, predict back) = {ofm['R2']:+.3f}")
            if ofm["R2"] > 0.8:
                print("    -> X CAN separate the samples; the mapping does not "
                      "generalise (no signal, or a broken id->structure join)")
            else:
                print("    -> trees cannot even fit the training data: descriptor "
                      "rows are near-degenerate (check SOAP centre / variance)")
        # (c) repeat spread
        if reps is not None:
            rs = [r2(y_true[:, i], reps[r, :, i]) for r in range(reps.shape[0])]
            print(f"  per-repeat R2 = {np.mean(rs):+.3f} +/- {np.std(rs):.3f}")
            if np.std(rs) > 0.1:
                print("    -> predictions are NOISY, not constant; the flat line "
                      "is partly an artefact of averaging repeats")
        print()


if __name__ == "__main__":
    main()
