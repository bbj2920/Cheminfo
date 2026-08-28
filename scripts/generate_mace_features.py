"""
Generate MACE structural-embedding feature columns.

Computes one frozen-MACE fingerprint per structure (a learned, DFT-trained
numerical descriptor — no quantum-chemistry calculation needed) and writes them
as ``mace_000 … mace_NNN`` columns into a CSV keyed by ``catalyst_id``.

Two ways to use the output:

  • GNN mid-fusion (option 2 — recommended for larger datasets): list the
    generated columns in ``data.features`` of a GNN config. A trainable SchNet /
    CGCNN / … then learns from the graph AND receives the MACE fingerprint fused
    before its output head.

  • Baselines: the same columns can be appended via ``data.features`` for
    rf / xgboost / gpr / tabpfn (or use ``data.descriptor: pretrained`` directly,
    which computes the embedding on the fly).

Because MACE is trained on millions of DFT energies/forces, its embedding
implicitly encodes the local electronic environment — so it is a QM-free
stand-in for computed electronic descriptors (HOMO/LUMO, charges, …).

    # Fit on the training structures and dump the feature CSV
    python scripts/generate_mace_features.py \
        --xyz-dir data/xyz --properties data/properties.csv \
        --output data/properties_mace.csv \
        --model mace_mp --pool mean+metal --pca 32

    # Later: apply the SAME transform to new structures (inference-consistent)
    python scripts/generate_mace_features.py \
        --xyz-dir data/new_xyz --output data/new_mace.csv \
        --transform data/properties_mace_mace_transform.joblib

Needs: pip install mace-torch   (weights auto-download / see docs for offline)
"""

from __future__ import annotations
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.pretrained_embed import compute_pretrained_embeddings


def resolve_ids(
    xyz_dir: str, properties: str | None
) -> tuple[list[str], list[str], pd.DataFrame | None]:
    """Return (ids, xyz_paths, properties_df).

    With a properties CSV, ids are the CSV's catalyst_id order intersected with
    the available .xyz files. Without one, ids are all .xyz stems, sorted.
    """
    xyz_path = Path(xyz_dir)
    xyz_stems = {p.stem for p in xyz_path.glob("*.xyz")}
    if not xyz_stems:
        raise SystemExit(f"No .xyz files found in {xyz_dir}")

    if properties:
        df = pd.read_csv(properties)
        if "catalyst_id" not in df.columns:
            raise SystemExit(f"{properties} has no 'catalyst_id' column")
        df["catalyst_id"] = df["catalyst_id"].astype(str)
        csv_ids = df["catalyst_id"].tolist()
        ids = [c for c in csv_ids if c in xyz_stems]      # preserve CSV order
        missing = [c for c in csv_ids if c not in xyz_stems]
        if missing:
            ex = ", ".join(missing[:3]) + (" …" if len(missing) > 3 else "")
            print(f"  {len(missing)} CSV row(s) have no .xyz and get NaN features: {ex}")
        if not ids:
            raise SystemExit("No catalyst_id in the CSV matches an .xyz filename.")
        return ids, [str(xyz_path / f"{c}.xyz") for c in ids], df

    ids = sorted(xyz_stems)
    return ids, [str(xyz_path / f"{c}.xyz") for c in ids], None


def build_feature_frame(
    ids: list[str], emb: np.ndarray, prefix: str
) -> tuple[pd.DataFrame, list[str]]:
    """Assemble a [catalyst_id, prefix000, prefix001, …] DataFrame from an
    [N, D] embedding matrix. Column index is zero-padded to a fixed width.
    Returns (dataframe, feature_column_names)."""
    d = emb.shape[1]
    width = max(3, len(str(d - 1)))
    cols = [f"{prefix}{i:0{width}d}" for i in range(d)]
    out = pd.DataFrame(emb, columns=cols)
    out.insert(0, "catalyst_id", ids)
    return out, cols


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--xyz-dir", required=True, help="Directory of <catalyst_id>.xyz files")
    p.add_argument("--properties", default=None,
                   help="Existing CSV to merge features into (keeps its columns, "
                        "e.g. targets). Omit to write catalyst_id + features only.")
    p.add_argument("--output", required=True, help="Output CSV path")
    p.add_argument("--model", default="mace_mp",
                   help="mace_mp | mace_off | path to a local .model checkpoint")
    p.add_argument("--pool", default="mean+metal", choices=["mean", "metal", "mean+metal"],
                   help="How per-atom embeddings are pooled per structure")
    p.add_argument("--device", default="cpu", help="cpu | cuda")
    p.add_argument("--pca", type=int, default=32,
                   help="Reduce the embedding to this many PCA components "
                        "(recommended so a GNN's data.features stays compact). "
                        "0 disables PCA and keeps the full embedding.")
    p.add_argument("--prefix", default="mace_", help="Feature column name prefix")
    p.add_argument("--transform", default=None,
                   help="Load a previously saved *_mace_transform.joblib and APPLY it "
                        "(for inference on new structures) instead of fitting a new one. "
                        "Overrides --model/--pool/--pca with the saved values.")
    args = p.parse_args()

    ids, xyz_paths, props_df = resolve_ids(args.xyz_dir, args.properties)
    print(f"Structures: {len(ids)}")

    # ── Apply a saved transform (inference) or fit a new one (training) ────────
    if args.transform:
        from joblib import load
        tf = load(args.transform)
        print(f"Applying saved transform: model={tf['model']} pool={tf['pool']} "
              f"pca={tf['pca'].n_components_ if tf['pca'] is not None else 'none'}")
        emb = compute_pretrained_embeddings(xyz_paths, model=tf["model"],
                                            pool=tf["pool"], device=args.device)
        if tf["pca"] is not None:
            emb = tf["pca"].transform(emb)
        prefix = tf["prefix"]
    else:
        print(f"Computing MACE embeddings: model={args.model} pool={args.pool} …")
        emb = compute_pretrained_embeddings(xyz_paths, model=args.model,
                                            pool=args.pool, device=args.device)
        print(f"Raw embedding: [{emb.shape[0]}, {emb.shape[1]}]")
        pca = None
        if args.pca and args.pca > 0:
            from sklearn.decomposition import PCA
            n_comp = int(min(args.pca, *emb.shape))
            pca = PCA(n_components=n_comp, random_state=42).fit(emb)
            emb = pca.transform(emb)
            var = float(pca.explained_variance_ratio_.sum())
            print(f"PCA → {n_comp} comps (explains {var:.1%} of variance)")
        prefix = args.prefix
        # Save the transform so new structures can be featurised identically.
        from joblib import dump
        tf_path = Path(args.output).with_name(Path(args.output).stem + "_mace_transform.joblib")
        dump({"model": args.model, "pool": args.pool, "pca": pca, "prefix": prefix}, tf_path)
        print(f"Saved transform → {tf_path}  (pass via --transform for inference)")

    feat_df, cols = build_feature_frame(ids, emb, prefix)

    # ── Merge into the properties CSV (or write features alone) ────────────────
    if props_df is not None:
        out_df = props_df.merge(feat_df, on="catalyst_id", how="left")
    else:
        out_df = feat_df
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(args.output, index=False)
    print(f"\nWrote {out_df.shape[0]} rows × {len(cols)} MACE features → {args.output}")

    print("\nAdd to your GNN config to fuse them (option 2):")
    print("data:")
    print(f"  properties_csv: {args.output}")
    print("  features:")
    for c in cols[:6]:
        print(f"    - {c}")
    if len(cols) > 6:
        print(f"    # … {len(cols)} columns total ({cols[0]} … {cols[-1]})")


if __name__ == "__main__":
    main()
