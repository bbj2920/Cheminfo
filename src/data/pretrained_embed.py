"""
Structure embeddings from a frozen pretrained MACE model.

For N ≤ ~200 catalysts, training a GNN encoder from scratch cannot work — the
sample-efficient alternative is to featurize each structure with a foundation
model pretrained on millions of DFT calculations, then fit a small-data model
(GPR / TabPFN / RF) on those embeddings.

Requires the optional dependency mace-torch:

    pip install mace-torch

Models
------
mace_off : MACE-OFF23 — organic/organometallic force field (default)
mace_mp  : MACE-MP-0 — materials project, full periodic table
<path>   : any local .model checkpoint

Pooling
-------
mean        : average of per-atom descriptors over all atoms
metal       : average over metal atoms only (d-block + lanthanides)
mean+metal  : concatenation of both (default — keeps the global fingerprint
              AND an undiluted view of the catalytic centre)
"""

from __future__ import annotations
import numpy as np
from ase.io import read

from .soap_features import metal_indices


def _load_calculator(model: str, device: str):
    try:
        from mace.calculators import mace_mp, mace_off, MACECalculator
    except ImportError:
        raise ImportError(
            "mace-torch is required for pretrained embeddings "
            "(data.descriptor: pretrained). Install with:\n"
            "    pip install mace-torch\n"
            "or switch back to data.descriptor: soap."
        )
    if model == "mace_off":
        return mace_off(model="medium", device=device, default_dtype="float64")
    if model == "mace_mp":
        return mace_mp(model="medium", device=device, default_dtype="float64")
    # Otherwise treat as a path to a local checkpoint
    return MACECalculator(model_paths=model, device=device, default_dtype="float64")


def compute_pretrained_embeddings(
    xyz_paths: list[str],
    model: str = "mace_off",
    pool: str = "mean+metal",
    device: str = "cpu",
) -> np.ndarray:
    """Compute one embedding vector per structure from a frozen MACE encoder.

    Returns
    -------
    X : [N_structures, D] float32 embedding matrix
        (D doubles when pool='mean+metal')
    """
    if pool not in ("mean", "metal", "mean+metal"):
        raise ValueError(f"pool must be 'mean', 'metal' or 'mean+metal'; got {pool!r}")

    calc = _load_calculator(model, device)
    rows = []
    for p in xyz_paths:
        atoms = read(p)
        # Per-atom invariant descriptors from the pretrained encoder [n_atoms, d]
        desc = np.asarray(calc.get_descriptors(atoms, invariants_only=True))

        parts = []
        if pool in ("mean", "mean+metal"):
            parts.append(desc.mean(axis=0))
        if pool in ("metal", "mean+metal"):
            idx = metal_indices(atoms)
            if not idx:
                print(f"  pretrained_embed: no metal atom in {p}; "
                      "using all-atom average for the metal slot")
                idx = list(range(len(atoms)))
            parts.append(desc[idx].mean(axis=0))
        rows.append(np.concatenate(parts))

    return np.stack(rows).astype(np.float32)
