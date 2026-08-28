"""
Compute SOAP (Smooth Overlap of Atomic Positions) descriptors using DScribe.

Used for the ML baseline models (Random Forest, XGBoost).
Species list is auto-detected from all xyz files in the dataset.
"""

from __future__ import annotations
from pathlib import Path
import numpy as np
from ase.io import read


def _all_species(xyz_paths: list[str]) -> list[str]:
    """Return sorted list of unique element symbols across all xyz files."""
    symbols = set()
    for p in xyz_paths:
        atoms = read(p)
        symbols.update(atoms.get_chemical_symbols())
    return sorted(symbols)


# d-block (Sc–Zn, Y–Cd, Hf–Hg) + lanthanides: the catalytic centres in
# organometallic complexes. Used by the metal-centered descriptor options.
METAL_Z = frozenset(
    list(range(21, 31)) + list(range(39, 49)) + list(range(57, 81))
)


def metal_indices(atoms) -> list[int]:
    """Indices of metal atoms (d-block + lanthanides) in an ASE Atoms object."""
    return [i for i, z in enumerate(atoms.get_atomic_numbers()) if z in METAL_Z]


def compute_soap_batch(
    xyz_paths: list[str],
    rcut: float = 6.0,
    nmax: int = 8,
    lmax: int = 6,
    sigma: float = 0.5,
    average: str = "inner",
    species: list[str] | None = None,
    n_jobs: int = 1,
    center: str = "all",
) -> np.ndarray:
    """Compute SOAP descriptors for a list of xyz files.

    Parameters
    ----------
    xyz_paths : list of paths to .xyz files
    rcut      : cutoff radius
    nmax      : number of radial basis functions
    lmax      : max angular momentum number
    sigma     : Gaussian broadening width
    average   : 'inner' → one descriptor per structure (averaged over centers)
    species   : element list; auto-detected if None
    n_jobs    : parallel workers for DScribe
    center    : 'all'   → average over every atom (whole-complex fingerprint)
                'metal' → average only over metal atoms (d-block + lanthanides).
                Recommended for organometallic catalysts: whole-complex
                averaging dilutes the catalytically relevant metal environment.

    Returns
    -------
    X : [N_structures, D] float32 descriptor matrix
    """
    try:
        from dscribe.descriptors import SOAP
    except ImportError:
        raise ImportError(
            "DScribe is required for SOAP descriptors. "
            "Install with: pip install dscribe"
        )

    if species is None:
        species = _all_species(xyz_paths)

    soap = SOAP(
        species=species,
        r_cut=rcut,
        n_max=nmax,
        l_max=lmax,
        sigma=sigma,
        average=average,
        periodic=False,
    )

    structures = [read(p) for p in xyz_paths]

    if center == "metal":
        # average='inner' averages over the centers passed here, so this yields
        # one metal-environment descriptor per structure.
        centers = []
        for p, atoms in zip(xyz_paths, structures):
            idx = metal_indices(atoms)
            if not idx:
                print(f"  SOAP(center=metal): no metal atom in {p}; "
                      "falling back to all-atom average for this structure")
                idx = list(range(len(atoms)))
            centers.append(idx)
        X = soap.create(structures, centers=centers, n_jobs=n_jobs)
    elif center == "all":
        X = soap.create(structures, n_jobs=n_jobs)
    else:
        raise ValueError(f"center must be 'all' or 'metal'; got {center!r}")
    return np.asarray(X).astype(np.float32)


def compute_soap_single(
    xyz_path: str,
    rcut: float = 6.0,
    nmax: int = 8,
    lmax: int = 6,
    sigma: float = 0.5,
    species: list[str] | None = None,
) -> np.ndarray:
    """Compute SOAP for a single xyz file."""
    return compute_soap_batch(
        [xyz_path], rcut=rcut, nmax=nmax, lmax=lmax, sigma=sigma, species=species
    )[0]
