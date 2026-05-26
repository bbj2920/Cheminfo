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


def compute_soap_batch(
    xyz_paths: list[str],
    rcut: float = 6.0,
    nmax: int = 8,
    lmax: int = 6,
    sigma: float = 0.5,
    average: str = "inner",
    species: list[str] | None = None,
    n_jobs: int = 1,
) -> np.ndarray:
    """Compute SOAP descriptors for a list of xyz files.

    Parameters
    ----------
    xyz_paths : list of paths to .xyz files
    rcut      : cutoff radius
    nmax      : number of radial basis functions
    lmax      : max angular momentum number
    sigma     : Gaussian broadening width
    average   : 'inner' → one descriptor per structure (averaged over atoms)
    species   : element list; auto-detected if None
    n_jobs    : parallel workers for DScribe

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
    X = soap.create(structures, n_jobs=n_jobs)
    return X.astype(np.float32)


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
