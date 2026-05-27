"""
Converts xyz files to PyTorch Geometric Data objects for GNN models.

All GNN models (SchNet, DimeNet++, CGCNN, D-MPNN) use the same Data object:
  z         : [N] long   - atomic numbers
  pos       : [N, 3]     - 3D positions (Angstroms)
  x         : [N, 14]    - hand-crafted atom features (for CGCNN / D-MPNN)
  edge_index: [2, E]     - directed edges (both directions, cutoff-based)
  edge_attr : [E, G]     - Gaussian basis expansion of distances (for CGCNN / D-MPNN)
  edge_len  : [E]        - raw scalar distances
  edge_vec  : [E, 3]     - unit displacement vectors src→dst
  rev_idx   : [E]        - reverse edge index (for D-MPNN exclusion trick)
"""

import warnings
import numpy as np
from ase.io import read
from ase.neighborlist import neighbor_list
from ase.data import covalent_radii, atomic_masses

# ---------------------------------------------------------------------------
# Atom-level properties
# ---------------------------------------------------------------------------

# Pauling electronegativities for Z = 1..96 (0.0 = not available)
_EN_VALUES = [
    0, 2.20, 0, 0.98, 1.57, 2.04, 2.55, 3.04, 3.44, 3.98, 0,
    0.93, 1.31, 1.61, 1.90, 2.19, 2.58, 3.16, 0, 0.82, 1.00,
    1.36, 1.54, 1.63, 1.66, 1.55, 1.83, 1.88, 1.91, 1.90, 1.65,
    1.81, 2.01, 2.18, 2.55, 2.96, 3.00, 0.82, 0.95, 1.22, 1.33,
    1.60, 2.16, 1.90, 2.20, 2.28, 2.20, 1.93, 1.69, 1.78, 1.96,
    2.05, 2.10, 2.66, 2.60, 0.79, 0.89, 1.10, 1.12, 1.13, 1.14,
    1.13, 1.17, 1.20, 1.20, 1.10, 1.22, 1.23, 1.24, 1.25, 1.10,
    1.27, 1.30, 1.50, 2.36, 1.90, 2.20, 2.20, 2.28, 2.54, 2.00,
    1.62, 2.33, 2.02, 2.00, 2.20, 2.60, 0.79, 0.89, 1.10, 1.30,
    1.50, 1.38, 1.36, 1.28, 1.30, 1.30,
]
_EN = np.array(_EN_VALUES + [0.0] * (120 - len(_EN_VALUES)), dtype=np.float32)

_S_BLOCK = {1, 2, 3, 4, 11, 12, 19, 20, 37, 38, 55, 56, 87, 88}
_P_BLOCK = {5, 6, 7, 8, 9, 10, 13, 14, 15, 16, 17, 18,
            31, 32, 33, 34, 35, 36, 49, 50, 51, 52, 53, 54,
            81, 82, 83, 84, 85, 86}
_F_BLOCK = set(range(58, 72)) | set(range(90, 104))

_PERIOD_ENDS = [2, 10, 18, 36, 54, 86, 118]

ATOM_FEAT_DIM = 14  # 7 (period) + 4 (block) + 3 (EN, cov_r, log_mass)

# Bump this when xyz_to_data output changes so the graph cache is invalidated.
FEATURIZE_VERSION = 2


def _period(Z: int) -> int:
    for p, end in enumerate(_PERIOD_ENDS, 1):
        if Z <= end:
            return p
    return 7


def _block_onehot(Z: int):
    # [S, P, D, F]
    if Z in _S_BLOCK:
        return [1, 0, 0, 0]
    if Z in _P_BLOCK:
        return [0, 1, 0, 0]
    if Z in _F_BLOCK:
        return [0, 0, 0, 1]
    return [0, 0, 1, 0]  # d-block transition metal


def atom_features(atomic_numbers: np.ndarray) -> np.ndarray:
    """Return [N, ATOM_FEAT_DIM] float32 feature matrix."""
    rows = []
    for Z in atomic_numbers.tolist():
        period_oh = [1 if p == _period(Z) else 0 for p in range(1, 8)]
        block_oh = _block_onehot(Z)
        en = float(_EN[Z]) / 4.0            # scale to ~[0,1]
        cov_r = float(covalent_radii[Z]) / 2.5
        mass = float(atomic_masses[Z])
        log_m = np.log1p(mass) / np.log(240.0)  # ~[0,1] (U≈238)
        rows.append(period_oh + block_oh + [en, cov_r, log_m])
    return np.array(rows, dtype=np.float32)


# ---------------------------------------------------------------------------
# Edge features
# ---------------------------------------------------------------------------

def gaussian_basis(
    distances: np.ndarray,
    d_min: float = 0.0,
    d_max: float = 8.0,
    n_centers: int = 64,
) -> np.ndarray:
    """Expand [E] distances → [E, n_centers] Gaussian smearing."""
    centers = np.linspace(d_min, d_max, n_centers)
    width = (d_max - d_min) / max(n_centers - 1, 1)
    return np.exp(-((distances[:, None] - centers[None, :]) ** 2) / (2 * width ** 2)).astype(
        np.float32
    )


# ---------------------------------------------------------------------------
# Triplet indices for DimeNet++ (angle interactions)
# ---------------------------------------------------------------------------

def compute_triplets(
    src: np.ndarray,
    dst: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Build triplet index arrays from a directed edge list.

    For each directed edge e = (src[e] → dst[e]), finds all edges
    f = (src[f] → dst[f]) where dst[f] == src[e] and src[f] != dst[e].
    The triplet is src[f] → src[e] → dst[e], with the angle at src[e].

    Returns
    -------
    idx_kj : int64 [T]  edge indices of the incoming k→i edges
    idx_ji : int64 [T]  edge indices of the outgoing i→j edges
    """
    n_edges = len(src)

    # incoming[node] = list of edge indices whose dst == node
    incoming: dict[int, list[int]] = {}
    for e in range(n_edges):
        d = int(dst[e])
        if d not in incoming:
            incoming[d] = []
        incoming[d].append(e)

    kj_list: list[int] = []
    ji_list: list[int] = []
    for e_ji in range(n_edges):
        mid = int(src[e_ji])  # middle (angle) atom
        out = int(dst[e_ji])  # outgoing atom
        for e_ki in incoming.get(mid, []):
            if int(src[e_ki]) != out:  # exclude back-edge
                kj_list.append(e_ki)
                ji_list.append(e_ji)

    return (
        np.array(kj_list, dtype=np.int64),
        np.array(ji_list, dtype=np.int64),
    )


# ---------------------------------------------------------------------------
# Main conversion function
# ---------------------------------------------------------------------------

def xyz_to_data(
    xyz_path: str,
    cutoff: float = 6.0,
    n_gaussians: int = 64,
    y: "np.ndarray | None" = None,
    name: str = "",
):
    """Convert one xyz file to a unified PyG Data object.

    Parameters
    ----------
    xyz_path    : path to .xyz file
    cutoff      : neighbour cutoff in Angstroms
    n_gaussians : number of Gaussian basis functions for edge features
    y           : [n_targets] float target property values (NaN for missing)
    name        : catalyst identifier string
    """
    import torch
    from torch_geometric.data import Data

    atoms = read(xyz_path)
    Z = atoms.get_atomic_numbers()
    pos_np = atoms.get_positions()

    src, dst, D_vecs = neighbor_list("ijD", atoms, cutoff)
    distances = np.linalg.norm(D_vecs, axis=1)

    if len(src) == 0:
        warnings.warn(
            f"No edges found for {xyz_path} with cutoff={cutoff}Å. "
            "Consider increasing --cutoff in the config."
        )
        src = np.array([0, 0], dtype=np.int32)
        dst = np.array([0, 0], dtype=np.int32)
        distances = np.array([0.0, 0.0], dtype=np.float32)
        D_vecs = np.zeros((2, 3), dtype=np.float32)

    # Build reverse-edge lookup for D-MPNN
    edge_map = {(int(i), int(j)): k for k, (i, j) in enumerate(zip(src, dst))}
    rev_idx = np.array(
        [edge_map.get((int(j), int(i)), k) for k, (i, j) in enumerate(zip(src, dst))],
        dtype=np.int64,
    )

    edge_gauss = gaussian_basis(distances, d_min=0.0, d_max=cutoff, n_centers=n_gaussians)
    unit_vecs = D_vecs / (distances[:, None] + 1e-8)

    idx_kj, idx_ji = compute_triplets(src, dst)

    data = Data(
        z=torch.from_numpy(Z).long(),
        pos=torch.tensor(pos_np, dtype=torch.float),
        x=torch.tensor(atom_features(Z), dtype=torch.float),
        edge_index=torch.from_numpy(np.stack([src, dst]).astype(np.int64)),
        edge_attr=torch.tensor(edge_gauss, dtype=torch.float),
        edge_len=torch.tensor(distances, dtype=torch.float),
        edge_vec=torch.tensor(unit_vecs.astype(np.float32), dtype=torch.float),
        rev_idx=torch.tensor(rev_idx, dtype=torch.long),
        idx_kj=torch.from_numpy(idx_kj),
        idx_ji=torch.from_numpy(idx_ji),
        num_nodes=len(Z),
        name=name,
    )
    if y is not None:
        data.y = torch.tensor(y, dtype=torch.float)
    return data
