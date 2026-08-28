"""
Build approximate xyz structures for literature CGC Ti catalysts.

Sources:
  PMC8694734  - 8 permethylindenyl CGC Ti (HTE Mw + 1-hexene mol%)
  PMC11644101 - 6 heteroatom-substituted CGC Ti (Mw only)

Strategy:
  1. Embed the FREE protonated ligand (no Ti) via RDKit ETKDGv3 + MMFF.
  2. Locate the 5-membered ring; compute centroid and ring-normal vector.
  3. Place Ti at centroid + 2.05 Ang along the ring normal (away from Si/N bridge).
  4. Append X-ligands (Cl, Me, CH2Ph, CH2SiMe3) at standard bond lengths,
     symmetrically fanned about the Ti-N axis.

Output: data/literature/xyz/<catalyst_id>.xyz
Note:   Pre-DFT approximate geometries. Run xTB or DFT opt before GNN training.
"""

from __future__ import annotations
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from pathlib import Path

from rdkit import Chem
from rdkit.Chem import AllChem
from ase import Atoms
from ase.io import write as ase_write

OUT_DIR = Path(__file__).parent.parent / "data" / "literature" / "xyz"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# RDKit helpers
# ---------------------------------------------------------------------------

def embed_ligand(smiles: str) -> Chem.Mol:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"RDKit could not parse SMILES: {smiles!r}")
    mol = Chem.AddHs(mol)
    p = AllChem.ETKDGv3()
    p.randomSeed = 42
    p.maxIterations = 2000
    if AllChem.EmbedMolecule(mol, p) == -1:
        AllChem.EmbedMolecule(mol, AllChem.ETKDG())
    props = AllChem.MMFFGetMoleculeProperties(mol)
    ff = AllChem.MMFFGetMoleculeForceField(mol, props) if props else None
    if ff is not None:
        ff.Minimize(maxIts=2000)
    else:
        AllChem.UFFOptimizeMolecule(mol, maxIters=2000)
    return mol


def mol_positions(mol: Chem.Mol) -> np.ndarray:
    return np.array(mol.GetConformer().GetPositions())


def mol_symbols(mol: Chem.Mol) -> list[str]:
    return [a.GetSymbol() for a in mol.GetAtoms()]


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------

def ring_centroid_normal(positions: np.ndarray):
    centroid = positions.mean(axis=0)
    _, _, Vt = np.linalg.svd(positions - centroid)
    return centroid, Vt[-1]          # smallest singular vector = ring normal


def find_cp5_indices(mol: Chem.Mol) -> list[int]:
    """Return heavy-atom indices of the 5-membered all-carbon ring."""
    ri = mol.GetRingInfo()
    five_rings = [list(r) for r in ri.AtomRings() if len(r) == 5]
    all_c = [r for r in five_rings
             if all(mol.GetAtomWithIdx(i).GetSymbol() == 'C' for i in r)]
    if all_c:
        return all_c[0]
    if five_rings:
        return five_rings[0]
    raise RuntimeError("No 5-membered ring found in SMILES.")


def place_x_ligands(ti_pos, n_pos, ring_normal, x_groups, bond_lengths):
    """
    Fan n X-ligands symmetrically around Ti on the hemisphere opposite the Cp ring.
    The Cl-Ti-Cl angle is ~104 deg; both Cl sit ~52 deg off the ring normal.
    """
    n_dir = n_pos - ti_pos
    n_dir /= np.linalg.norm(n_dir)

    perp = np.cross(ring_normal, n_dir)
    if np.linalg.norm(perp) < 1e-6:
        perp = np.cross(ring_normal, [1.0, 0.0, 0.0])
    perp /= np.linalg.norm(perp)

    n_x = len(x_groups)
    half_ang = np.radians(52)
    result = []
    for k, (xg, bl) in enumerate(zip(x_groups, bond_lengths)):
        phi = np.radians(k * 360 / n_x)
        eq = np.cos(phi) * perp + np.sin(phi) * np.cross(ring_normal, perp)
        direction = np.cos(half_ang) * (-ring_normal) + np.sin(half_ang) * eq
        direction /= np.linalg.norm(direction)
        result.append((xg, ti_pos + bl * direction))
    return result


def methyl_atoms(center, direction, r_cc=2.10):
    """Add a methyl group: one C at center+r_cc*direction, three H around it."""
    direction = direction / np.linalg.norm(direction)
    c_pos = center + r_cc * direction
    perp = np.cross(direction, [0.0, 0.0, 1.0])
    if np.linalg.norm(perp) < 0.1:
        perp = np.cross(direction, [0.0, 1.0, 0.0])
    perp /= np.linalg.norm(perp)
    tet = np.radians(109.5)
    atoms = [('C', c_pos)]
    for i in range(3):
        phi = np.radians(120 * i)
        eq = np.cos(phi) * perp + np.sin(phi) * np.cross(direction, perp)
        h_dir = np.cos(np.pi - tet) * direction + np.sin(np.pi - tet) * eq
        h_dir /= np.linalg.norm(h_dir)
        atoms.append(('H', c_pos + 1.09 * h_dir))
    return atoms


# ---------------------------------------------------------------------------
# Per-X-group bond length and atom builder
# ---------------------------------------------------------------------------

X_BOND_LENGTHS = {
    'Cl':        2.33,
    'Me':        2.10,
    'CH2Ph':     2.13,
    'CH2SiMe3':  2.13,
}

def x_atoms(xg: str, ti_pos: np.ndarray, direction: np.ndarray):
    """Return list of (symbol, position) for one X ligand at the anchor position."""
    anchor = ti_pos + X_BOND_LENGTHS[xg] * (direction / np.linalg.norm(direction))
    if xg == 'Cl':
        return [('Cl', anchor)]
    elif xg == 'Me':
        return methyl_atoms(ti_pos, direction, r_cc=X_BOND_LENGTHS['Me'])
    elif xg in ('CH2Ph', 'CH2SiMe3'):
        # Truncated to the methylene C only (side chain omitted for brevity)
        return [('C', anchor)]
    return [('C', anchor)]


# ---------------------------------------------------------------------------
# Core builder
# ---------------------------------------------------------------------------

def build_and_save(catalyst_id: str, smiles: str, x_groups: list[str],
                   ti_cp_dist: float = 2.05) -> None:
    print(f"  {catalyst_id} ...", end=" ", flush=True)

    lig = embed_ligand(smiles)
    pos = mol_positions(lig)
    sym = mol_symbols(lig)

    cp_idx = find_cp5_indices(lig)
    centroid, normal = ring_centroid_normal(pos[cp_idx])

    # Orient normal away from Si (which is on the same side as the N arm)
    si_idx = next(i for i, a in enumerate(lig.GetAtoms()) if a.GetSymbol() == 'Si')
    if np.dot(normal, pos[si_idx] - centroid) > 0:
        normal = -normal

    ti_pos = centroid + ti_cp_dist * normal

    # N position (for X-ligand orientation)
    n_idx = next(i for i, a in enumerate(lig.GetAtoms())
                 if a.GetSymbol() == 'N' and i not in cp_idx)
    n_pos = pos[n_idx]

    # Build X-ligand anchor positions
    bond_lens = [X_BOND_LENGTHS[xg] for xg in x_groups]
    anchors = place_x_ligands(ti_pos, n_pos, normal, x_groups, bond_lens)

    extra: list[tuple[str, np.ndarray]] = []
    for xg, anchor_pos in anchors:
        direction = anchor_pos - ti_pos
        extra += x_atoms(xg, ti_pos, direction)

    all_sym = sym + ['Ti'] + [s for s, _ in extra]
    all_pos = np.vstack([pos, [ti_pos]] + [[p] for _, p in extra])

    ase_write(str(OUT_DIR / f"{catalyst_id}.xyz"),
              Atoms(symbols=all_sym, positions=all_pos))
    print(f"OK ({len(all_sym)} atoms)")


# ---------------------------------------------------------------------------
# Catalyst SMILES definitions
# ---------------------------------------------------------------------------
# Free protonated ligand (sp3 at C1, no Ti).
# Indenyl core: 4-methyls at C2, C3, C4, C7 (simplified C9Me5 approximation).
# Exact methyl positions from paper SI unavailable; connectivity is correct.

# Permethylindene (C1 sp3 quaternary + 4 methyls on ring): 1,2,3,4,7-pentamethyl-1H-indene
# C1(Me)(Si-bridge) - C2(Me) = C3(Me) - C3a(arom) - C4(Me) - C5 - C6 - C7(Me) - C7a(arom, closes to C1)
_IND_NtBu      = "[C@@]1(C)([Si](C)(C)NC(C)(C)C)C(C)=C(C)c2c(C)ccc(C)c21"
_IND_NtBu_3Et  = "[C@@]1(C)([Si](C)(C)NC(C)(C)C)C(C)=C(CC)c2c(C)ccc(C)c21"
_IND_NiPr      = "[C@@]1(C)([Si](C)(C)NC(C)C)C(C)=C(C)c2c(C)ccc(C)c21"
_IND_NnBu      = "[C@@]1(C)([Si](C)(C)NCCCC)C(C)=C(C)c2c(C)ccc(C)c21"

# Tetramethylcyclopentadienyl (C1 sp3 + 4 ring methyls)
_CP4_NtBu      = "[C@@H]1([Si](C)(C)NC(C)(C)C)C(C)=C(C)C(C)=C1C"
# Unsubstituted indenyl (C1 sp3 + H, no methyls on benzene)
_IND0_NtBu     = "[C@@H]1([Si](C)(C)NC(C)(C)C)C=Cc2ccccc21"
# Heteroatom-substituted Cp variants (OEt, NMe2, OMe, pyrrolidinyl at C3 of Cp ring)
_CP_OEt_NtBu   = "[C@@H]1([Si](C)(C)NC(C)(C)C)C(C)=C(C)C(OCC)=C1C"
_CP_NMe2_NtBu  = "[C@@H]1([Si](C)(C)NC(C)(C)C)C(C)=C(C)C(N(C)C)=C1C"
_CP_OMe_NtBu   = "[C@@H]1([Si](C)(C)NC(C)(C)C)C(C)=C(C)C(OC)=C1C"
_CP_NC4H8_NtBu = "[C@@H]1([Si](C)(C)NC(C)(C)C)C(C)=C(C)C(N2CCCC2)=C1C"

# (catalyst_id, smiles, x_groups)
CGC_HTE = [
    ("CGC_HTE_1", _IND_NtBu,     ["Cl",       "Cl"]),
    ("CGC_HTE_2", _IND_NtBu,     ["Me",        "Me"]),
    ("CGC_HTE_3", _IND_NtBu,     ["CH2Ph",    "CH2Ph"]),
    ("CGC_HTE_4", _IND_NtBu,     ["CH2SiMe3", "CH2SiMe3"]),
    ("CGC_HTE_5", _IND_NtBu,     ["Cl",       "CH2SiMe3"]),
    ("CGC_HTE_6", _IND_NtBu_3Et, ["Cl",        "Cl"]),
    ("CGC_HTE_7", _IND_NiPr,     ["Cl",        "Cl"]),
    ("CGC_HTE_8", _IND_NnBu,     ["Cl",        "Cl"]),
]

CGC_HA = [
    ("CGC_HA_1", _CP4_NtBu,      ["Cl", "Cl"]),
    ("CGC_HA_2", _IND0_NtBu,     ["Cl", "Cl"]),
    ("CGC_HA_3", _CP_OEt_NtBu,   ["Cl", "Cl"]),
    ("CGC_HA_4", _CP_NMe2_NtBu,  ["Cl", "Cl"]),
    ("CGC_HA_5", _CP_OMe_NtBu,   ["Cl", "Cl"]),
    ("CGC_HA_6", _CP_NC4H8_NtBu, ["Cl", "Cl"]),
]


def main():
    print(f"Output directory: {OUT_DIR}\n")
    failed = []

    print("=== PMC8694734: Permethylindenyl CGC Ti (HTE) ===")
    for args in CGC_HTE:
        try:
            build_and_save(*args)
        except Exception as e:
            print(f"FAILED: {e}")
            failed.append((args[0], str(e)))

    print("\n=== PMC11644101: Heteroatom-substituted CGC Ti ===")
    for args in CGC_HA:
        try:
            build_and_save(*args)
        except Exception as e:
            print(f"FAILED: {e}")
            failed.append((args[0], str(e)))

    n_total = len(CGC_HTE) + len(CGC_HA)
    print(f"\nDone. {n_total - len(failed)}/{n_total} structures written to {OUT_DIR}")
    if failed:
        print("Failed structures:")
        for cid, msg in failed:
            print(f"  {cid}: {msg}")

    print("""
IMPORTANT — these are approximate pre-DFT geometries:
  * Organic ligand: RDKit ETKDGv3 + MMFF optimisation
  * Ti: placed 2.05 Ang above Cp centroid (ring normal)
  * X ligands: placed at standard bond lengths (Cl 2.33, C 2.10 Ang)
  * CH2Ph / CH2SiMe3 side-chains truncated to first C (anchor only)
  * No eta5 bond in graph — GNN builds edges from 3D cutoff, which covers
    all Ti-Cp C distances at the ~2.4-2.6 Ang range

Recommended next step: xTB geometry optimisation
    xtb data/literature/xyz/<id>.xyz --opt --charge 0 --uhf 0
or DFT single-point in Gaussian / ORCA before GNN training.
""")


if __name__ == "__main__":
    main()
