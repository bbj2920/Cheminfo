"""
Turn inverse-design candidates into starting structures for manual refinement.

`scripts/inverse_design.py` writes `candidates.json` containing only an *elemental
composition* per candidate (e.g. {"C": 12, "H": 20, "Rh": 1}) -- no bonds and no
geometry. A composition does not define a unique molecule, and this VAE does not
produce trustworthy connectivity (its edge head is untrained), so there is no way
to auto-generate a correct 3D structure.

This script does the small, reliable part: for each candidate it emits
  * the chemical formula (Hill notation), and
  * a rough `.xyz` with the atoms placed on a loose 3D grid (no overlaps),
plus a `summary.csv` listing formula and predicted properties.

The `.xyz` files are NOT physically meaningful geometries -- they are scaffolds to
open in Avogadro / GaussView, where you set the correct connectivity and then run a
DFT geometry optimisation before using the structure.

Usage:
    python scripts/build_structures.py \\
        --candidates results/inverse_design/candidates.json \\
        --output-dir results/inverse_design/structures \\
        --spacing 2.0
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import csv
import json
import math
from pathlib import Path


def hill_formula(composition: dict[str, int]) -> str:
    """Composition dict -> Hill-notation formula string (C, H, then alphabetical)."""
    comp = {el: int(n) for el, n in composition.items() if int(n) > 0}

    def token(el: str) -> str:
        n = comp[el]
        return el if n == 1 else f"{el}{n}"

    order: list[str] = []
    if "C" in comp:
        order.append("C")
        if "H" in comp:
            order.append("H")
        order += sorted(el for el in comp if el not in ("C", "H"))
    else:
        order += sorted(comp)  # H is alphabetised when no carbon present
    return "".join(token(el) for el in order)


def grid_positions(n: int, spacing: float) -> list[tuple[float, float, float]]:
    """Return n points on a cubic grid centred at the origin, spaced `spacing` Å."""
    side = max(1, math.ceil(round(n, 6) ** (1.0 / 3.0)))
    pts: list[tuple[float, float, float]] = []
    offset = (side - 1) * spacing / 2.0
    for idx in range(n):
        ix = idx % side
        iy = (idx // side) % side
        iz = idx // (side * side)
        pts.append((ix * spacing - offset,
                    iy * spacing - offset,
                    iz * spacing - offset))
    return pts


def composition_to_atoms(composition: dict[str, int]) -> list[str]:
    """Expand a composition dict into a flat list of element symbols (Hill order)."""
    comp = {el: int(n) for el, n in composition.items() if int(n) > 0}
    ordered_elems: list[str] = []
    if "C" in comp:
        ordered_elems.append("C")
        if "H" in comp:
            ordered_elems.append("H")
        ordered_elems += sorted(el for el in comp if el not in ("C", "H"))
    else:
        ordered_elems += sorted(comp)
    atoms: list[str] = []
    for el in ordered_elems:
        atoms += [el] * comp[el]
    return atoms


def write_xyz(path: Path, symbols: list[str], positions: list[tuple[float, float, float]],
              comment: str) -> None:
    lines = [str(len(symbols)), comment]
    for sym, (x, y, z) in zip(symbols, positions):
        lines.append(f"{sym:<2s} {x:12.6f} {y:12.6f} {z:12.6f}")
    path.write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(
        description="Build starting .xyz scaffolds from inverse-design candidates.json")
    parser.add_argument("--candidates", default="results/inverse_design/candidates.json",
                        help="Path to candidates.json produced by inverse_design.py")
    parser.add_argument("--output-dir", default=None,
                        help="Where to write .xyz files and summary.csv "
                             "(default: <candidates dir>/structures)")
    parser.add_argument("--spacing", type=float, default=2.0,
                        help="Grid spacing in Å for the placeholder geometry (default 2.0)")
    args = parser.parse_args()

    cand_path = Path(args.candidates)
    with open(cand_path) as f:
        data = json.load(f)

    targets_dict = data.get("targets", {})
    candidates = data.get("candidates", [])
    if not candidates:
        print(f"No candidates found in {cand_path}")
        return

    out = Path(args.output_dir) if args.output_dir else cand_path.parent / "structures"
    out.mkdir(parents=True, exist_ok=True)

    # Property keys = any candidate field that isn't bookkeeping
    skip = {"candidate", "composition", "latent"}
    prop_keys = [k for k in candidates[0] if k not in skip]

    summary_rows = []
    print(f"Requested targets: {targets_dict}")
    print(f"{'#':>3}  {'formula':<20} {'#atoms':>6}  predicted properties")
    print("-" * 70)

    for cand in candidates:
        idx = cand.get("candidate")
        composition = cand.get("composition", {})
        symbols = composition_to_atoms(composition)
        formula = hill_formula(composition)
        n_atoms = len(symbols)

        if n_atoms == 0:
            print(f"{idx:>3}  (empty composition — skipped)")
            continue

        positions = grid_positions(n_atoms, args.spacing)
        prop_str = "  ".join(f"{k}={cand.get(k):.4g}" for k in prop_keys)
        comment = (f"candidate {idx} | formula {formula} | {prop_str} | "
                   f"PLACEHOLDER geometry — set connectivity and DFT-optimise")

        xyz_path = out / f"candidate_{idx:03d}.xyz"
        write_xyz(xyz_path, symbols, positions, comment)

        print(f"{idx:>3}  {formula:<20} {n_atoms:>6}  {prop_str}")
        row = {"candidate": idx, "formula": formula, "n_atoms": n_atoms,
               "xyz_file": xyz_path.name}
        row.update({k: cand.get(k) for k in prop_keys})
        summary_rows.append(row)

    summary_path = out / "summary.csv"
    with open(summary_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    print("-" * 70)
    print(f"Wrote {len(summary_rows)} structures to {out}/")
    print(f"Summary: {summary_path}")
    print("\nNOTE: the .xyz files are placeholder geometries (atoms on a grid), not")
    print("physically valid structures. Open each in Avogadro/GaussView, set the")
    print("correct bonds, then run a DFT geometry optimisation before use.")


if __name__ == "__main__":
    main()
