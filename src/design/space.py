"""Parse a design-space YAML and enumerate candidate specifications.

A scaffold in ``design_space.yaml`` mixes fixed scalars with variable lists; this
module expands the Cartesian product of every list-valued axis (metal, oxidation
state, spin, and each ligand slot) into a flat list of fully-resolved spec dicts.

Each emitted spec has the shape::

    {
      "scaffold": "metallocene",
      "metal":    "Ti",
      "oxstate":  4,
      "spin":     1,
      "geometry": "thd",
      "coord":    4,
      "ligands":  [ {"lig": "cp", "connect": None, "label": "cp"}, ... ],
      "ligand_labels": ["cp", "cp", "cl", "cl"],
      "ff":       "uff",
      "id":       "metallocene_Ti_ox4_sp1_cp-cp-cl-cl",
    }

A ligand slot in the YAML may be:
  * a string  ``cl``                       -> molSimplify dictionary ligand
  * ``{name: cl}``                          -> dictionary ligand (explicit form)
  * ``{smiles: "c1ccncc1", connect: [1], label: py}``
        -> custom SMILES ligand; ``connect`` lists the 1-indexed donor atom(s)
           passed to molSimplify's ``-smicat``. ``label`` (optional) is used in
           candidate IDs.
A *list* of any of the above makes the slot a variable axis.
"""

from __future__ import annotations

import itertools
import re
from pathlib import Path

import yaml


def _as_options(value) -> list:
    """A list value is a variable axis; a scalar is a single fixed option."""
    if isinstance(value, (list, tuple)):
        return list(value)
    return [value]


def _slug(text: str) -> str:
    """Filesystem/id-safe token."""
    return re.sub(r"[^A-Za-z0-9]+", "", str(text))


def _make_id(scaffold: str, metal, oxstate, spin, labels: list) -> str:
    lig_part = "-".join(_slug(l) for l in labels)
    return f"{scaffold}_{_slug(metal)}_ox{oxstate}_sp{spin}_{lig_part}"


def _normalize_ligand(item) -> dict:
    """Turn a YAML ligand entry into {lig, connect, label}.

    ``lig``     : string passed to molSimplify's -lig (dictionary name or SMILES)
    ``connect`` : list of 1-indexed donor atoms for -smicat (None for dict ligands)
    ``label``   : short token used in candidate IDs
    """
    if isinstance(item, str):
        return {"lig": item, "connect": None, "label": item}
    if isinstance(item, dict):
        if "smiles" in item:
            smiles = str(item["smiles"])
            connect = item.get("connect")
            if connect is not None and not isinstance(connect, (list, tuple)):
                connect = [connect]
            label = str(item.get("label") or _slug(smiles)[:10] or "lig")
            return {"lig": smiles, "connect": list(connect) if connect else None, "label": label}
        if "name" in item:
            name = str(item["name"])
            return {"lig": name, "connect": None, "label": name}
    raise ValueError(
        f"Invalid ligand entry {item!r}: expected a name string, {{name: ...}}, "
        "or {smiles: ..., connect: [...]}"
    )


def load_design_space(path: str | Path) -> tuple[dict, list[dict]]:
    """Return (defaults, scaffolds) from the YAML file."""
    with open(path) as f:
        spec = yaml.safe_load(f) or {}
    return spec.get("defaults", {}) or {}, spec.get("scaffolds", []) or []


def enumerate_specs(path: str | Path) -> list[dict]:
    """Expand every scaffold into fully-resolved candidate specs."""
    defaults, scaffolds = load_design_space(path)
    default_ff = defaults.get("ff", "uff")
    default_spin = defaults.get("spin", 1)

    specs: list[dict] = []
    for sc in scaffolds:
        name = sc["name"]
        geometry = sc["geometry"]
        coord = int(sc["coord"])
        ff = sc.get("ff", default_ff)

        metal_opts = _as_options(sc["metal"])
        ox_opts = _as_options(sc.get("oxstate", 0))
        spin_opts = _as_options(sc.get("spin", default_spin))
        ligand_slots = [_as_options(slot) for slot in sc.get("ligands", [])]

        for combo in itertools.product(metal_opts, ox_opts, spin_opts, *ligand_slots):
            metal, oxstate, spin = combo[0], combo[1], combo[2]
            ligands = [_normalize_ligand(x) for x in combo[3:]]
            labels = [l["label"] for l in ligands]
            specs.append({
                "scaffold": name,
                "metal": metal,
                "oxstate": int(oxstate),
                "spin": int(spin),
                "geometry": geometry,
                "coord": coord,
                "ligands": ligands,
                "ligand_labels": labels,
                "ff": ff,
                "id": _make_id(name, metal, oxstate, spin, labels),
            })
    return specs


def count_specs(path: str | Path) -> int:
    """Total number of candidates the design space expands to."""
    return len(enumerate_specs(path))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Preview a design space")
    parser.add_argument("design_space", nargs="?", default="configs/design_space.yaml")
    parser.add_argument("--show", type=int, default=10, help="print first N specs")
    args = parser.parse_args()

    specs = enumerate_specs(args.design_space)
    print(f"{args.design_space}: {len(specs)} candidate(s)")
    for s in specs[: args.show]:
        print(f"  {s['id']:50s} {s['metal']}({s['oxstate']}) {s['geometry']} {s['ligand_labels']}")
    if len(specs) > args.show:
        print(f"  ... and {len(specs) - args.show} more")
