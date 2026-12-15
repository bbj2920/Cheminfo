"""Build a 3D organometallic structure from a spec using molSimplify.

We drive molSimplify through its Python API ``startgen_pythonic`` (run in an
isolated subprocess so we keep a build timeout and avoid molSimplify's global
state / chdir side-effects leaking into the screening process). The classic
``molsimplify`` console script is NOT used: in recent builds it delegates to a
rewritten "smart-generation" CLI whose argument bridge is broken.

``startgen_pythonic`` takes a dict of the same ``-flag`` keys the CLI documents
(``-core``, ``-lig``, ``-ligocc``, ``-geometry`` …) and writes the structure into
``-rundir/<name>/<name>/<name>.xyz``; we locate it by globbing.

molSimplify must be installed in the same environment that runs this module.

Spec fields consumed (see src/design/space.py):
  metal, oxstate, spin, coord, geometry, ligands (list of {lig,connect,label}), ff, id
"""

from __future__ import annotations

import glob
import json
import os
import shutil
import subprocess
import sys
import tempfile
from collections import OrderedDict
from pathlib import Path


class BuilderError(RuntimeError):
    """Raised when molSimplify fails to produce a structure."""


# Snippet executed in the build subprocess: read the input dict and generate.
_RUNNER = (
    "import json,sys;"
    "from molSimplify.Scripts.generator import startgen_pythonic;"
    "startgen_pythonic(json.load(open(sys.argv[1])), write=True)"
)


def _aggregate_ligands(lig_strings: list[str]) -> tuple[list[str], list[int]]:
    """Collapse a flat ligand-name list into (unique names, occurrences), order-preserving.

    molSimplify expects `-lig a,b` with matching `-ligocc n_a,n_b`.
    """
    occ: "OrderedDict[str, int]" = OrderedDict()
    for lig in lig_strings:
        occ[lig] = occ.get(lig, 0) + 1
    return list(occ.keys()), list(occ.values())


def _smicat_token(ligands: list[dict]) -> str:
    """Build the molSimplify -smicat value for the custom (SMILES) ligands.

    molSimplify expects connection atoms only for the SMILES ligands, in the
    order they appear in -lig (dictionary ligands have predefined donors and are
    skipped). Per `molsimplify -h`, the form is a nested list such as
    ``[[1,4],[2,5]]`` — one inner bracket per SMILES ligand.
    """
    inner = [
        "[" + ",".join(str(int(i)) for i in lig["connect"]) + "]"
        for lig in ligands
        if lig.get("connect")
    ]
    return "[" + ",".join(inner) + "]"


def build_input_dict(spec: dict, rundir: str | Path) -> dict:
    """Construct the molSimplify input dict for a spec (pure; testable).

    ``spec['ligands']`` is a list of normalized ligand dicts (see space.py):
    ``{lig, connect, label}``. When no ligand has a connection atom we aggregate
    duplicates into -lig/-ligocc. When any custom SMILES ligand specifies
    ``connect``, we keep one -lig entry per slot so the -smicat brackets line up.
    """
    ligands = spec["ligands"]
    has_custom = any(l.get("connect") for l in ligands)

    d = {
        "-core": str(spec["metal"]),
        "-oxstate": str(spec["oxstate"]),
        "-spin": str(spec["spin"]),
        "-coord": str(spec["coord"]),
        "-geometry": str(spec["geometry"]),
        "-name": str(spec["id"]),
        "-rundir": str(rundir),
        "-skipANN": "True",
    }

    if has_custom:
        d["-lig"] = ",".join(str(l["lig"]) for l in ligands)
        d["-ligocc"] = ",".join("1" for _ in ligands)
        d["-smicat"] = _smicat_token(ligands)
    else:
        names, occs = _aggregate_ligands([str(l["lig"]) for l in ligands])
        d["-lig"] = ",".join(names)
        d["-ligocc"] = ",".join(str(x) for x in occs)

    ff = str(spec.get("ff", "uff"))
    if ff and ff.lower() != "none":
        d["-ff"] = ff.upper()        # MMFF94 | UFF | GAFF | …
        d["-ffoption"] = "BA"        # clean up before & after placement
    else:
        d["-ffoption"] = "N"         # no force-field optimisation
    return d


def build_structure(
    spec: dict,
    out_xyz: str | Path,
    rundir: str | Path | None = None,
    timeout: int = 600,
) -> Path:
    """Build one structure and copy its `.xyz` to ``out_xyz``. Returns that path.

    Parameters
    ----------
    spec    : resolved spec dict from space.enumerate_specs()
    out_xyz : destination path for the generated structure
    rundir  : molSimplify working directory; a temp dir is used (and removed)
              when None
    timeout : seconds before the molSimplify call is aborted
    """
    out_xyz = Path(out_xyz)
    cleanup = rundir is None
    work = Path(rundir) if rundir is not None else Path(tempfile.mkdtemp(prefix="msbuild_"))
    work.mkdir(parents=True, exist_ok=True)

    input_dict = build_input_dict(spec, work)
    dict_file = work / "_input.json"
    dict_file.write_text(json.dumps(input_dict))

    try:
        try:
            proc = subprocess.run(
                [sys.executable, "-c", _RUNNER, str(dict_file)],
                capture_output=True, text=True, timeout=timeout, cwd=str(work),
            )
        except subprocess.TimeoutExpired as e:
            raise BuilderError(f"molSimplify timed out after {timeout}s for {spec['id']}") from e

        xyzs = [p for p in glob.glob(os.path.join(str(work), "**", "*.xyz"), recursive=True)]
        if not xyzs:
            tail = (proc.stdout or "")[-1000:] + "\n--- stderr ---\n" + (proc.stderr or "")[-600:]
            raise BuilderError(
                f"molSimplify produced no .xyz for {spec['id']} "
                f"(exit {proc.returncode}).\n{tail}"
            )
        src = max(xyzs, key=os.path.getmtime)  # newest = final cleaned structure
        out_xyz.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, out_xyz)
        return out_xyz
    finally:
        if cleanup:
            shutil.rmtree(work, ignore_errors=True)
