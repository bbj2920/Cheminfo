"""
Split a compiled XYZ file into individual structures and extract the ΔΔG
target property from q2.pdf (Table S2 + Table S3) into a CSV file.

Usage (from project root):
    python scripts/parse_dataset.py
    python scripts/parse_dataset.py --xyz d4dt03065f2.xyz --pdf q2.pdf \
        --out-dir data/xyz --ts-dir data/xyz_ts --csv data/properties.csv

Requires:
    pip install pdfplumber
"""

import argparse
import csv
import os
import re
import sys


# ── XYZ splitting ─────────────────────────────────────────────────────────────

def split_xyz(xyz_path: str, out_dir: str, ts_dir: str) -> list[dict]:
    """
    Parse a multi-structure XYZ file and write each structure to its own file.

    Intermediate (_int) structures are saved to out_dir as {base_id}.xyz so
    filenames match the compound IDs in the CSV.  Transition-state structures
    (_tetra, _tri) are saved to ts_dir with their full names for reference.

    Returns a list of dicts with keys: base_id, struct_name, filename, kind.
    """
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(ts_dir, exist_ok=True)

    with open(xyz_path, "r") as fh:
        lines = fh.readlines()

    # Pattern: base compound ID like A1B2C10
    id_pat = re.compile(r"(A\d+B\d+C\d+)")

    structures = []
    i = 0
    while i < len(lines):
        stripped = lines[i].strip()
        if not stripped:
            i += 1
            continue

        # Every structure block starts with the atom count
        try:
            n_atoms = int(stripped)
        except ValueError:
            i += 1
            continue

        if i + 1 >= len(lines):
            break

        comment = lines[i + 1]  # keep original line (with \n) for output

        # Extract base ID (e.g. A1B1C10) and full struct name (e.g. A1B1C10_int)
        m = id_pat.search(comment)
        base_id = m.group(1) if m else f"structure_{len(structures)}"

        name_m = re.search(r"(A\d+B\d+C\d+\w*)", comment)
        struct_name = name_m.group(1) if name_m else base_id

        coord_lines = lines[i + 2 : i + 2 + n_atoms]

        # Route: intermediates → out_dir as {base_id}.xyz; TS → ts_dir with full name
        if struct_name.endswith("_int"):
            out_file = f"{base_id}.xyz"
            out_path = os.path.join(out_dir, out_file)
            kind = "int"
        else:
            out_file = f"{struct_name}.xyz"
            out_path = os.path.join(ts_dir, out_file)
            kind = "ts"

        with open(out_path, "w") as fout:
            fout.write(f"{n_atoms}\n")
            fout.write(comment)
            fout.writelines(coord_lines)

        structures.append(
            {"base_id": base_id, "struct_name": struct_name, "filename": out_file, "kind": kind}
        )
        i += 2 + n_atoms

    return structures


# ── PDF extraction ────────────────────────────────────────────────────────────

def extract_delta_g(pdf_path: str) -> dict[str, float]:
    """
    Extract compound_id -> ΔΔG (kcal/mol) from Table S2 (621 entries) and
    Table S3 (30 external validation entries) in q2.pdf.

    Strategy: for every text line that contains a compound ID pattern
    (A{n}B{n}C{n}), grab all floats that appear after it and take the last
    one — that is always the ΔΔG column in both table formats.

    Returns a dict keyed by compound ID.  Entries from Table S3 overwrite
    Table S2 when the same ID appears (they shouldn't, but just in case).
    Table S1 entries (which have two floats) are overwritten later by Table S2.
    """
    try:
        import pdfplumber
    except ImportError:
        sys.exit(
            "pdfplumber is required.  Install with:\n"
            "  pip install pdfplumber"
        )

    id_pat  = re.compile(r"(A\d+B\d+C\d+)")
    val_pat = re.compile(r"-?\d+\.\d+")

    data: dict[str, float] = {}

    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            text = page.extract_text()
            if not text:
                continue
            for line in text.splitlines():
                m = id_pat.search(line)
                if not m:
                    continue
                compound_id = m.group(1)
                # collect all floats that come AFTER the compound ID
                after  = line[m.end():]
                floats = val_pat.findall(after)
                if floats:
                    # The ΔΔG value is always the last (rightmost) column
                    data[compound_id] = float(floats[-1])

    return data


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--xyz",     default="d4dt03065f2.xyz",
                        help="Compiled XYZ file  (default: d4dt03065f2.xyz)")
    parser.add_argument("--pdf",     default="q2.pdf",
                        help="PDF with ΔΔG table  (default: q2.pdf)")
    parser.add_argument("--out-dir", default="data/xyz",
                        help="Directory for intermediate XYZ files  (default: data/xyz)")
    parser.add_argument("--ts-dir",  default="data/xyz_ts",
                        help="Directory for TS XYZ files  (default: data/xyz_ts)")
    parser.add_argument("--csv",     default="data/properties.csv",
                        help="Output CSV path  (default: data/properties.csv)")
    args = parser.parse_args()

    # 1. Split XYZ
    print(f"Splitting {args.xyz} …")
    structures = split_xyz(args.xyz, args.out_dir, args.ts_dir)
    int_structs = [s for s in structures if s["kind"] == "int"]
    ts_structs  = [s for s in structures if s["kind"] == "ts"]
    unique_ids  = {s["base_id"] for s in int_structs}
    print(f"  {len(int_structs)} intermediate files → {args.out_dir}/")
    print(f"  {len(ts_structs)} TS files           → {args.ts_dir}/")
    print(f"  {len(unique_ids)} unique compound IDs")

    # 2. Extract ΔΔG from PDF
    print(f"\nExtracting ΔΔG from {args.pdf} …")
    delta_g = extract_delta_g(args.pdf)
    print(f"  {len(delta_g)} entries found")

    # 3. Write CSV
    os.makedirs(os.path.dirname(args.csv) or ".", exist_ok=True)
    with open(args.csv, "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["id", "delta_delta_G_kcal_mol"])
        for cid in sorted(delta_g):
            writer.writerow([cid, delta_g[cid]])
    print(f"\nCSV written → {args.csv}  ({len(delta_g)} rows)")

    # 4. Diagnostics
    common   = unique_ids & delta_g.keys()
    only_xyz = unique_ids  - delta_g.keys()
    only_pdf = delta_g.keys() - unique_ids
    print(f"\nDiagnostics:")
    print(f"  IDs matched (XYZ ∩ CSV) : {len(common)}")
    if only_xyz:
        sample = sorted(only_xyz)[:8]
        print(f"  In XYZ but not PDF ({len(only_xyz)}): {sample}{'…' if len(only_xyz)>8 else ''}")
    if only_pdf:
        sample = sorted(only_pdf)[:8]
        print(f"  In PDF but not XYZ ({len(only_pdf)}): {sample}{'…' if len(only_pdf)>8 else ''}")


if __name__ == "__main__":
    main()
