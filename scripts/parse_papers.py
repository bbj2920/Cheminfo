"""
Parse Mw and C6 (1-hexene) comonomer affinity from two literature sources:

  Ehm et al. (2020) Dalton Trans. 49:10162
    – 40 Si-bridged C2-symmetric ansa-zirconocenes (M1–M40)
    – E/H copolymerisation at Tp = 60 °C
    – rE, rH from SI Table S4 (conditional-probability fit over all experiments)
    – Mw, xH averaged from SI Table S2 (raw per-experiment GPC / NMR data)

  Uborsky et al. (2020) Dalton Trans. 49:3015
    – 28 C1-symmetric (2-indenyl)(1-indenyl) zirconocenes (C1–C26)
    – E/H copolymerisation at Tp = 80 °C
    – xH, Mw, ΔΔG‡_inc from SI Table S3 (QSAR dataset, C3–C26 excl. C19)
    – C1, meso-C2, rac-C2, C19: xH + Mw from SI Table S1 (5 v/v% feeding)

Output:
  data/properties_literature.csv   – one row per catalyst, ready for QSAR/GNN fitting

Columns
-------
catalyst_id     str   canonical label (e.g. M1, syn-C24, anti-C24)
paper           str   Ehm2020 | Uborsky2020
Tp_C            int   polymerisation temperature (°C)
Mw_kDa         float weight-average molecular weight (kDa)
xH_mol_pct     float 1-hexene mole % in copolymer  (at standard feeding)
rE              float ethene reactivity ratio  (low = high C6 affinity)
rH              float 1-hexene reactivity ratio  (Ehm only)
dDG_EH_kcalmol float ΔΔG‡_EH–EE = RT ln(rE)  (kcal mol⁻¹)
qsar_set        str   Training | Validation | — (Ehm); — (Uborsky)

Usage
-----
  python scripts/parse_papers.py \\
      --ehm-si   "test2/Ehm et al. - 2020 - On the limits of tuning comonomer affinity SI.pdf" \\
      --uborsky-si "test2/Uborsky et al. - 2020 - C1-Symmetric SI.pdf" \\
      --out data/properties_literature.csv
"""

import argparse
import math
import re
import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd
import pdfplumber


# ---------------------------------------------------------------------------
# Physical constants
# ---------------------------------------------------------------------------
R_KCAL   = 1.98720e-3   # kcal mol⁻¹ K⁻¹
T_EHM_K  = 333.15       # 60 °C
T_UBOR_K = 353.15       # 80 °C

# ---------------------------------------------------------------------------
# ID normalisation for Uborsky Table S3
# Table S3 uses shortened IDs; canonical form follows Table S1 / Figure 1.
# ---------------------------------------------------------------------------
_S3_TO_CANONICAL = {
    "C20":     "syn-C20",
    "C21":     "syn-C21",
    "C22":     "syn-C22",
    "C23":     "syn-C23",
    "C24_syn": "syn-C24",
    "C24_anti":"anti-C24",
    "C25":     "syn-C25",
}


# ---------------------------------------------------------------------------
# Text extraction
# ---------------------------------------------------------------------------

def _page_text(pdf_path: str, page_idx: int) -> str:
    with pdfplumber.open(pdf_path) as pdf:
        return pdf.pages[page_idx].extract_text() or ""


def _pages_text(pdf_path: str, indices: list) -> list:
    with pdfplumber.open(pdf_path) as pdf:
        return [pdf.pages[i].extract_text() or "" for i in indices]


# ---------------------------------------------------------------------------
# Ehm SI – Table S2 (pages 8–12, 1-indexed → indices 7–11)
# ---------------------------------------------------------------------------
# pdfplumber text format per catalyst block:
#   row_1  row_2  …  [M<n>] row_k  …  row_last
# The label can appear alone ("M2") or prepended to a data row ("M1 3.40 …")
# The label position is variable; safest strategy: split combined text on
# catalyst markers, then extract all data rows inside each block.

_EHM_S2_DATA = re.compile(
    r"(\d+\.\d{2})\s+"        # v_H
    r"(\d+)\s+"                # Mn
    r"(\d+)\s+"                # Mw  ← col 3
    r"\d+\.\d\s+"              # PDI
    r"\d+\.\d+\s+"             # [E]/[H]
    r"\d+[\.\d]*\s+"           # [H]conv
    r"(\d+\.\d+)\s+"           # xH  ← col 7
    r"\d+\.\d+\s+"             # pEE
    r"\d+\.\d+\s+"             # pHH
    r"[\d.]+\s+"               # rE
    r"(\d+\.\d+)"              # rH
)


def parse_ehm_table_s2(pdf_path: str) -> dict:
    """Returns {catalyst_id: {"Mw_kDa": float, "xH_mol_pct": float}}."""
    combined = "\n".join(_pages_text(pdf_path, list(range(7, 12))))

    # Split on catalyst ID markers (M1 … M40), keeping delimiter
    blocks = re.split(r"(?m)(?=^M\d+(?:\s|$))", combined)

    result = {}
    for block in blocks:
        lines  = block.splitlines()
        if not lines:
            continue
        first  = lines[0].strip()
        m_id   = re.match(r"^(M\d+)", first)
        if not m_id:
            continue
        cat_id = m_id.group(1)

        mw_vals, xh_vals = [], []
        for line in lines:
            dm = _EHM_S2_DATA.search(line)
            if dm:
                mw_vals.append(float(dm.group(3)))
                xh_vals.append(float(dm.group(4)))

        if mw_vals:
            result[cat_id] = {
                "Mw_kDa":    round(sum(mw_vals) / len(mw_vals), 1),
                "xH_mol_pct": round(sum(xh_vals) / len(xh_vals) * 100, 1),
            }
    return result


# ---------------------------------------------------------------------------
# Ehm SI – Table S4 (page 15, 1-indexed → index 14)
# ---------------------------------------------------------------------------

def parse_ehm_table_s4(pdf_path: str) -> dict:
    """Returns {catalyst_id: {"rE", "rH", "dDG_EH", "dDG_HE", "qsar_set"}}."""
    text = _page_text(pdf_path, 14)

    row_pat = re.compile(
        r"^(M\d+)\s+"
        r"([\d.]+)\s+"     # rE
        r"([\d.]+)\s+"     # rH
        r"([-\d.]+)\s+"    # ΔΔG‡ EH-EE
        r"([-\d.]+)\s*$"   # ΔΔG‡ HE-HH
    )

    result   = {}
    qsar_set = "Training"
    for line in text.splitlines():
        line = line.strip()
        if "Validation" in line:
            qsar_set = "Validation"
        elif "Training" in line:
            qsar_set = "Training"
        m = row_pat.match(line)
        if m:
            result[m.group(1)] = {
                "rE":       float(m.group(2)),
                "rH":       float(m.group(3)),
                "dDG_EH":   float(m.group(4)),
                "dDG_HE":   float(m.group(5)),
                "qsar_set": qsar_set,
            }
    return result


# ---------------------------------------------------------------------------
# Uborsky SI – Table S1 (page 23, 1-indexed → index 22)
# ---------------------------------------------------------------------------
# pdfplumber text format: label appears BETWEEN two duplicate data rows:
#   data_row_1   ← before label, belongs to the SAME catalyst
#   CATALYST_ID
#   data_row_2   ← after label, belongs to the SAME catalyst
# Data row: Rp  Mn  Mw  PDI  [H]cop(mol%)

_UBOR_S1_DATA = re.compile(
    r"^\s*\d+\s+"       # Rp (activity, integer)
    r"(\d+)\s+"         # Mn
    r"(\d+)\s+"         # Mw  ← group 2
    r"\d+\.\d\s+"       # PDI
    r"([\d.]+)\s*$"     # [H] mol%  ← group 3
)
_UBOR_CAT = re.compile(r"^\s*((?:syn-|anti-|meso-|rac-)?C\d+)\s*$")


def parse_uborsky_table_s1(pdf_path: str) -> dict:
    """Returns {canonical_catalyst_id: {"Mw_kDa": float, "xH_mol_pct": float}}."""
    text = _page_text(pdf_path, 22)

    # The label is sandwiched between row_1 and row_2, both of which belong
    # to the SAME catalyst.  Strategy: buffer the most recently seen data row
    # as a "pending" entry; flush it to the catalyst when its label appears.
    pending_row = None
    current_cat = None
    records     = defaultdict(list)

    for line in text.splitlines():
        cm = _UBOR_CAT.match(line)
        if cm:
            cat = cm.group(1)
            if pending_row is not None:
                records[cat].append(pending_row)  # row_1 before the label
            current_cat = cat
            pending_row = None
            continue

        dm = _UBOR_S1_DATA.match(line)
        if dm:
            row = {"Mw": float(dm.group(2)), "xH": float(dm.group(3))}
            if current_cat is not None and pending_row is None:
                # row_2 immediately after the label
                records[current_cat].append(row)
                current_cat = None          # block finished
            else:
                # row_1 before the next label (buffer it)
                pending_row = row

    result = {}
    for cat, rows in records.items():
        if not rows:
            continue
        result[cat] = {
            "Mw_kDa":    round(sum(r["Mw"] for r in rows) / len(rows), 0),
            "xH_mol_pct": round(sum(r["xH"] for r in rows) / len(rows), 2),
        }
    return result


# ---------------------------------------------------------------------------
# Uborsky SI – Table S3 (page 27, 1-indexed → index 26)
# ---------------------------------------------------------------------------
# "C3  5.1  2.10  15  3.89  2030"
# Columns: catalyst  xH(mol%)  ΔΔG‡_inc  Mw(kDa)  ΔΔG‡_term  activity

_UBOR_S3_ROW = re.compile(
    r"^(C\d+(?:_syn|_anti)?)\s+"
    r"([\d.]+)\s+"      # xH
    r"([\d.]+)\s+"      # ΔΔG‡ inc
    r"(\d+)\s+"         # Mw
    r"[\d.]+\s+"        # ΔΔG‡ term (ignored)
    r"\d+\s*$"          # activity (ignored)
)


def parse_uborsky_table_s3(pdf_path: str) -> dict:
    """Returns {canonical_id: {"xH_mol_pct", "Mw_kDa", "dDG_EH", "rE"}}."""
    text = _page_text(pdf_path, 26)
    rt   = R_KCAL * T_UBOR_K
    result = {}
    for line in text.splitlines():
        m = _UBOR_S3_ROW.match(line.strip())
        if m:
            raw_id = m.group(1)
            can_id = _S3_TO_CANONICAL.get(raw_id, raw_id)
            ddg    = float(m.group(3))
            result[can_id] = {
                "xH_mol_pct": float(m.group(2)),
                "Mw_kDa":    float(m.group(4)),
                "dDG_EH":    ddg,
                "rE":        round(math.exp(ddg / rt), 1),
            }
    return result


# ---------------------------------------------------------------------------
# Assemble final tables
# ---------------------------------------------------------------------------

def build_ehm_rows(ehm_si: str) -> list:
    s2 = parse_ehm_table_s2(ehm_si)
    s4 = parse_ehm_table_s4(ehm_si)

    rows = []
    for cat in sorted(s4.keys(), key=lambda x: int(x[1:])):
        d4 = s4[cat]
        d2 = s2.get(cat, {})
        rows.append({
            "catalyst_id":    cat,
            "paper":          "Ehm2020",
            "Tp_C":           60,
            "Mw_kDa":         d2.get("Mw_kDa",    float("nan")),
            "xH_mol_pct":     d2.get("xH_mol_pct", float("nan")),
            "rE":             d4["rE"],
            "rH":             d4["rH"],
            "dDG_EH_kcalmol": d4["dDG_EH"],
            "qsar_set":       d4["qsar_set"],
        })
    return rows


# Canonical ordering for Uborsky catalysts
_UBOR_ORDER = (
    ["C1", "meso-C2", "rac-C2"]
    + [f"C{i}" for i in range(3, 19)]
    + ["syn-C20", "syn-C21", "syn-C22", "syn-C23",
       "syn-C24", "anti-C24", "syn-C25", "C26", "C19"]
)


def build_uborsky_rows(ubor_si: str) -> list:
    s1  = parse_uborsky_table_s1(ubor_si)
    s3  = parse_uborsky_table_s3(ubor_si)

    rows = []
    seen = set()

    for cat in _UBOR_ORDER:
        if cat in seen:
            continue
        seen.add(cat)

        if cat in s3:
            d3 = s3[cat]
            rows.append({
                "catalyst_id":    cat,
                "paper":          "Uborsky2020",
                "Tp_C":           80,
                "Mw_kDa":         d3["Mw_kDa"],
                "xH_mol_pct":     d3["xH_mol_pct"],
                "rE":             d3["rE"],
                "rH":             float("nan"),
                "dDG_EH_kcalmol": d3["dDG_EH"],
                "qsar_set":       "—",
            })
        elif cat in s1:
            d1 = s1[cat]
            rows.append({
                "catalyst_id":    cat,
                "paper":          "Uborsky2020",
                "Tp_C":           80,
                "Mw_kDa":         d1["Mw_kDa"],
                "xH_mol_pct":     d1["xH_mol_pct"],
                "rE":             float("nan"),
                "rH":             float("nan"),
                "dDG_EH_kcalmol": float("nan"),
                "qsar_set":       "—",
            })
        else:
            print(f"  WARNING: {cat} not found in either table")

    return rows


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(
        description="Parse Mw and C6-affinity from Ehm 2020 & Uborsky 2020"
    )
    ap.add_argument(
        "--ehm-si",
        default="test2/Ehm et al. - 2020 - On the limits of tuning comonomer affinity SI.pdf",
    )
    ap.add_argument(
        "--uborsky-si",
        default="test2/SI2.pdf",
    )
    ap.add_argument("--out", default="data/properties_literature.csv")
    args = ap.parse_args()

    ehm_si   = Path(args.ehm_si)
    ubor_si  = Path(args.uborsky_si)
    out_path = Path(args.out)

    for p in (ehm_si, ubor_si):
        if not p.exists():
            sys.exit(f"File not found: {p}")

    print("Parsing Ehm 2020 SI …")
    ehm_rows  = build_ehm_rows(str(ehm_si))
    print(f"  {len(ehm_rows)} catalysts (M1–M40)")

    print("Parsing Uborsky 2020 SI …")
    ubor_rows = build_uborsky_rows(str(ubor_si))
    print(f"  {len(ubor_rows)} catalysts (C1–C26)")

    df = pd.DataFrame(
        ehm_rows + ubor_rows,
        columns=[
            "catalyst_id", "paper", "Tp_C",
            "Mw_kDa", "xH_mol_pct",
            "rE", "rH", "dDG_EH_kcalmol", "qsar_set",
        ],
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False, float_format="%.3f")

    print(f"\nTotal: {len(df)} catalysts  →  {out_path}")
    print()
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
