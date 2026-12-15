"""
Merge all project files into a single txt file, or restore them from it.

Usage:
    # Merge project into one file
    python scripts/merge_files.py merge  [--output merged.txt] [--root .]

    # Restore original files from merged txt
    python scripts/merge_files.py revert [--input merged.txt]  [--root .]

Excluded: .png, .pdf, and any file that cannot be decoded as UTF-8 (e.g. .pt, .npy).
The .git directory and __pycache__ folders are always excluded.
"""

import argparse
from pathlib import Path

SEPARATOR = "#" * 80
BEGIN_TAG  = "# BEGIN FILE: "

SKIP_EXTENSIONS = {".png", ".pdf", ".xyz", ".pt", ".npy", ".csv", ".json"}
SKIP_DIRS       = {".git", "__pycache__", ".mypy_cache", ".pytest_cache"}


# ── Merge ─────────────────────────────────────────────────────────────────────

def do_merge(root: Path, output: Path) -> None:
    root   = root.resolve()
    output = output.resolve()

    written         = 0
    skipped_ext     = []
    skipped_binary  = []

    with output.open("w", encoding="utf-8") as fout:
        for filepath in sorted(root.rglob("*")):
            if not filepath.is_file():
                continue
            # skip excluded directories anywhere in the path
            if any(part in SKIP_DIRS for part in filepath.parts):
                continue
            if filepath.resolve() == output:
                continue
            if filepath.suffix.lower() in SKIP_EXTENSIONS:
                skipped_ext.append(str(filepath.relative_to(root)))
                continue

            rel = filepath.relative_to(root).as_posix()

            try:
                content = filepath.read_text(encoding="utf-8")
            except (UnicodeDecodeError, PermissionError):
                skipped_binary.append(rel)
                continue

            fout.write(SEPARATOR + "\n")
            fout.write(BEGIN_TAG + rel + "\n")
            fout.write(SEPARATOR + "\n")
            fout.write(content)
            if not content.endswith("\n"):
                fout.write("\n")
            fout.write("\n")  # blank line between files
            written += 1

    print(f"Merged {written} files → {output}")
    if skipped_ext:
        print(f"Skipped {len(skipped_ext)} file(s) by extension (.png/.pdf): "
              + ", ".join(skipped_ext[:5]) + ("..." if len(skipped_ext) > 5 else ""))
    if skipped_binary:
        print(f"Skipped {len(skipped_binary)} binary/unreadable file(s): "
              + ", ".join(skipped_binary[:5]) + ("..." if len(skipped_binary) > 5 else ""))


# ── Revert ────────────────────────────────────────────────────────────────────

def do_revert(input_file: Path, root: Path) -> None:
    lines = input_file.read_text(encoding="utf-8").splitlines()
    root  = root.resolve()

    files: dict[str, str] = {}
    current_path: str | None = None
    current_lines: list[str] = []
    n = len(lines)
    i = 0

    while i < n:
        # detect the 3-line header: SEPARATOR / BEGIN_TAG+path / SEPARATOR
        if (
            lines[i] == SEPARATOR
            and i + 1 < n and lines[i + 1].startswith(BEGIN_TAG)
            and i + 2 < n and lines[i + 2] == SEPARATOR
        ):
            if current_path is not None:
                files[current_path] = _join(current_lines)
            current_path  = lines[i + 1][len(BEGIN_TAG):].strip()
            current_lines = []
            i += 3
        else:
            if current_path is not None:
                current_lines.append(lines[i])
            i += 1

    if current_path is not None:
        files[current_path] = _join(current_lines)

    if not files:
        print("No files found in the merged txt. Is the format correct?")
        return

    for rel_path, content in files.items():
        target = root / rel_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        print(f"Restored: {rel_path}")

    print(f"\nRestored {len(files)} file(s) to {root}")


def _join(lines: list[str]) -> str:
    return "\n".join(lines).rstrip("\n") + "\n"


# ── CLI ───────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command", required=True)

    m = sub.add_parser("merge",  help="Merge project files into a single txt")
    m.add_argument("--output", default="merged.txt",
                   help="Output file path (default: merged.txt)")
    m.add_argument("--root",   default=".",
                   help="Project root to walk (default: current directory)")

    r = sub.add_parser("revert", help="Restore files from a merged txt")
    r.add_argument("--input",  default="merged.txt",
                   help="Merged txt file (default: merged.txt)")
    r.add_argument("--root",   default=".",
                   help="Root directory to restore into (default: current directory)")

    args = parser.parse_args()

    if args.command == "merge":
        do_merge(root=Path(args.root), output=Path(args.output))
    else:
        do_revert(input_file=Path(args.input), root=Path(args.root))


if __name__ == "__main__":
    main()
