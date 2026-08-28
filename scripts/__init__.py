"""Marks scripts/ as a regular package.

Required, not cosmetic: botorch ships a top-level `scripts` package into
site-packages. Without this file our scripts/ is only a namespace portion, and
Python resolves regular packages ahead of namespace portions no matter what
sys.path says — so `from scripts.run import _build_gnn` (scorer.py, gnn_tabpfn.py)
would import botorch's scripts and fail with ModuleNotFoundError.
"""
