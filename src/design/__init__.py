"""Enumeration-based organometallic inverse design.

Modules:
  space   — parse design_space.yaml and enumerate candidate specs
  builder — turn a spec into a 3D structure with molSimplify
  scorer  — score a structure with a trained forward GNN model
"""
