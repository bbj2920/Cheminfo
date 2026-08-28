"""
Catalyst inverse design via Bayesian Optimisation in the VAE latent space.

Workflow:
  1. Load a pre-trained VAE and the latent vectors of known catalysts
  2. Fit a Gaussian Process on {z_i → property values}
  3. Run BO to find z* that achieves target property window
  4. Decode z* → suggested atom-type composition

Usage:
    python scripts/inverse_design.py \\
        --vae-dir results/vae \\
        --targets Mw Mn comonomer_affinity \\
        --target Mw=200000 \\
        --target Mn=100000 \\
        --target comonomer_affinity=0.4 \\
        --n-candidates 10

Constraints are soft (used as BO acquisition objective, not hard filters).
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from src.models.vae import GraphVAE
from src.data.dataset import CatalystDataset


def load_vae(vae_dir: str, cfg_path: str, n_targets: int, device: str) -> GraphVAE:
    vae_dir = Path(vae_dir)
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)
    m = cfg.get("model", {})
    data_cfg = cfg.get("data", {})
    model = GraphVAE(
        n_targets=n_targets,
        latent_dim=m.get("latent_dim", 32),
        hidden=m.get("hidden", 128),
        atom_embed=m.get("atom_embed", 64),
        edge_feat=data_cfg.get("n_gaussians", 64),
        n_enc_layers=m.get("n_enc_layers", 3),
        beta=0.0,
        lambda_prop=0.0,
    ).to(device)
    ckpt = torch.load(vae_dir / "vae_checkpoint.pt", map_location=device)
    model.load_state_dict(ckpt)
    model.eval()
    return model


def run_bo(
    latent: np.ndarray,
    properties: np.ndarray,
    targets_dict: dict[str, float],
    target_names: list[str],
    n_candidates: int = 10,
    n_bo_steps: int = 50,
    device: str = "cpu",
):
    """Bayesian optimisation in latent space.

    Parameters
    ----------
    latent      : [N, latent_dim] known catalyst latent vectors
    properties  : [N, n_targets] known catalyst properties (NaN allowed)
    targets_dict: {target_name: desired_value}
    target_names: ordered list of target names (matching properties columns)
    n_candidates: number of top candidates to return

    Returns
    -------
    z_candidates : [n_candidates, latent_dim] best latent vectors
    pred_props   : [n_candidates, n_targets] predicted properties for candidates
    """
    try:
        import botorch
        from botorch.models import SingleTaskGP
        from botorch.fit import fit_gpytorch_mll
        from botorch.acquisition import UpperConfidenceBound
        from botorch.optim import optimize_acqf
        import gpytorch
    except ImportError:
        raise ImportError("botorch and gpytorch are required. pip install botorch gpytorch")

    latent_dim = latent.shape[1]
    train_X = torch.tensor(latent, dtype=torch.float64)

    # Build objective: negative sum of squared normalised deviations from targets
    target_vals = np.array([targets_dict.get(t, np.nan) for t in target_names])
    target_mask = ~np.isnan(target_vals)

    # Normalise properties per target using mean/std of known data
    prop_mean = np.nanmean(properties, axis=0)
    prop_std = np.nanstd(properties, axis=0) + 1e-8

    # Build scalar objective: negative distance to target in normalised space
    def objective(props_np):
        obj = np.zeros(len(props_np))
        for i, t in enumerate(target_names):
            if not target_mask[i]:
                continue
            mask_row = ~np.isnan(props_np[:, i])
            diff = (props_np[mask_row, i] - target_vals[i]) / prop_std[i]
            obj[mask_row] -= diff ** 2
        return obj

    known_obj = objective(properties)
    valid = ~np.isnan(known_obj)
    train_Y = torch.tensor(known_obj[valid], dtype=torch.float64).unsqueeze(-1)
    train_X_valid = train_X[valid]

    # Standardise train_Y for GP
    Y_mean = train_Y.mean()
    Y_std = train_Y.std().clamp(min=1e-6)
    train_Y_norm = (train_Y - Y_mean) / Y_std

    # Fit GP
    gp = SingleTaskGP(train_X_valid, train_Y_norm).to(device)
    mll = gpytorch.mlls.ExactMarginalLogLikelihood(gp.likelihood, gp)
    fit_gpytorch_mll(mll)
    gp.eval()

    # Latent bounds: expand slightly beyond training range
    lb = train_X.min(dim=0).values - 1.0
    ub = train_X.max(dim=0).values + 1.0
    bounds = torch.stack([lb, ub]).to(torch.float64)

    acq = UpperConfidenceBound(gp, beta=2.0)
    candidates_list = []
    for _ in range(n_candidates):
        candidate, _ = optimize_acqf(
            acq, bounds=bounds.to(device), q=1, num_restarts=5, raw_samples=128
        )
        candidates_list.append(candidate.cpu().detach())
    z_candidates = torch.cat(candidates_list, dim=0).float()

    return z_candidates


def main():
    parser = argparse.ArgumentParser(description="Catalyst inverse design via BO")
    parser.add_argument("--vae-dir", default="results/vae")
    parser.add_argument("--vae-config", default="configs/vae.yaml")
    parser.add_argument("--properties", default="data/properties.csv")
    parser.add_argument("--targets", nargs="+", default=None,
                        help="Target columns; overrides data.targets in the VAE config")
    # Desired target values (omit a target to leave it unconstrained)
    parser.add_argument("--target", action="append", default=[], metavar="NAME=VALUE",
                        help="Desired value for a target, e.g. --target Mw=200000 "
                             "(repeatable; NAME must appear in --targets)")
    parser.add_argument("--n-candidates", type=int, default=10)
    parser.add_argument("--allowed-elements", nargs="+", default=None,
                        help="Restrict decoded compositions to these elements "
                             "(symbols like C H O Ti, or atomic numbers). Defaults "
                             "to the training element set in "
                             "<vae-dir>/allowed_elements.json if present.")
    parser.add_argument("--allow-all-elements", action="store_true",
                        help="Disable element restriction (allow any element up to "
                             "the decoder vocabulary). Overrides --allowed-elements.")
    parser.add_argument("--output-dir", default="results/inverse_design")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    vae_dir = Path(args.vae_dir)

    # CLI --targets overrides config data.targets; fall back to legacy default
    with open(args.vae_config) as f:
        vae_cfg = yaml.safe_load(f) or {}
    targets = (args.targets or vae_cfg.get("data", {}).get("targets")
               or ["Mw", "Mn", "comonomer_affinity"])

    # Load latent vectors and catalyst IDs
    latent_np = np.load(vae_dir / "latent_vectors.npy")
    with open(vae_dir / "catalyst_ids.json") as f:
        ids = json.load(f)

    df = pd.read_csv(args.properties).set_index("catalyst_id")
    properties_np = df.reindex(ids)[targets].values.astype(np.float32)

    # Build targets dict from --target NAME=VALUE pairs
    targets_dict = {}
    for pair in args.target:
        name, sep, val = pair.partition("=")
        if not sep:
            parser.error(f"--target must be NAME=VALUE, got '{pair}'")
        if name not in targets:
            parser.error(f"--target '{name}' is not in targets {targets}")
        targets_dict[name] = float(val)

    if not targets_dict:
        print("No target values specified. Use --target NAME=VALUE "
              f"(NAME one of {targets}).")
        return

    # Resolve allowed elements: CLI flag > training set file > unrestricted
    from ase.data import atomic_numbers
    allowed_z = None
    if args.allow_all_elements:
        allowed_z = None
    elif args.allowed_elements:
        allowed_z = [int(e) if e.isdigit() else atomic_numbers[e]
                     for e in args.allowed_elements]
    else:
        elem_file = vae_dir / "allowed_elements.json"
        if elem_file.exists():
            with open(elem_file) as f:
                allowed_z = json.load(f)

    print(f"Target properties: {targets_dict}")
    print(f"Known catalysts  : {len(ids)}")
    print(f"Latent dim       : {latent_np.shape[1]}")
    if allowed_z is None:
        print("Allowed elements : unrestricted (decoder may hallucinate elements)")
    else:
        from ase.data import chemical_symbols
        syms = [chemical_symbols[z] for z in allowed_z if 0 < z < len(chemical_symbols)]
        print(f"Allowed elements : {syms}")

    # Load VAE
    model = load_vae(args.vae_dir, args.vae_config, len(targets), args.device)

    # Run BO
    z_candidates = run_bo(
        latent_np, properties_np, targets_dict, targets,
        n_candidates=args.n_candidates, device=args.device,
    )

    # Decode candidates → atom types (restricted to allowed_z when set)
    z_tensor = z_candidates.to(args.device)
    atom_lists = model.decode_to_atoms(z_tensor, allowed_z=allowed_z)

    # Predict properties for candidates
    with torch.no_grad():
        pred_props = model.predict_properties(z_tensor).cpu().numpy()

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    results = []
    print(f"\n{'='*60}")
    print(f"{'#':>3}  {'Predicted properties'}")
    print(f"{'='*60}")
    for i, (atoms, props) in enumerate(zip(atom_lists, pred_props)):
        prop_str = "  ".join(f"{t}={v:.3g}" for t, v in zip(targets, props))
        from ase.data import chemical_symbols
        atom_symbols = [chemical_symbols[z] if z < len(chemical_symbols) else "?" for z in atoms]
        from collections import Counter
        composition = dict(Counter(atom_symbols))
        print(f"{i+1:3d}  {prop_str}")
        print(f"     Composition: {composition}")
        results.append({
            "candidate": i + 1,
            "composition": composition,
            "latent": z_candidates[i].tolist(),
            **{t: float(v) for t, v in zip(targets, props)},
        })

    with open(out / "candidates.json", "w") as f:
        json.dump({"targets": targets_dict, "candidates": results}, f, indent=2)

    np.save(out / "candidate_latents.npy", z_candidates.numpy())
    np.save(out / "candidate_properties.npy", pred_props)

    print(f"\nCandidates saved to {out}/candidates.json")
    print("\nNote: Candidates are atom-type compositions, not DFT-ready structures.")
    print("To validate: select a candidate, construct a 3D geometry (e.g. with Avogadro or GaussView),")
    print("and run DFT optimisation before using.")


if __name__ == "__main__":
    main()
