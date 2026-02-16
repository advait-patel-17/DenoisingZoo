#!/usr/bin/env python3
"""Evaluate JiT toy experiment: compare x-pred vs v-pred on projected spiral.

Loads checkpoints, generates samples via solver, projects back to 2D via P^T,
and produces a scatter plot of real vs generated samples.

Usage:
    python scripts/eval_jit_toy.py \
        --vpred outputs/ckpts/mlp5/last.pt \
        --xpred outputs/ckpts/xpredmlp5/last.pt
"""
from __future__ import annotations

import argparse
from typing import Any

import torch
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from omegaconf import OmegaConf  # noqa: E402
from hydra.utils import instantiate  # noqa: E402

from visualizers.common import get_device, build_model_from_ckpt, ensure_dir_for  # noqa: E402
from solvers.euler_solver import EulerSolver  # noqa: E402
from dataloaders.spiral_dataset import SpiralDataset  # noqa: E402


def load_checkpoint_config(ckpt_path: str) -> Any:
    ckpt_blob = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    return OmegaConf.create(ckpt_blob["config"])


def resolve_projection_seed(dataset_cfg: Any) -> int:
    projection_seed = OmegaConf.select(dataset_cfg, "projection_seed")
    if projection_seed is not None:
        return int(projection_seed)

    seed = OmegaConf.select(dataset_cfg, "seed")
    if seed is None:
        raise ValueError("Spiral dataset config must define `seed`.")
    return int(seed)


def projection_basis_signature(cfg: Any) -> tuple[int, int, int]:
    observed_dim = int(cfg.dataloaders.observed_dim)
    train_projection_seed = resolve_projection_seed(cfg.dataloaders.train.dataset)
    eval_projection_seed = resolve_projection_seed(cfg.dataloaders.eval.dataset)
    return observed_dim, train_projection_seed, eval_projection_seed


def validate_projection_compatibility(cfgs: dict[str, Any]) -> int:
    observed_dim_ref: int | None = None
    eval_projection_seed_ref: int | None = None

    for name, cfg in cfgs.items():
        observed_dim, train_projection_seed, eval_projection_seed = (
            projection_basis_signature(cfg)
        )
        if observed_dim > 2 and train_projection_seed != eval_projection_seed:
            raise ValueError(
                f"{name} checkpoint has mismatched train/eval projection basis "
                f"(train={train_projection_seed}, eval={eval_projection_seed}). "
                "Set `dataloaders.projection_seed` so both splits share the same "
                "projection matrix."
            )

        if observed_dim_ref is None:
            observed_dim_ref = observed_dim
        elif observed_dim != observed_dim_ref:
            raise ValueError(
                "Cannot compare checkpoints with different observed_dim values: "
                f"{observed_dim_ref} vs {observed_dim}."
            )

        if observed_dim > 2:
            if eval_projection_seed_ref is None:
                eval_projection_seed_ref = eval_projection_seed
            elif eval_projection_seed != eval_projection_seed_ref:
                raise ValueError(
                    "Cannot compare checkpoints with different projection bases: "
                    f"{eval_projection_seed_ref} vs {eval_projection_seed}."
                )

    return observed_dim_ref if observed_dim_ref is not None else 0


def generate_samples(
    ckpt_path: str,
    cfg: Any,
    device: torch.device,
    num_samples: int,
    solver_steps: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate samples and return (y_pred_2d, y_true_2d, projection_matrix)."""
    model = build_model_from_ckpt(ckpt_path, device)

    # Rebuild eval dataset from checkpoint config to get same projection basis
    eval_ds: SpiralDataset = instantiate(cfg.dataloaders.eval.dataset)
    projection = eval_ds.projection.to(device)  # (D, 2)

    solver = EulerSolver(model=model, num_steps=solver_steps)

    # Generate source noise and true targets
    all_y_pred = []
    collected = 0
    while collected < num_samples:
        batch_size = min(1024, num_samples - collected)
        # Fresh noise as source
        observed_dim = projection.shape[0]
        x0 = torch.randn(batch_size, observed_dim, device=device)

        # Solve ODE from noise to data
        result = solver.solve(x0)
        y_pred = result.final_state

        # Project back to 2D
        y_pred_2d = y_pred @ projection  # (B, D) @ (D, 2) = (B, 2)
        all_y_pred.append(y_pred_2d.cpu())
        collected += batch_size

    # Generate ground truth spiral samples using the SAME eval dataset
    # (same seed = same projection P, so 2D projections are in the same basis)
    gt_points = []
    for i in range(min(num_samples, len(eval_ds))):
        item = eval_ds[i]
        # raw_target = y - x (velocity), raw_source = x (noise)
        y = item.raw_target + item.raw_source
        gt_points.append(y)
    y_true = torch.stack(gt_points)
    y_true_2d = y_true @ projection.cpu()  # (N, 2)

    return torch.cat(all_y_pred), y_true_2d, projection.cpu()


def plot_comparison(
    results: dict[str, tuple[torch.Tensor, torch.Tensor]],
    out_path: str,
    title: str = "",
) -> None:
    """Plot real vs generated for each model side by side."""
    n_models = len(results)
    fig, axes = plt.subplots(1, n_models + 1, figsize=(5 * (n_models + 1), 5), dpi=150)
    if n_models + 1 == 1:
        axes = [axes]

    # First panel: ground truth
    first_key = next(iter(results))
    _, y_true = results[first_key]
    y_true_np = y_true.numpy()
    axes[0].scatter(y_true_np[:, 0], y_true_np[:, 1], s=1, alpha=0.5, c="tab:blue")
    axes[0].set_title("Ground Truth")
    axes[0].set_aspect("equal")

    # Remaining panels: generated samples per model
    for ax, (name, (y_pred, y_true)) in zip(axes[1:], results.items()):
        y_true_np = y_true.numpy()
        y_pred_np = y_pred.numpy()
        ax.scatter(y_true_np[:, 0], y_true_np[:, 1], s=1, alpha=0.3, c="tab:blue", label="real")
        ax.scatter(y_pred_np[:, 0], y_pred_np[:, 1], s=1, alpha=0.3, c="tab:orange", label="gen")
        ax.set_title(name)
        ax.set_aspect("equal")
        ax.legend(markerscale=5)

    if title:
        fig.suptitle(title, fontsize=14)
    fig.tight_layout()
    ensure_dir_for(out_path)
    fig.savefig(out_path)
    plt.close(fig)
    print(f"Saved to {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate JiT toy experiment")
    parser.add_argument("--vpred", type=str, default=None, help="V-pred checkpoint path")
    parser.add_argument("--xpred", type=str, default=None, help="X-pred checkpoint path")
    parser.add_argument("--num-samples", type=int, default=5000)
    parser.add_argument("--solver-steps", type=int, default=50)
    parser.add_argument("--out", type=str, default="outputs/vis/jit_toy.png")
    args = parser.parse_args()

    device = get_device()
    results: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    ckpt_cfgs: dict[str, object] = {}

    for name, ckpt in [("v-prediction", args.vpred), ("x-prediction", args.xpred)]:
        if ckpt is None:
            continue
        ckpt_cfgs[name] = load_checkpoint_config(ckpt)

    if not ckpt_cfgs:
        print("No checkpoints provided. Use --vpred and/or --xpred.")
        return

    observed_dim = validate_projection_compatibility(ckpt_cfgs)

    for name, ckpt in [("v-prediction", args.vpred), ("x-prediction", args.xpred)]:
        if ckpt is None:
            continue
        print(f"Generating samples for {name} from {ckpt}...")
        y_pred, y_true, _ = generate_samples(
            ckpt,
            ckpt_cfgs[name],
            device,
            args.num_samples,
            args.solver_steps,
        )
        results[name] = (y_pred, y_true)

    plot_comparison(results, args.out, title=f"JiT Toy Example (D={observed_dim})")


if __name__ == "__main__":
    main()
