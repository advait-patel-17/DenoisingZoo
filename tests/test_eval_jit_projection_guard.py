"""Tests for projection-basis validation in JiT toy evaluation."""

import pytest
from omegaconf import OmegaConf

from scripts.eval_jit_toy import validate_projection_compatibility


def make_cfg(
    *,
    observed_dim: int,
    train_seed: int = 69,
    eval_seed: int = 420,
    train_projection_seed: int | None = None,
    eval_projection_seed: int | None = None,
):
    train_dataset: dict[str, int] = {"seed": train_seed}
    eval_dataset: dict[str, int] = {"seed": eval_seed}

    if train_projection_seed is not None:
        train_dataset["projection_seed"] = train_projection_seed
    if eval_projection_seed is not None:
        eval_dataset["projection_seed"] = eval_projection_seed

    return OmegaConf.create(
        {
            "dataloaders": {
                "observed_dim": observed_dim,
                "train": {"dataset": train_dataset},
                "eval": {"dataset": eval_dataset},
            }
        }
    )


def test_validation_accepts_shared_projection_basis():
    cfg = make_cfg(
        observed_dim=16,
        train_seed=69,
        eval_seed=420,
        train_projection_seed=123,
        eval_projection_seed=123,
    )
    observed_dim = validate_projection_compatibility({"x-prediction": cfg})
    assert observed_dim == 16


def test_validation_rejects_train_eval_basis_mismatch_within_checkpoint():
    cfg = make_cfg(
        observed_dim=16,
        train_seed=69,
        eval_seed=420,
    )
    with pytest.raises(ValueError, match="mismatched train/eval projection basis"):
        validate_projection_compatibility({"x-prediction": cfg})


def test_validation_rejects_cross_checkpoint_basis_mismatch():
    cfg_a = make_cfg(
        observed_dim=16,
        train_seed=1,
        eval_seed=2,
        train_projection_seed=123,
        eval_projection_seed=123,
    )
    cfg_b = make_cfg(
        observed_dim=16,
        train_seed=3,
        eval_seed=4,
        train_projection_seed=456,
        eval_projection_seed=456,
    )
    with pytest.raises(ValueError, match="different projection bases"):
        validate_projection_compatibility(
            {
                "v-prediction": cfg_a,
                "x-prediction": cfg_b,
            }
        )
