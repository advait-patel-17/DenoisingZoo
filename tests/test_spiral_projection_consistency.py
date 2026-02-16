"""Tests for SpiralDataset projection-basis behavior."""

import torch

from dataloaders.spiral_dataset import SpiralDataset


def test_same_projection_seed_keeps_projection_but_changes_samples():
    ds_a = SpiralDataset(
        length=16,
        observed_dim=16,
        seed=69,
        projection_seed=123,
    )
    ds_b = SpiralDataset(
        length=16,
        observed_dim=16,
        seed=420,
        projection_seed=123,
    )

    assert torch.allclose(ds_a.projection, ds_b.projection)

    item_a = ds_a[0]
    item_b = ds_b[0]
    assert not torch.allclose(item_a.raw_source, item_b.raw_source)
    assert not torch.allclose(item_a.raw_target, item_b.raw_target)


def test_different_projection_seeds_change_projection():
    ds_a = SpiralDataset(
        length=16,
        observed_dim=16,
        seed=69,
        projection_seed=111,
    )
    ds_b = SpiralDataset(
        length=16,
        observed_dim=16,
        seed=69,
        projection_seed=222,
    )

    assert not torch.allclose(ds_a.projection, ds_b.projection)
