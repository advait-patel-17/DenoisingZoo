from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from dataloaders.base_dataloaders import (
    BaseDataset,
    BaseItem,
    make_time_input,
    make_unified_flow_matching_input,
    sample_time,
)


@dataclass
class SpiralItem(BaseItem):
    raw_source: torch.Tensor
    raw_target: torch.Tensor


class SpiralDataset(BaseDataset):
    """Spiral dataset with optional projection to higher dimensions.

    Generates spiral target data in 2D, optionally projected to D dimensions
    via a random column-orthogonal matrix P ∈ ℝ^(D×2).

    Based on the toy example in "Back to Basics" (arXiv:2511.13720, Section 3.3).
    """

    def __init__(
        self,
        length: int,
        observed_dim: int = 2,
        max_angle: float = 3.0,
        noise_std: float = 0.02,
        source_std: float = 1.0,
        seed: int = 69,
        projection_seed: int | None = None,
        time_sampling: str = "uniform",
        logit_mean: float = 0.0,
        logit_std: float = 1.0,
    ) -> None:
        self._length = int(length)
        self._observed_dim = int(observed_dim)
        self._max_angle = float(max_angle) * math.pi  # convert to radians
        self._noise_std = float(noise_std)
        self._source_std = float(source_std)
        self._time_sampling = time_sampling
        self._logit_mean = logit_mean
        self._logit_std = logit_std
        self._seed = int(seed)
        self._projection_seed = (
            self._seed if projection_seed is None else int(projection_seed)
        )
        self._rng = torch.Generator().manual_seed(self._seed)
        if projection_seed is None:
            projection_rng = self._rng
        else:
            projection_rng = torch.Generator().manual_seed(self._projection_seed)

        # Generate projection matrix P ∈ ℝ^(observed_dim, 2) via QR decomposition
        if self._observed_dim < 2:
            raise ValueError("observed_dim must be >= 2")
        if self._observed_dim == 2:
            self._projection = torch.eye(2)
        else:
            raw = torch.randn(self._observed_dim, 2, generator=projection_rng)
            q, _ = torch.linalg.qr(raw)
            self._projection = q  # (D, 2), column-orthogonal

    @property
    def projection(self) -> torch.Tensor:
        """The projection matrix P ∈ ℝ^(D, 2). Use P^T to project back to 2D."""
        return self._projection

    @property
    def projection_seed(self) -> int:
        return self._projection_seed

    def __len__(self) -> int:
        return self._length

    def __getitem__(self, index: int) -> BaseItem:
        del index
        x = self._generate_source()
        t = self._generate_time()
        y = self._generate_target()

        x_t = x * (1 - t) + y * t
        pred_target = y - x

        time_input = make_time_input(t.unsqueeze(0))
        unified = make_unified_flow_matching_input(
            x_t.unsqueeze(0), time_input
        ).squeeze(0)
        return SpiralItem(
            raw_source=x,
            raw_target=pred_target,
            t=t,
            input=x_t,
            target=pred_target,
            unified_input=unified,
        )

    def _generate_source(self) -> torch.Tensor:
        return torch.randn(self._observed_dim, generator=self._rng) * self._source_std

    def _generate_target(self) -> torch.Tensor:
        # Sample angle uniformly
        theta = torch.rand(1, generator=self._rng).item() * self._max_angle
        r = theta / self._max_angle  # radius grows linearly with angle

        # 2D spiral point
        point_2d = torch.tensor([
            r * math.cos(theta),
            r * math.sin(theta),
        ])

        # Add noise
        point_2d = point_2d + torch.randn(2, generator=self._rng) * self._noise_std

        # Project to D dimensions: y = P @ point_2d
        return self._projection @ point_2d

    def _generate_time(self) -> torch.Tensor:
        return sample_time(
            1,
            strategy=self._time_sampling,
            logit_mean=self._logit_mean,
            logit_std=self._logit_std,
            generator=self._rng,
        )
