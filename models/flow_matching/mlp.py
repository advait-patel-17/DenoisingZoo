from __future__ import annotations

import torch
from torch import nn

from constants import TIME_CHANNELS_REQUIRED
from dataloaders.base_dataloaders import make_ununified_flow_matching_input
from model_contracts import TimeChannelModule


class MLP(TimeChannelModule):
    """
    Simple MLP for flow matching.

    - Expects `x` with shape (batch_size, feature_dim)
    - Expects unified input with two time channels (batch_size, feature_dim + 2)
    - Returns a tensor with shape (batch_size, feature_dim)

    The model concatenates time inputs to `x` along the feature dimension and passes
    the result through `num_layers` hidden layers (default 2) with ReLU activations.
    """

    def __init__(
        self,
        feature_dim: int,
        hidden_dim: int = 256,
        time_channels: int = TIME_CHANNELS_REQUIRED,
        num_layers: int = 2,
    ) -> None:
        super().__init__(time_channels)
        input_dim = feature_dim + time_channels  # concatenate time inputs
        layers: list[nn.Module] = [nn.Linear(input_dim, hidden_dim), nn.ReLU()]
        for _ in range(num_layers - 1):
            layers += [nn.Linear(hidden_dim, hidden_dim), nn.ReLU()]
        layers.append(nn.Linear(hidden_dim, feature_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, unified_input: torch.Tensor) -> torch.Tensor:
        """Forward pass with unified input of shape (B, feature_dim + 2)."""
        if unified_input.dim() != 2:
            raise ValueError(
                f"unified_input must be rank-2 (B, n), got shape {tuple(unified_input.shape)}"
            )
        return self.net(unified_input)

# Note: when using x-pred, one must sample t from a logit-normal distribution.
class XPredMLP(MLP):
    """MLP that predicts clean data internally and returns velocity.

    The network predicts x_hat from unified input, then converts to velocity:
        v = (x_hat - z_t) / (1 - t)
    """

    def __init__(
        self,
        feature_dim: int,
        hidden_dim: int = 256,
        time_channels: int = TIME_CHANNELS_REQUIRED,
        num_layers: int = 2,
        t_eps: float = 1e-5,
    ) -> None:
        super().__init__(
            feature_dim=feature_dim,
            hidden_dim=hidden_dim,
            time_channels=time_channels,
            num_layers=num_layers,
        )
        self._t_eps = float(t_eps)
        if self._t_eps <= 0:
            raise ValueError("t_eps must be > 0.")

    def forward(self, unified_input: torch.Tensor) -> torch.Tensor:
        if unified_input.dim() != 2:
            raise ValueError(
                f"unified_input must be rank-2 (B, n), got shape {tuple(unified_input.shape)}"
            )

        x_pred = self.net(unified_input)
        ununified = make_ununified_flow_matching_input(
            unified_input, num_time_channels=self.time_channels
        )
        z_t = ununified.x
        t = ununified.t[:, 0:1]
        return (x_pred - z_t) / (1 - t).clamp_min(self._t_eps)
