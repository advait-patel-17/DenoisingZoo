"""Tests for XPredMLP velocity conversion behavior."""

import pytest
import torch
from torch import nn

from dataloaders.base_dataloaders import make_time_input, make_unified_flow_matching_input
from models.flow_matching.mlp import XPredMLP


class ShiftHead(nn.Module):
    def __init__(self, feature_dim: int, shift: float) -> None:
        super().__init__()
        self.feature_dim = feature_dim
        self.shift = float(shift)

    def forward(self, unified_input: torch.Tensor) -> torch.Tensor:
        return unified_input[:, : self.feature_dim] + self.shift


def test_xpred_respects_t_eps_clamp():
    model = XPredMLP(feature_dim=2, hidden_dim=8, num_layers=1, t_eps=0.05)
    model.net = ShiftHead(feature_dim=2, shift=1.0)

    x = torch.tensor([[0.0, 0.0], [0.0, 0.0]])
    t = torch.tensor([[0.5], [0.99999]])
    unified = make_unified_flow_matching_input(x, make_time_input(t))

    pred = model(unified)
    expected = torch.tensor([[2.0, 2.0], [20.0, 20.0]])
    assert torch.allclose(pred, expected, atol=1e-6)


def test_xpred_outputs_are_finite_near_t_one():
    model = XPredMLP(feature_dim=2, hidden_dim=8, num_layers=1, t_eps=1e-5)
    model.net = ShiftHead(feature_dim=2, shift=1.0)

    x = torch.zeros(3, 2)
    t = torch.tensor([[0.999999], [0.99999], [0.9999]])
    unified = make_unified_flow_matching_input(x, make_time_input(t))

    pred = model(unified)
    assert torch.isfinite(pred).all()


def test_xpred_rejects_nonpositive_t_eps():
    with pytest.raises(ValueError, match="t_eps must be > 0"):
        XPredMLP(feature_dim=2, t_eps=0.0)
