"""A compact 1D CNN for 12-lead ECG whose conv/linear weights can be trained
with weight-noise injection and clipping (hardware-aware training).

Only conv and linear weights are assumed to live on analog crossbar tiles.
Batch norm, ReLU, pooling and the final bias run in digital periphery.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class _HWMixin:
    train_eta: float = 0.0  # weight-noise std relative to max|W|, used only in training

    def _w(self) -> torch.Tensor:
        w = self.weight
        if self.training and self.train_eta > 0:
            scale = w.detach().abs().max()
            w = w + self.train_eta * scale * torch.randn_like(w)
        return w


class HWConv1d(_HWMixin, nn.Conv1d):
    def forward(self, x):
        return F.conv1d(x, self._w(), self.bias, self.stride, self.padding, self.dilation, self.groups)


class HWLinear(_HWMixin, nn.Linear):
    def forward(self, x):
        return F.linear(x, self._w(), self.bias)


def _block(cin, cout, k, pool=True):
    layers = [HWConv1d(cin, cout, k, padding=k // 2, bias=False), nn.BatchNorm1d(cout), nn.ReLU()]
    if pool:
        layers.append(nn.MaxPool1d(2))
    return layers


class ECGNet(nn.Module):
    """5 conv blocks -> global average + max pooling -> 1 logit (MI)."""

    def __init__(self, width: int = 32, n_leads: int = 12, dropout: float = 0.2):
        super().__init__()
        c = width
        self.features = nn.Sequential(
            *_block(n_leads, c, 7),
            *_block(c, c, 5),
            *_block(c, 2 * c, 5),
            *_block(2 * c, 2 * c, 5),
            *_block(2 * c, 4 * c, 3, pool=False),
        )
        self.drop = nn.Dropout(dropout)
        self.head = HWLinear(8 * c, 1)

    def forward(self, x):
        h = self.features(x)
        h = torch.cat([h.mean(-1), h.amax(-1)], dim=1)
        return self.head(self.drop(h)).squeeze(-1)


def analog_layers(model: nn.Module) -> list[nn.Module]:
    return [m for m in model.modules() if isinstance(m, (HWConv1d, HWLinear))]


def set_train_eta(model: nn.Module, eta: float) -> None:
    for m in analog_layers(model):
        m.train_eta = eta


@torch.no_grad()
def clip_weights(model: nn.Module, n_sigma: float) -> None:
    """Clip each analog layer's weights to +-n_sigma * std(W) (Joshi et al., 2020).
    Fewer outliers means the conductance range is used by the bulk of the weights."""
    for m in analog_layers(model):
        s = m.weight.std()
        m.weight.clamp_(-n_sigma * s, n_sigma * s)


def n_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
