"""Weight non-idealities of analog in-memory computing, from published models.

Each model maps an ideal weight matrix W to the weights the hardware actually
uses. Weights are mapped per layer to a differential pair of conductances
(G+, G-) in [0, g_max], with max|W| -> g_max, as in IBM aihwkit's
SinglePairConductanceConverter.

* GaussianNoise: additive programming/read noise with std eta * max|W|. The
  standard abstraction in the hardware-aware training literature
  (e.g. Joshi et al., Nature Communications 2020).
* Quantization: each device holds one of L evenly spaced conductance levels,
  so the pair represents 2L-1 weight levels (multi-level RRAM/PCM cells).
* StuckAt: each device is stuck at G=0 (SA0, high-resistance state) or
  G=g_max (SA1, low-resistance state). A fabricated 4-Mb RRAM chip showed
  about 9.04% SA1 and 1.75% SA0 cells (Chen et al., IEEE Trans. Computers
  2015, as quoted in the RRAM fault-tolerance literature); we sweep the total
  rate and keep that SA1:SA0 ratio.
* PCM: the statistical phase-change-memory model of Nandakumar et al. (ICECS
  2019) used in Joshi et al. (2020): conductance-dependent programming noise,
  power-law drift G(t) = G_prog (t/t0)^-nu with conductance-dependent nu, and
  accumulated 1/f read noise. Coefficients are the published fit as shipped in
  IBM aihwkit 1.2.0 (PCMLikeNoiseModel, Apache-2.0), reimplemented here.
  Optional global drift compensation (GDC) rescales each layer by one scalar
  measured with a one-hot read-out, as in aihwkit's GlobalDriftCompensation.
* Redundant: average K independently programmed copies of every weight (K
  device pairs per weight), which averages out independent noise.
"""
from __future__ import annotations

import contextlib
from dataclasses import dataclass, field

import numpy as np
import torch

from .models import analog_layers

_EPS = 1e-12


def _wmax(w: torch.Tensor) -> torch.Tensor:
    return w.abs().max().clamp(min=_EPS)


def to_pair(w: torch.Tensor):
    """Ideal weights -> normalised conductances (g+, g-) in [0, 1] and the scale."""
    s = _wmax(w)
    u = w / s
    return u.clamp(min=0), (-u).clamp(min=0), s


class WeightModel:
    name = "ideal"

    def apply(self, w: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
        return w

    def describe(self) -> str:
        return self.name


@dataclass
class Ideal(WeightModel):
    name: str = "ideal"


@dataclass
class GaussianNoise(WeightModel):
    eta: float
    name: str = "gaussian"

    def apply(self, w, gen):
        return w + self.eta * _wmax(w) * torch.randn(w.shape, generator=gen)


@dataclass
class Quantization(WeightModel):
    levels: int  # conductance levels per device (2 = binary device)
    name: str = "quantization"

    def apply(self, w, gen):
        s = _wmax(w)
        steps = self.levels - 1
        return torch.round(w / s * steps) / steps * s


@dataclass
class StuckAt(WeightModel):
    rate: float  # total fraction of faulty devices
    sa1_share: float = 9.04 / (9.04 + 1.75)  # Chen et al. 2015: SA1 9.04%, SA0 1.75%
    name: str = "stuck_at"

    def apply(self, w, gen):
        gp, gm, s = to_pair(w)
        out = []
        for g in (gp, gm):
            r = torch.rand(g.shape, generator=gen)
            sa1 = r < self.rate * self.sa1_share
            sa0 = (r >= self.rate * self.sa1_share) & (r < self.rate)
            out.append(torch.where(sa1, torch.ones_like(g), torch.where(sa0, torch.zeros_like(g), g)))
        return (out[0] - out[1]) * s


@dataclass
class PCM(WeightModel):
    """Programming noise + drift + 1/f read noise at time t (seconds after programming)."""

    t_inference: float
    gdc: bool = True
    g_max: float = 25.0  # uS
    t0: float = 20.0
    t_read: float = 250e-9
    prog_coeff: tuple = (0.26348, 1.9650, -1.1731)  # sigma_prog in uS, poly in G/g_max, for g_max = 25 uS
    prog_scale: float = 1.0
    drift_scale: float = 1.0
    read_scale: float = 1.0
    name: str = "pcm"

    def program(self, g_target, gen):
        x = g_target / self.g_max
        c0, c1, c2 = self.prog_coeff
        sig = (c0 + c1 * x + c2 * x**2) * (self.g_max / 25.0)
        g = g_target + self.prog_scale * sig * torch.randn(g_target.shape, generator=gen)
        return g.clamp(min=0)

    def drift_nu(self, g_target, gen):
        gr = (g_target / self.g_max).abs().clamp(min=1e-7)
        mu = (-0.0155 * torch.log(gr) + 0.0244).clamp(0.049, 0.1)
        sd = (-0.0125 * torch.log(gr) - 0.0059).clamp(0.008, 0.045)
        return (mu + sd * torch.randn(g_target.shape, generator=gen)).abs() * self.drift_scale

    def read(self, g_prog, nu, t_inf, gen):
        t = t_inf + self.t0
        g = g_prog * (t / self.t0) ** (-nu) if t > self.t0 else g_prog
        qs = (0.0088 / ((g_prog.abs() / self.g_max) ** 0.65).clamp(min=1e-3)).clamp(max=0.2)
        sig = qs * float(np.sqrt(np.log((t + self.t_read) / (2 * self.t_read))))
        g = g + g.abs() * self.read_scale * sig * torch.randn(g.shape, generator=gen)
        return g.clamp(min=0)

    def apply(self, w, gen):
        gp, gm, s = to_pair(w)
        prog, nus = [], []
        for g in (gp, gm):
            gt = g * self.g_max
            prog.append(self.program(gt, gen))
            nus.append(self.drift_nu(gt, gen))
        w_t = (self.read(prog[0], nus[0], self.t_inference, gen) - self.read(prog[1], nus[1], self.t_inference, gen)) / self.g_max * s
        if self.gdc:
            w_ref = (self.read(prog[0], nus[0], 0.0, gen) - self.read(prog[1], nus[1], 0.0, gen)) / self.g_max * s
            w_t = w_t * (w_ref.abs().mean() / w_t.abs().mean().clamp(min=_EPS))
        return w_t


@dataclass
class Redundant(WeightModel):
    base: WeightModel = field(default_factory=Ideal)
    k: int = 2
    name: str = "redundant"

    def apply(self, w, gen):
        return torch.stack([self.base.apply(w, gen) for _ in range(self.k)]).mean(0)


@contextlib.contextmanager
def on_chip(model: torch.nn.Module, hw: WeightModel, seed: int):
    """Temporarily replace every analog layer's weights with one hardware draw
    ("one chip"). Restores the ideal weights on exit."""
    gen = torch.Generator().manual_seed(int(seed))
    layers = analog_layers(model)
    saved = [m.weight.data.clone() for m in layers]
    try:
        with torch.no_grad():
            for m in layers:
                m.weight.data = hw.apply(m.weight.data, gen).to(m.weight.dtype)
        yield model
    finally:
        for m, w in zip(layers, saved):
            m.weight.data = w


SECONDS = {"1 s": 1.0, "1 hour": 3600.0, "1 day": 86400.0, "1 month": 30 * 86400.0, "1 year": 365 * 86400.0, "10 years": 3650 * 86400.0}


@contextlib.contextmanager
def bn_recalibrated(model: torch.nn.Module, x_cal, batch: int = 256):
    """Label-free fix: re-estimate batch-norm statistics on the chip from unlabeled
    ECGs (BN lives in digital periphery, so this needs no reprogramming).
    Restores the original statistics on exit."""
    bns = [m for m in model.modules() if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)]
    saved = [(m.running_mean.clone(), m.running_var.clone(), m.num_batches_tracked.clone(), m.momentum) for m in bns]
    try:
        with torch.no_grad():
            for m in bns:
                m.reset_running_stats()
                m.momentum = None  # cumulative average over the calibration set
                m.train()
            for i in range(0, len(x_cal), batch):
                xb = torch.as_tensor(x_cal[i : i + batch])
                h = xb
                model.features(h)  # only the feature extractor holds BN
            for m in bns:
                m.eval()
        yield model
    finally:
        for m, (mu, var, n, mom) in zip(bns, saved):
            m.running_mean.copy_(mu)
            m.running_var.copy_(var)
            m.num_batches_tracked.copy_(n)
            m.momentum = mom
