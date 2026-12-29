import numpy as np
import pytest
import torch

from analogheart import hardware as hw
from analogheart.models import ECGNet, analog_layers


def W(seed=0, shape=(64, 32)):
    return torch.randn(shape, generator=torch.Generator().manual_seed(seed))


def g(seed=1):
    return torch.Generator().manual_seed(seed)


def test_pair_roundtrip():
    w = W()
    gp, gm, s = hw.to_pair(w)
    assert gp.min() >= 0 and gm.min() >= 0 and max(gp.max(), gm.max()) <= 1 + 1e-6
    assert torch.allclose((gp - gm) * s, w, atol=1e-6)


def test_gaussian_noise_scale():
    w = W()
    d = hw.GaussianNoise(0.1).apply(w, g()) - w
    assert (d.std() / w.abs().max()).item() == pytest.approx(0.1, rel=0.1)


def test_quantization_levels():
    w = W()
    q = hw.Quantization(4).apply(w, g())
    vals = torch.unique(torch.round(q / w.abs().max() * 3))
    assert len(vals) <= 7  # 2L-1 weight levels
    assert (q - w).abs().max() <= w.abs().max() / 6 + 1e-6
    w2 = hw.Quantization(1024).apply(w, g())
    assert torch.allclose(w2, w, atol=float(w.abs().max()) / 1000)


def test_stuck_at_rate_and_ratio():
    w = W(shape=(400, 400))
    out = hw.StuckAt(0.1).apply(w, g())
    changed = (~torch.isclose(out, w, atol=1e-6)).float().mean()
    assert 0.15 < changed < 0.21  # faulty live device (10%) or SA1 on the idle one (~8.4%)
    assert torch.allclose(hw.StuckAt(0.0).apply(w, g()), w)


def test_pcm_drift_shrinks_weights_and_gdc_restores_scale():
    w = W(shape=(256, 256))
    nogdc = hw.PCM(3.15e7, gdc=False).apply(w, g())
    gdc = hw.PCM(3.15e7, gdc=True).apply(w, g())
    early = hw.PCM(1.0, gdc=False).apply(w, g())
    assert nogdc.abs().mean() < 0.6 * w.abs().mean()  # nu ~ 0.05 over ~6 decades
    assert gdc.abs().mean().item() == pytest.approx(early.abs().mean().item(), rel=0.1)
    # error grows with time even after compensation
    e1 = (hw.PCM(1.0).apply(w, g()) - w).std()
    e2 = (hw.PCM(3.15e8).apply(w, g()) - w).std()
    assert e2 > e1


def test_pcm_programming_noise_matches_published_polynomial():
    m = hw.PCM(0.0, gdc=False, read_scale=0.0)
    gt = torch.full((200000,), 12.5)
    sig = (m.program(gt, g()) - gt).std().item()
    x = 0.5
    expect = 0.26348 + 1.9650 * x - 1.1731 * x**2
    assert sig == pytest.approx(expect, rel=0.02)


def test_redundancy_reduces_error():
    w = W(shape=(128, 128))
    e1 = (hw.GaussianNoise(0.1).apply(w, g()) - w).std()
    e4 = (hw.Redundant(hw.GaussianNoise(0.1), 4).apply(w, g()) - w).std()
    assert e4.item() == pytest.approx(e1.item() / 2, rel=0.1)


def test_on_chip_restores_weights_and_is_reproducible():
    m = ECGNet(8).eval()
    before = [l.weight.detach().clone() for l in analog_layers(m)]
    x = torch.randn(2, 12, 1000)
    with torch.no_grad():
        with hw.on_chip(m, hw.GaussianNoise(0.2), seed=5):
            a = m(x)
        with hw.on_chip(m, hw.GaussianNoise(0.2), seed=5):
            b = m(x)
        clean = m(x)
    assert torch.allclose(a, b)
    assert not torch.allclose(a, clean)
    for l, w0 in zip(analog_layers(m), before):
        assert torch.equal(l.weight, w0)
