import numpy as np
import torch

from analogheart.data import synthetic_ecg
from analogheart.evaluation import ece, mean_ci, metrics, threshold_at_specificity
from analogheart.models import ECGNet, clip_weights, set_train_eta, analog_layers
from analogheart.train import Recipe, train


def test_shapes_and_noise_injection_only_in_training():
    m = ECGNet(8)
    x = torch.randn(4, 12, 1000)
    assert m(x).shape == (4,)
    set_train_eta(m, 0.5)
    m.eval()
    with torch.no_grad():
        assert torch.allclose(m(x), m(x))
    m.train()
    torch.manual_seed(0)
    a = m.features[0](x)
    b = m.features[0](x)
    assert not torch.allclose(a, b)


def test_clipping():
    m = ECGNet(8)
    sd = [l.weight.std().item() for l in analog_layers(m)]
    clip_weights(m, 1.0)
    for l, s0 in zip(analog_layers(m), sd):
        assert l.weight.abs().max().item() <= s0 + 1e-6


def test_threshold_and_metrics():
    rng = np.random.default_rng(0)
    y = (rng.random(2000) < 0.4).astype(int)
    s = rng.normal(size=2000) + 1.5 * y
    thr = threshold_at_specificity(y, s, 0.9)
    m = metrics(y, s, thr)
    assert abs(m["specificity"] - 0.9) < 0.01
    assert 0.8 < m["auroc"] < 0.9
    assert m["missed_mi_per_100"] == 100 * (1 - m["sensitivity"])
    assert ece(np.array([0, 1]), np.array([0.0, 1.0])) == 0


def test_mean_ci():
    m, lo, hi = mean_ci([1.0, 2.0, 3.0])
    assert lo < m == 2.0 < hi


def test_synthetic_split_and_short_training_learns():
    ds = synthetic_ecg(400, seed=1)
    d = ds.describe()
    assert d["train"]["n"] + d["val"]["n"] + d["test"]["n"] == 400
    assert abs(ds.train.x.mean()) < 0.1
    torch.set_num_threads(1)
    model, info = train(ds, Recipe(epochs=2, batch=64), seed=0, verbose=False)
    assert info["best_val_auroc"] > 0.8
