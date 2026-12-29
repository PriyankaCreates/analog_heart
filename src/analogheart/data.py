"""PTB-XL loading (MI vs normal) and a small synthetic stand-in.

PTB-XL (Wagner et al., 2020) is public on PhysioNet. We use the 100 Hz records
(10 s, 12 leads, 1000 samples per lead) and the official stratified folds:
folds 1-8 train, fold 9 validation, fold 10 test (the split recommended by the
dataset authors, with no patient in two folds).
"""
from __future__ import annotations

import ast
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

PHYSIONET_S3 = "https://physionet-open.s3.amazonaws.com/ptb-xl/1.0.3"
PHYSIONET_WEB = "https://physionet.org/content/ptb-xl/1.0.3/"
LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]


def data_dir() -> Path:
    return Path(os.environ.get("ANALOGHEART_DATA_DIR", Path(__file__).resolve().parents[2] / "data"))


@dataclass
class Split:
    x: np.ndarray  # (n, 12, 1000) float32, standardised per lead with train stats
    y: np.ndarray  # (n,) int64, 1 = myocardial infarction
    ecg_id: np.ndarray


@dataclass
class Dataset:
    train: Split
    val: Split
    test: Split
    source: str  # "ptb-xl" or "synthetic"

    def describe(self) -> dict:
        out = {"source": self.source}
        for name in ("train", "val", "test"):
            s = getattr(self, name)
            out[name] = {"n": int(len(s.y)), "mi": int(s.y.sum()), "normal": int((s.y == 0).sum())}
        return out


# --------------------------------------------------------------------- labels
def superclasses(scp_codes: dict, statements: pd.DataFrame) -> set[str]:
    """Diagnostic superclasses of one record (all diagnostic statements, as in the
    PTB-XL benchmark of Strodthoff et al., 2021)."""
    out = set()
    for code in scp_codes:
        if code in statements.index:
            cls = statements.loc[code, "diagnostic_class"]
            if isinstance(cls, str):
                out.add(cls)
    return out


def mi_vs_normal_labels(db: pd.DataFrame, statements: pd.DataFrame) -> pd.DataFrame:
    """Positives: any MI statement. Negatives: NORM and nothing else diagnostic."""
    stm = statements[statements["diagnostic"] == 1]
    sc = db["scp_codes"].apply(lambda s: superclasses(ast.literal_eval(s) if isinstance(s, str) else s, stm))
    is_mi = sc.apply(lambda s: "MI" in s)
    is_norm = sc.apply(lambda s: s == {"NORM"})
    keep = is_mi | is_norm
    out = db.loc[keep, ["strat_fold", "filename_lr"]].copy()
    out["y"] = is_mi[keep].astype(int)
    return out


# ------------------------------------------------------------------- signals
def read_record(base: Path) -> np.ndarray:
    """Read one WFDB 100 Hz record -> (12, 1000) float32 in mV."""
    import wfdb

    sig, _ = wfdb.rdsamp(str(base))
    return sig.T.astype(np.float32)


def build_cache(raw_dir: Path, cache: Path) -> Path:
    """Read every downloaded PTB-XL 100 Hz record once and store them as one
    float16 array. Records that were not downloaded (e.g. a folds-only download)
    are skipped."""
    db = pd.read_csv(raw_dir / "ptbxl_database.csv", index_col="ecg_id")
    have = [(e, fn) for e, fn in zip(db.index, db["filename_lr"]) if (raw_dir / f"{fn}.dat").exists()]
    xs = np.zeros((len(have), 12, 1000), dtype=np.float16)
    for i, (_, fn) in enumerate(have):
        xs[i] = read_record(raw_dir / fn)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, x=xs, ecg_id=np.array([e for e, _ in have]))
    return cache


LEAD_STATS = Path(__file__).resolve().parents[2] / "results" / "ptb-xl" / "lead_stats.json"


def load_ptbxl(root: Path | None = None, lead_stats: Path | None = None) -> Dataset:
    """MI vs normal splits. If the training folds were not downloaded, leads are
    standardised with the saved training statistics (results/ptb-xl/lead_stats.json)."""
    root = Path(root or data_dir())
    raw = root / "ptb-xl"
    cache = root / "ptbxl_100hz_all.npz"
    if not cache.exists():
        build_cache(raw, cache)
    db = pd.read_csv(raw / "ptbxl_database.csv", index_col="ecg_id")
    stm = pd.read_csv(raw / "scp_statements.csv", index_col=0)
    lab = mi_vs_normal_labels(db, stm)
    z = np.load(cache)
    pos = {e: i for i, e in enumerate(z["ecg_id"])}
    lab = lab[[e in pos for e in lab.index]]
    idx = np.array([pos[e] for e in lab.index])
    x = z["x"][idx].astype(np.float32)
    x = np.nan_to_num(x)
    y = lab["y"].values.astype(np.int64)
    fold = lab["strat_fold"].values
    stats = None
    if not (fold <= 8).any():
        import json

        st = json.loads(Path(lead_stats or LEAD_STATS).read_text())
        stats = (np.array(st["mean"], dtype=np.float32)[None, :, None], np.array(st["std"], dtype=np.float32)[None, :, None])
    return _split(x, y, lab.index.values, fold, "ptb-xl", stats)


def _split(x, y, ids, fold, source, stats=None) -> Dataset:
    tr, va, te = fold <= 8, fold == 9, fold == 10
    if stats is None:
        mu = x[tr].mean(axis=(0, 2), keepdims=True)
        sd = x[tr].std(axis=(0, 2), keepdims=True) + 1e-6
    else:
        mu, sd = stats

    def mk(m):
        return Split(np.clip((x[m] - mu) / sd, -20, 20).astype(np.float32), y[m], ids[m])

    return Dataset(mk(tr), mk(va), mk(te), source)


# ----------------------------------------------------------------- synthetic
def synthetic_ecg(n: int = 800, seed: int = 0, length: int = 1000, fs: int = 100) -> Dataset:
    """A tiny stand-in with ECG-like beats; "MI" records get pathological Q waves and
    ST elevation in a random contiguous group of leads. Only for tests and dry runs."""
    rng = np.random.default_rng(seed)
    t = np.arange(length) / fs
    lead_gain = rng.uniform(0.4, 1.2, size=12)
    x = np.zeros((n, 12, length), dtype=np.float32)
    y = (rng.random(n) < 0.4).astype(np.int64)
    for i in range(n):
        hr = rng.uniform(55, 100) / 60.0
        phase = rng.uniform(0, 1 / hr)
        beats = np.arange(phase, t[-1], 1 / hr)
        g = lead_gain * rng.uniform(0.8, 1.2, size=12)
        sig = np.zeros(length)
        q = np.zeros(length)
        st = np.zeros(length)
        for b in beats:
            sig += 0.15 * np.exp(-((t - b + 0.16) ** 2) / (2 * 0.02**2))  # P
            sig += 1.0 * np.exp(-((t - b) ** 2) / (2 * 0.012**2))  # R
            sig += 0.3 * np.exp(-((t - b - 0.25) ** 2) / (2 * 0.04**2))  # T
            q -= 0.35 * np.exp(-((t - b + 0.03) ** 2) / (2 * 0.01**2))
            st += ((t - b > 0.05) & (t - b < 0.2)).astype(float)
        x[i] = g[:, None] * sig[None, :]
        if y[i]:
            start = rng.integers(0, 9)
            leads = slice(start, start + 4)
            x[i, leads] += q[None, :] + rng.uniform(0.1, 0.25) * st[None, :]
        x[i] += rng.normal(0, 0.05, size=(12, length)) + 0.2 * np.sin(2 * np.pi * rng.uniform(0.1, 0.4) * t + rng.uniform(0, 6))
    fold = rng.integers(1, 11, size=n)
    return _split(x, y, np.arange(n), fold, "synthetic")


def load(source: str = "ptb-xl") -> Dataset:
    if source == "synthetic":
        return synthetic_ecg()
    return load_ptbxl()
