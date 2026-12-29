"""A folds-only download (as in the Colab demo) loads with the saved training statistics."""
import json

import numpy as np
import pandas as pd

from analogheart.data import LEADS, load_ptbxl


def _write_record(base, sig):
    import wfdb

    base.parent.mkdir(parents=True, exist_ok=True)
    wfdb.wrsamp(base.name, fs=100, units=["mV"] * 12, sig_name=LEADS, p_signal=sig, fmt=["16"] * 12, write_dir=str(base.parent))


def test_folds_only_download(tmp_path):
    raw = tmp_path / "ptb-xl"
    rng = np.random.default_rng(0)
    rows = []
    codes = ["{'NORM': 100.0}", "{'IMI': 100.0}", "{'NORM': 100.0}", "{'IMI': 50.0}"]
    for i, (fold, code) in enumerate(zip([9, 10, 10, 10], codes), start=1):
        fn = f"records100/00000/{i:05d}_lr"
        if i != 4:  # record 4 was never downloaded
            _write_record(raw / fn, rng.normal(0, 0.2, size=(1000, 12)))
        rows.append({"ecg_id": i, "scp_codes": code, "strat_fold": fold, "filename_lr": fn})
    pd.DataFrame(rows).to_csv(raw / "ptbxl_database.csv", index=False)
    pd.DataFrame({"diagnostic": [1, 1], "diagnostic_class": ["NORM", "MI"]}, index=["NORM", "IMI"]).to_csv(raw / "scp_statements.csv")
    stats = tmp_path / "lead_stats.json"
    stats.write_text(json.dumps({"mean": [0.0] * 12, "std": [0.2] * 12}))
    ds = load_ptbxl(tmp_path, lead_stats=stats)
    assert len(ds.train.y) == 0 and len(ds.val.y) == 1 and list(ds.test.y) == [1, 0]
    assert abs(ds.test.x.std() - 1.0) < 0.05
