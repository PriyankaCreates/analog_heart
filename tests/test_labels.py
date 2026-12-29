import pandas as pd

from analogheart.data import mi_vs_normal_labels

STM = pd.DataFrame(
    {"diagnostic": [1, 1, 1, 0], "diagnostic_class": ["NORM", "MI", "STTC", None]},
    index=["NORM", "IMI", "NDT", "SR"],
)


def test_mi_vs_normal_label_rules():
    db = pd.DataFrame(
        {
            "scp_codes": [
                "{'NORM': 100.0, 'SR': 0.0}",  # normal
                "{'IMI': 50.0, 'NDT': 100.0}",  # MI (with other findings)
                "{'NDT': 100.0}",  # other abnormality -> excluded
                "{'NORM': 80.0, 'NDT': 50.0}",  # not purely normal -> excluded
            ],
            "strat_fold": [1, 2, 3, 4],
            "filename_lr": ["a", "b", "c", "d"],
        },
        index=[1, 2, 3, 4],
    )
    lab = mi_vs_normal_labels(db, STM)
    assert list(lab.index) == [1, 2]
    assert list(lab["y"]) == [0, 1]
