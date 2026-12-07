import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import TASKS

DEFAULT_VITALS = {
    "age": 50,
    "gender": 0,
    "hr": 80,
    "sbp": 120,
    "dbp": 80,
    "rr": 16,
    "spo2": 98,
    "temp": 98.6,
    "n_comorbidities": 2,
    "n_meds": 3,
    "prior_admissions": 0,
}


def test_predict_without_tabular_matches_default_vitals(trained_models):
    dataframe = trained_models["dataframe"]
    note = dataframe["note"].iloc[0]

    for task in TASKS:
        model = trained_models["hybrid"][task]
        _, proba_none = model.predict(note)
        _, proba_empty = model.predict(note, tabular={})
        _, proba_defaults = model.predict(note, tabular=DEFAULT_VITALS)

        assert proba_none == pytest.approx(proba_empty)
        assert proba_none == pytest.approx(proba_defaults)


def test_hybrid_explanation_excludes_numeric_tokens_and_includes_vitals(trained_models):
    dataframe = trained_models["dataframe"]
    note = dataframe["note"].iloc[0]

    for task in TASKS:
        model = trained_models["hybrid"][task]
        features = model.get_feature_importances(note, n=12)
        names = [name for name, _ in features]

        assert 0 < len(features) <= 12
        assert any(name.startswith("vitals: ") for name in names)
        for name, score in features:
            assert isinstance(score, float)
            if name.startswith("vitals: "):
                continue
            assert "numeric_measure" not in name
            assert not any(part.isdigit() for part in name.split())