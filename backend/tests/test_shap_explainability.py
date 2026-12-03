import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.sparse import hstack

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import TASKS
from utils.text_processing import preprocess_batch


def _margin(decision, pred):
    decision = np.asarray(decision)
    if decision.ndim == 1:
        return float(decision[0])
    return float(decision[0][pred])


def test_baseline_shap_values_are_scored_features(trained_models):
    note = trained_models["dataframe"]["note"].iloc[0]
    for task in TASKS:
        features = trained_models["baseline"][task].get_shap_values(note, n=10)
        assert 0 < len(features) <= 10
        for name, score in features:
            assert isinstance(name, str)
            assert isinstance(score, float)


def test_hybrid_shap_values_include_vitals(trained_models):
    note = trained_models["dataframe"]["note"].iloc[0]
    for task in TASKS:
        features = trained_models["hybrid"][task].get_shap_values(note, n=12)
        names = [name for name, _ in features]
        assert 0 < len(features) <= 12
        assert any(name.startswith("vitals: ") for name in names)


def test_baseline_shap_values_sum_to_model_margin(trained_models):
    dataframe = trained_models["dataframe"]
    for task in TASKS:
        model = trained_models["baseline"][task]
        for note in dataframe["note"].iloc[:5]:
            result = model.shap_decomposition(note)
            pred, _ = model.predict(note)
            processed = preprocess_batch([note], lemmatize=True)
            margin = _margin(model.pipeline.decision_function(processed), pred)
            assert result["values"].sum() + result["base_value"] == pytest.approx(result["logit"], abs=1e-6)
            assert result["logit"] == pytest.approx(margin, abs=1e-6)


def test_hybrid_shap_values_sum_to_model_margin(trained_models):
    dataframe = trained_models["dataframe"]
    vitals = {"age": 72, "hr": 104, "sbp": 98, "dbp": 60, "rr": 22, "spo2": 91, "temp": 100.4}
    for task in TASKS:
        model = trained_models["hybrid"][task]
        for note in dataframe["note"].iloc[:5]:
            for tabular in (None, vitals):
                result = model.shap_decomposition(note, tabular=tabular)
                pred, _ = model.predict(note, tabular=tabular)
                processed = preprocess_batch([note], lemmatize=True)
                X = hstack([model.tfidf.transform(processed), model._tabular_row(tabular)])
                margin = _margin(model.clf.decision_function(X), pred)
                assert result["values"].sum() + result["base_value"] == pytest.approx(result["logit"], abs=1e-6)
                assert result["logit"] == pytest.approx(margin, abs=1e-6)


def test_baseline_shap_differs_from_tfidf_weights(trained_models):
    note = trained_models["dataframe"]["note"].iloc[0]
    for task in TASKS:
        model = trained_models["baseline"][task]
        weights = dict(model.get_top_features(note, n=1000))
        shap_values = dict(model.get_shap_values(note, n=1000))
        common = set(weights) & set(shap_values)
        assert common
        assert any(abs(weights[k] - shap_values[k]) > 1e-6 for k in common)