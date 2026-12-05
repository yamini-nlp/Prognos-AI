import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import TASKS
from utils.linear_shap import class_coefficients

shap = pytest.importorskip("shap")


def test_baseline_closed_form_matches_shap_library(trained_models):
    dataframe = trained_models["dataframe"]
    for task in TASKS:
        model = trained_models["baseline"][task]
        clf = model.pipeline.named_steps["clf"]
        for note in dataframe["note"].iloc[:3]:
            result = model.shap_decomposition(note)
            coef, intercept = class_coefficients(clf, result["pred_class"])
            explainer = shap.LinearExplainer((coef, intercept), model.background_mean.reshape(1, -1))
            expected = np.asarray(explainer.shap_values(result["x"].reshape(1, -1))).reshape(-1)
            assert result["values"] == pytest.approx(expected, abs=1e-8)


def test_hybrid_closed_form_matches_shap_library(trained_models):
    dataframe = trained_models["dataframe"]
    for task in TASKS:
        model = trained_models["hybrid"][task]
        for note in dataframe["note"].iloc[:3]:
            result = model.shap_decomposition(note)
            x_text, x_tab, _ = model._features(note, None)
            x_full = np.concatenate([x_text.toarray()[0], x_tab[0]])
            coef, intercept = class_coefficients(model.clf, result["pred_class"])
            explainer = shap.LinearExplainer((coef, intercept), model.background_mean.reshape(1, -1))
            expected = np.asarray(explainer.shap_values(x_full.reshape(1, -1))).reshape(-1)
            assert result["values"] == pytest.approx(expected, abs=1e-8)