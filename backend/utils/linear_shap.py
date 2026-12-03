import numpy as np
from typing import Tuple


class ShapBackgroundMissing(RuntimeError):
    pass


def class_coefficients(clf, pred_class: int) -> Tuple[np.ndarray, float]:
    coef = np.asarray(clf.coef_, dtype=np.float64)
    intercept = np.atleast_1d(np.asarray(clf.intercept_, dtype=np.float64))
    if coef.ndim == 1:
        return coef, float(intercept[0])
    if coef.shape[0] == 1:
        return coef[0], float(intercept[0])
    return coef[pred_class], float(intercept[pred_class])


def linear_shap(coef: np.ndarray, intercept: float, x: np.ndarray, background_mean: np.ndarray) -> dict:
    x = np.asarray(x, dtype=np.float64)
    mu = np.asarray(background_mean, dtype=np.float64)
    return {
        "values": coef * (x - mu),
        "base_value": float(intercept + coef @ mu),
        "logit": float(intercept + coef @ x),
    }