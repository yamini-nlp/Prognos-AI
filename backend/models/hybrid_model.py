import numpy as np
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from scipy.sparse import hstack
from typing import List, Optional, Tuple

from utils.text_processing import preprocess_batch
from utils.feature_engineering import (
    build_tabular_matrix,
    build_single_tabular,
    get_tabular_feature_names,
)
from utils.metrics import compute_metrics
from utils.linear_shap import ShapBackgroundMissing, class_coefficients, linear_shap
from config import MODEL_DIR, TASK_LABELS

VITALS_LABELS = {
    "age": "age",
    "gender": "sex",
    "hr": "heart rate",
    "sbp": "systolic BP",
    "dbp": "diastolic BP",
    "rr": "resp. rate",
    "spo2": "SpO2",
    "temp": "temperature",
    "n_comorbidities": "comorbidities",
    "n_meds": "medications",
    "prior_admissions": "prior admissions",
    "pulse_pressure": "pulse pressure",
    "shock_index": "shock index",
    "age_group_elderly": "age 65+",
    "tachycardic": "tachycardia",
    "hypotensive": "hypotension",
    "hypoxic": "hypoxia",
    "tachypneic": "tachypnea",
}

BINARY_FEATURES = {"age_group_elderly", "tachycardic", "hypotensive", "hypoxic", "tachypneic"}


def _format_value(name: str, value: float) -> str:
    if name in BINARY_FEATURES:
        return "yes" if value >= 0.5 else "no"
    if name == "gender":
        return "female" if value >= 0.5 else "male"
    if name == "shock_index":
        return f"{value:.2f}"
    if abs(value - round(value)) < 0.05:
        return f"{value:.0f}"
    return f"{value:.1f}"


def _is_noise_feature(feature: str) -> bool:
    for part in feature.split():
        if "numeric_measure" in part:
            return True
        if part.replace(".", "").replace(",", "").isdigit():
            return True
    return False


class HybridModel:
    def __init__(self, task: str):
        self.task = task
        self.labels = TASK_LABELS.get(task, [])
        self.tfidf: Optional[TfidfVectorizer] = None
        self.scaler: Optional[StandardScaler] = None
        self.clf: Optional[LogisticRegression] = None
        self.background_mean: Optional[np.ndarray] = None
        self._model_path = MODEL_DIR / f"hybrid_{task}.pkl"

    def train(self, texts: List[str], tabular_df, labels: np.ndarray) -> dict:
        processed = preprocess_batch(texts, lemmatize=True)
        idx_train, idx_val = train_test_split(
            np.arange(len(labels)), test_size=0.2, random_state=42, stratify=labels
        )
        train_text = [processed[i] for i in idx_train]
        val_text = [processed[i] for i in idx_val]
        y_train, y_val = labels[idx_train], labels[idx_val]

        X_tab_train, self.scaler = build_tabular_matrix(tabular_df.iloc[idx_train], fit=True)
        X_tab_val, _ = build_tabular_matrix(tabular_df.iloc[idx_val], scaler=self.scaler)

        self.tfidf = TfidfVectorizer(
            max_features=15000,
            ngram_range=(1, 2),
            sublinear_tf=True,
            min_df=2,
            max_df=0.95,
        )
        X_text_train = self.tfidf.fit_transform(train_text)
        X_text_val = self.tfidf.transform(val_text)

        X_train = hstack([X_text_train, X_tab_train]).tocsr()
        X_val = hstack([X_text_val, X_tab_val]).tocsr()
        self.background_mean = np.asarray(X_train.mean(axis=0)).ravel()

        self.clf = LogisticRegression(
            C=0.8, max_iter=1000, class_weight="balanced",
            solver="lbfgs",
        )
        self.clf.fit(X_train, y_train)

        y_pred = self.clf.predict(X_val)
        y_proba = self.clf.predict_proba(X_val)
        metrics = compute_metrics(y_val, y_pred, y_proba, labels=self.labels)
        self.save()
        return metrics

    def _ensure_loaded(self):
        if self.clf is None or self.tfidf is None or self.scaler is None:
            self.load()
        if self.clf is None or self.tfidf is None or self.scaler is None:
            raise FileNotFoundError("No saved hybrid model. Run /train first.")

    def _tabular_row(self, tabular: Optional[dict]) -> np.ndarray:
        assert self.scaler is not None
        return build_single_tabular(tabular or {}, scaler=self.scaler)

    def _features(self, text: str, tabular: Optional[dict]):
        assert self.tfidf is not None
        processed = preprocess_batch([text], lemmatize=True)
        X_text = self.tfidf.transform(processed)
        X_tab = np.asarray(self._tabular_row(tabular), dtype=np.float64)
        X = hstack([X_text, X_tab])
        return X_text, X_tab, X

    def predict(self, text: str, tabular: Optional[dict] = None) -> Tuple[int, List[float]]:
        self._ensure_loaded()
        assert self.clf is not None
        _, _, X = self._features(text, tabular)
        pred = int(self.clf.predict(X)[0])
        proba = self.clf.predict_proba(X)[0].tolist()
        return pred, proba

    def shap_decomposition(self, text: str, tabular: Optional[dict] = None) -> dict:
        self._ensure_loaded()
        assert self.clf is not None
        if self.background_mean is None:
            raise ShapBackgroundMissing("SHAP background is missing for this model. Retrain the models and try again.")
        X_text, X_tab, X = self._features(text, tabular)
        pred_class = int(self.clf.predict(X)[0])
        coef, intercept = class_coefficients(self.clf, pred_class)
        x_full = np.concatenate([X_text.toarray()[0], X_tab[0]])
        result = linear_shap(coef, intercept, x_full, self.background_mean)
        result["pred_class"] = pred_class
        result["n_text"] = int(X_text.shape[1])
        return result

    def _scores(
        self, text: str, tabular: Optional[dict], method: str
    ) -> Tuple[List[str], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        self._ensure_loaded()
        assert self.clf is not None and self.tfidf is not None and self.scaler is not None
        feature_names = [str(f) for f in self.tfidf.get_feature_names_out()]
        n_text = len(feature_names)
        X_text, X_tab, X = self._features(text, tabular)
        x_text = X_text.toarray()[0]
        tab_raw = self.scaler.inverse_transform(X_tab)[0]
        if method == "shap":
            values = np.asarray(self.shap_decomposition(text, tabular)["values"], dtype=np.float64)
        else:
            pred_class = int(self.clf.predict(X)[0])
            coef, _ = class_coefficients(self.clf, pred_class)
            values = coef * np.concatenate([x_text, X_tab[0]])
        return feature_names, x_text, values[:n_text], values[n_text:], tab_raw

    def _rank(
        self,
        feature_names: List[str],
        x_text: np.ndarray,
        text_scores: np.ndarray,
        tab_scores: np.ndarray,
        tab_raw: np.ndarray,
        n: int,
    ) -> List[Tuple[str, float]]:
        text_candidates = [
            (feature_names[i], float(text_scores[i]))
            for i in np.nonzero(x_text)[0]
            if text_scores[i] != 0 and not _is_noise_feature(feature_names[i])
        ]
        tab_names = get_tabular_feature_names()[: len(tab_scores)]
        vitals_candidates = [
            (
                f"vitals: {VITALS_LABELS.get(name, name)} {_format_value(name, float(tab_raw[i]))}",
                float(tab_scores[i]),
            )
            for i, name in enumerate(tab_names)
            if tab_scores[i] != 0
        ]
        k_vitals = min(4, n // 3)
        vitals_top = sorted(vitals_candidates, key=lambda p: abs(p[1]), reverse=True)[:k_vitals]
        text_top = sorted(text_candidates, key=lambda p: abs(p[1]), reverse=True)[: n - len(vitals_top)]
        return sorted(text_top + vitals_top, key=lambda p: abs(p[1]), reverse=True)

    def _explain(self, text: str, n: int, tabular: Optional[dict], method: str) -> List[Tuple[str, float]]:
        feature_names, x_text, text_scores, tab_scores, tab_raw = self._scores(text, tabular, method)
        return self._rank(feature_names, x_text, text_scores, tab_scores, tab_raw, n)

    def get_feature_importances(self, text: str, n: int = 12, tabular: Optional[dict] = None) -> List[Tuple[str, float]]:
        return self._explain(text, n, tabular, "tfidf")

    def get_shap_values(self, text: str, n: int = 12, tabular: Optional[dict] = None) -> List[Tuple[str, float]]:
        return self._explain(text, n, tabular, "shap")

    def save(self):
        MODEL_DIR.mkdir(exist_ok=True)
        joblib.dump(
            {
                "tfidf": self.tfidf,
                "scaler": self.scaler,
                "clf": self.clf,
                "background_mean": self.background_mean,
            },
            self._model_path,
        )

    def load(self):
        if self._model_path.exists():
            bundle = joblib.load(self._model_path)
            self.tfidf = bundle["tfidf"]
            self.scaler = bundle["scaler"]
            self.clf = bundle["clf"]
            self.background_mean = bundle.get("background_mean")
        else:
            raise FileNotFoundError("No saved hybrid model. Run /train first.")

    @property
    def is_trained(self) -> bool:
        return self._model_path.exists()