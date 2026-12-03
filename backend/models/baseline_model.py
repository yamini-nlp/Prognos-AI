import numpy as np
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from typing import List, Tuple, Optional

from utils.text_processing import preprocess_batch
from utils.metrics import compute_metrics
from utils.linear_shap import ShapBackgroundMissing, class_coefficients, linear_shap
from config import MODEL_DIR, TASK_LABELS


class BaselineModel:
    def __init__(self, task: str, classifier: str = "logreg"):
        self.task = task
        self.classifier_type = classifier
        self.pipeline: Optional[Pipeline] = None
        self.background_mean: Optional[np.ndarray] = None
        self.labels = TASK_LABELS.get(task, [])
        self._model_path = MODEL_DIR / f"baseline_{task}.pkl"

    def _build_pipeline(self) -> Pipeline:
        vectorizer = TfidfVectorizer(
            max_features=20000,
            ngram_range=(1, 3),
            sublinear_tf=True,
            min_df=2,
            max_df=0.95,
            analyzer="word",
            token_pattern=r"\b[a-zA-Z][a-zA-Z0-9_]*\b",
        )
        clf = LogisticRegression(
            C=1.0,
            max_iter=1000,
            class_weight="balanced",
            solver="lbfgs",
        )
        return Pipeline([("tfidf", vectorizer), ("clf", clf)])

    def train(self, texts: List[str], labels: np.ndarray) -> dict:
        processed = preprocess_batch(texts, lemmatize=True)
        X_train, X_val, y_train, y_val = train_test_split(
            processed, labels, test_size=0.2, random_state=42, stratify=labels
        )
        self.pipeline = self._build_pipeline()
        self.pipeline.fit(X_train, y_train)
        train_matrix = self.pipeline.named_steps["tfidf"].transform(X_train)
        self.background_mean = np.asarray(train_matrix.mean(axis=0)).ravel()

        y_pred = self.pipeline.predict(X_val)
        y_proba = self.pipeline.predict_proba(X_val)
        metrics = compute_metrics(y_val, y_pred, y_proba, labels=self.labels)
        self.save()
        return metrics

    def predict(self, text: str) -> Tuple[int, np.ndarray]:
        if self.pipeline is None:
            self.load()
        assert self.pipeline is not None
        processed = preprocess_batch([text], lemmatize=True)
        pred = self.pipeline.predict(processed)[0]
        proba = self.pipeline.predict_proba(processed)[0]
        return int(pred), proba.tolist()

    def get_top_features(self, text: str, n: int = 15) -> List[Tuple[str, float]]:
        if self.pipeline is None:
            self.load()
        assert self.pipeline is not None
        processed = preprocess_batch([text], lemmatize=True)
        tfidf = self.pipeline.named_steps["tfidf"]
        clf = self.pipeline.named_steps["clf"]
        vec = tfidf.transform(processed)
        feature_names = np.array(tfidf.get_feature_names_out())

        pred_class = int(self.pipeline.predict(processed)[0])
        coefs, _ = class_coefficients(clf, pred_class)
        tfidf_scores = vec.toarray()[0]
        scores = tfidf_scores * coefs
        top_idx = np.argsort(np.abs(scores))[-n:][::-1]
        return [(str(feature_names[i]), float(scores[i])) for i in top_idx if tfidf_scores[i] > 0]

    def shap_decomposition(self, text: str) -> dict:
        if self.pipeline is None:
            self.load()
        assert self.pipeline is not None
        if self.background_mean is None:
            raise ShapBackgroundMissing("SHAP background is missing for this model. Retrain the models and try again.")
        processed = preprocess_batch([text], lemmatize=True)
        tfidf = self.pipeline.named_steps["tfidf"]
        clf = self.pipeline.named_steps["clf"]
        x = tfidf.transform(processed).toarray()[0]
        pred_class = int(self.pipeline.predict(processed)[0])
        coef, intercept = class_coefficients(clf, pred_class)
        result = linear_shap(coef, intercept, x, self.background_mean)
        result["x"] = x
        result["feature_names"] = [str(f) for f in tfidf.get_feature_names_out()]
        result["pred_class"] = pred_class
        return result

    def get_shap_values(self, text: str, n: int = 15) -> List[Tuple[str, float]]:
        result = self.shap_decomposition(text)
        values = result["values"]
        names = result["feature_names"]
        present = [i for i in np.nonzero(result["x"])[0] if values[i] != 0]
        present.sort(key=lambda i: abs(values[i]), reverse=True)
        return [(names[i], float(values[i])) for i in present[:n]]

    def save(self):
        MODEL_DIR.mkdir(exist_ok=True)
        joblib.dump({"pipeline": self.pipeline, "background_mean": self.background_mean}, self._model_path)

    def load(self):
        if self._model_path.exists():
            bundle = joblib.load(self._model_path)
            if isinstance(bundle, dict):
                self.pipeline = bundle["pipeline"]
                self.background_mean = bundle.get("background_mean")
            else:
                self.pipeline = bundle
                self.background_mean = None
        else:
            raise FileNotFoundError("No saved baseline model. Run /train first.")

    @property
    def is_trained(self) -> bool:
        return self._model_path.exists()