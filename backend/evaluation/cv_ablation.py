import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold

from config import TASKS
from training.train import get_label_column, load_or_generate_data
from utils.feature_engineering import TABULAR_FEATURES, build_tabular_matrix
from utils.text_processing import preprocess_batch

warnings.filterwarnings("ignore")

N_SAMPLES = 1200
N_SPLITS = 5
N_REPEATS = 3
SEED = 42

VARIANTS = ["majority", "text_letter_tokens", "text_numeric_tokens", "tabular_only", "hybrid"]
PAIRS = [
    ("hybrid", "text_letter_tokens"),
    ("hybrid", "tabular_only"),
    ("text_numeric_tokens", "text_letter_tokens"),
]


def make_classifier(c: float) -> LogisticRegression:
    return LogisticRegression(C=c, max_iter=1000, class_weight="balanced", solver="lbfgs")


def auc_score(y_true: np.ndarray, proba: np.ndarray) -> float:
    if proba.shape[1] == 2:
        return float(roc_auc_score(y_true, proba[:, 1]))
    return float(roc_auc_score(y_true, proba, multi_class="ovr", average="weighted"))


def evaluate(clf: LogisticRegression, x_train, y_train: np.ndarray, x_val, y_val: np.ndarray) -> tuple[float, float, float]:
    clf.fit(x_train, y_train)
    pred = clf.predict(x_val)
    proba = clf.predict_proba(x_val)
    return (
        float(accuracy_score(y_val, pred)),
        float(balanced_accuracy_score(y_val, pred)),
        auc_score(y_val, proba),
    )


def evaluate_majority(y_train: np.ndarray, y_val: np.ndarray) -> tuple[float, float, float]:
    majority = int(np.bincount(y_train).argmax())
    pred = np.full(len(y_val), majority)
    return (
        float(accuracy_score(y_val, pred)),
        float(balanced_accuracy_score(y_val, pred)),
        0.5,
    )


def run_task(task: str, texts: list[str], tab, labels: np.ndarray) -> None:
    results: dict[str, list[tuple[float, float, float]]] = {name: [] for name in VARIANTS}
    splitter = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=SEED)

    for train_idx, val_idx in splitter.split(texts, labels):
        train_text = [texts[i] for i in train_idx]
        val_text = [texts[i] for i in val_idx]
        y_train, y_val = labels[train_idx], labels[val_idx]

        x_tab_train, scaler = build_tabular_matrix(tab.iloc[train_idx], fit=True)
        x_tab_val, _ = build_tabular_matrix(tab.iloc[val_idx], scaler=scaler)

        results["majority"].append(evaluate_majority(y_train, y_val))

        letter_vec = TfidfVectorizer(
            max_features=20000, ngram_range=(1, 3), sublinear_tf=True, min_df=2,
            max_df=0.95, token_pattern=r"\b[a-zA-Z][a-zA-Z0-9_]*\b",
        )
        results["text_letter_tokens"].append(
            evaluate(make_classifier(1.0), letter_vec.fit_transform(train_text), y_train, letter_vec.transform(val_text), y_val)
        )

        numeric_vec = TfidfVectorizer(
            max_features=20000, ngram_range=(1, 3), sublinear_tf=True, min_df=2, max_df=0.95,
        )
        results["text_numeric_tokens"].append(
            evaluate(make_classifier(1.0), numeric_vec.fit_transform(train_text), y_train, numeric_vec.transform(val_text), y_val)
        )

        results["tabular_only"].append(evaluate(make_classifier(0.8), x_tab_train, y_train, x_tab_val, y_val))

        hybrid_vec = TfidfVectorizer(
            max_features=15000, ngram_range=(1, 2), sublinear_tf=True, min_df=2, max_df=0.95,
        )
        x_train = hstack([hybrid_vec.fit_transform(train_text), x_tab_train]).tocsr()
        x_val = hstack([hybrid_vec.transform(val_text), x_tab_val]).tocsr()
        results["hybrid"].append(evaluate(make_classifier(0.8), x_train, y_train, x_val, y_val))

    arrays = {name: np.array(values) for name, values in results.items()}
    n_folds = len(arrays["hybrid"])
    print(f"\n[{task}] {N_SPLITS}x{N_REPEATS} repeated stratified CV, {n_folds} folds (mean ± sd across folds)")
    for name in VARIANTS:
        mean, std = arrays[name].mean(axis=0), arrays[name].std(axis=0)
        print(
            f"  {name:20s} acc={mean[0]:.3f}±{std[0]:.3f}  "
            f"bal_acc={mean[1]:.3f}±{std[1]:.3f}  auc={mean[2]:.3f}±{std[2]:.3f}"
        )
    for a, b in PAIRS:
        diff = arrays[a] - arrays[b]
        print(
            f"  paired diff {a} - {b}: "
            f"acc={diff[:, 0].mean():+.3f}±{diff[:, 0].std():.3f}  "
            f"auc={diff[:, 2].mean():+.3f}±{diff[:, 2].std():.3f}"
        )


def main() -> None:
    df = load_or_generate_data(N_SAMPLES)
    texts = preprocess_batch(df["note"].tolist(), lemmatize=True)
    tab = df[TABULAR_FEATURES]
    for task in TASKS:
        labels = df[get_label_column(task)].to_numpy()
        run_task(task, texts, tab, labels)


if __name__ == "__main__":
    main()