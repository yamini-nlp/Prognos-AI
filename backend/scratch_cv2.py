import sys, warnings
sys.path.insert(0, ".")
warnings.filterwarnings("ignore")
import numpy as np
from scipy.sparse import hstack
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score

from training.train import load_or_generate_data, get_label_column
from utils.text_processing import preprocess_batch
from utils.feature_engineering import build_tabular_matrix, TABULAR_FEATURES

df = load_or_generate_data(1200)
texts = preprocess_batch(df["note"].tolist(), lemmatize=True)
tab = df[TABULAR_FEATURES]

def lr(C):
    return LogisticRegression(C=C, max_iter=1000, class_weight="balanced", solver="lbfgs")

def auc(y, p):
    return roc_auc_score(y, p[:, 1]) if p.shape[1] == 2 else roc_auc_score(y, p, multi_class="ovr", average="weighted")

def evaluate(clf, Xtr, ytr, Xva, yva):
    clf.fit(Xtr, ytr)
    pred, proba = clf.predict(Xva), clf.predict_proba(Xva)
    return accuracy_score(yva, pred), balanced_accuracy_score(yva, pred), auc(yva, proba)

NAMES = ["text_letter_tokens", "text_numeric_tokens", "tabular_only", "hybrid"]

for task in ("readmission", "los_band"):
    y = df[get_label_column(task)].values
    res = {n: [] for n in NAMES}
    for tr, va in RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=42).split(texts, y):
        ttr, tva = [texts[i] for i in tr], [texts[i] for i in va]
        Ttr, sc = build_tabular_matrix(tab.iloc[tr], fit=True)
        Tva, _ = build_tabular_matrix(tab.iloc[va], scaler=sc)

        v1 = TfidfVectorizer(max_features=20000, ngram_range=(1, 3), sublinear_tf=True, min_df=2,
                             max_df=0.95, token_pattern=r"\b[a-zA-Z][a-zA-Z0-9_]*\b")
        res["text_letter_tokens"].append(evaluate(lr(1.0), v1.fit_transform(ttr), y[tr], v1.transform(tva), y[va]))

        v1n = TfidfVectorizer(max_features=20000, ngram_range=(1, 3), sublinear_tf=True, min_df=2, max_df=0.95)
        res["text_numeric_tokens"].append(evaluate(lr(1.0), v1n.fit_transform(ttr), y[tr], v1n.transform(tva), y[va]))

        res["tabular_only"].append(evaluate(lr(0.8), Ttr, y[tr], Tva, y[va]))

        v2 = TfidfVectorizer(max_features=15000, ngram_range=(1, 2), sublinear_tf=True, min_df=2, max_df=0.95)
        Xtr = hstack([v2.fit_transform(ttr), Ttr]).tocsr()
        Xva = hstack([v2.transform(tva), Tva]).tocsr()
        res["hybrid"].append(evaluate(lr(0.8), Xtr, y[tr], Xva, y[va]))

    arr = {n: np.array(v) for n, v in res.items()}
    print(f"\n[{task}] 5x3 repeated stratified CV, {len(arr['hybrid'])} folds (mean ± sd across folds)")
    for n in NAMES:
        m, s = arr[n].mean(0), arr[n].std(0)
        print(f"  {n:20s} acc={m[0]:.3f}±{s[0]:.3f}  bal_acc={m[1]:.3f}±{s[1]:.3f}  auc={m[2]:.3f}±{s[2]:.3f}")
    for a, b in [("hybrid", "text_letter_tokens"), ("hybrid", "tabular_only"), ("text_numeric_tokens", "text_letter_tokens")]:
        d = arr[a] - arr[b]
        print(f"  paired diff {a} - {b}: acc={d[:,0].mean():+.3f}±{d[:,0].std():.3f}  auc={d[:,2].mean():+.3f}±{d[:,2].std():.3f}")