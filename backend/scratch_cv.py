import sys, warnings
sys.path.insert(0, ".")
warnings.filterwarnings("ignore")
import numpy as np
from scipy.sparse import hstack
from sklearn.model_selection import StratifiedKFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

from config import TASKS
from training.train import load_or_generate_data, get_label_column
from utils.text_processing import preprocess_batch
from utils.feature_engineering import build_tabular_matrix, TABULAR_FEATURES

df = load_or_generate_data(1200)
texts = preprocess_batch(df["note"].tolist(), lemmatize=True)
tab = df[TABULAR_FEATURES]

def lr(C): return LogisticRegression(C=C, max_iter=1000, class_weight="balanced", solver="lbfgs")

for task in TASKS:
    y = df[get_label_column(task)].values
    avg = "binary" if len(np.unique(y)) == 2 else "weighted"
    out = {k: ([], []) for k in ("majority", "baseline", "hybrid", "tabular_only")}
    for tr, va in StratifiedKFold(5, shuffle=True, random_state=42).split(texts, y):
        ttr, tva = [texts[i] for i in tr], [texts[i] for i in va]
        maj = np.bincount(y[tr]).argmax()
        out["majority"][0].append(accuracy_score(y[va], np.full(len(va), maj)))
        out["majority"][1].append(f1_score(y[va], np.full(len(va), maj), average=avg, zero_division=0))

        v1 = TfidfVectorizer(max_features=20000, ngram_range=(1, 3), sublinear_tf=True, min_df=2,
                             max_df=0.95, token_pattern=r"\b[a-zA-Z][a-zA-Z0-9_]*\b")
        p = lr(1.0).fit(v1.fit_transform(ttr), y[tr]).predict(v1.transform(tva))
        out["baseline"][0].append(accuracy_score(y[va], p)); out["baseline"][1].append(f1_score(y[va], p, average=avg))

        v2 = TfidfVectorizer(max_features=15000, ngram_range=(1, 2), sublinear_tf=True, min_df=2, max_df=0.95)
        Ttr, sc = build_tabular_matrix(tab.iloc[tr], fit=True)
        Tva, _ = build_tabular_matrix(tab.iloc[va], scaler=sc)
        Xtr = hstack([v2.fit_transform(ttr), Ttr]).tocsr()
        Xva = hstack([v2.transform(tva), Tva]).tocsr()
        p = lr(0.8).fit(Xtr, y[tr]).predict(Xva)
        out["hybrid"][0].append(accuracy_score(y[va], p)); out["hybrid"][1].append(f1_score(y[va], p, average=avg))

        p = lr(0.8).fit(Ttr, y[tr]).predict(Tva)
        out["tabular_only"][0].append(accuracy_score(y[va], p)); out["tabular_only"][1].append(f1_score(y[va], p, average=avg))

    print(f"\n[{task}] 5-fold stratified CV (vectoriser + scaler fit inside each fold)")
    for k, (a, f) in out.items():
        print(f"  {k:13s} acc={np.mean(a):.3f} ± {np.std(a):.3f}   f1={np.mean(f):.3f} ± {np.std(f):.3f}")