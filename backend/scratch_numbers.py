import sys, time, json, platform
sys.path.insert(0, ".")
import numpy as np, pandas, sklearn
from sklearn.model_selection import train_test_split

from config import TASKS, TASK_LABELS, MODEL_DIR
from training.train import train_all_models, load_or_generate_data, get_label_column
from models import get_baseline, get_hybrid
from utils.feature_engineering import TABULAR_FEATURES

print("ENV:", platform.platform(), "| Python", platform.python_version(),
      "| sklearn", sklearn.__version__, "| numpy", np.__version__, "| pandas", pandas.__version__)

N = 1200
t0 = time.perf_counter()
results = train_all_models(n_samples=N, force_regenerate=True)
print(f"\nTRAIN WALL TIME: {time.perf_counter() - t0:.1f}s (data gen + preprocessing + 3 tasks x 2 models)")

df = load_or_generate_data(N)
print("\nDATASET rows:", len(df), "| specialty counts:", df["specialty"].value_counts().to_dict())

for task in TASKS:
    y = df[get_label_column(task)].values
    labels = TASK_LABELS[task]
    _, va = train_test_split(np.arange(len(df)), test_size=0.2, random_state=42, stratify=y)
    yv = y[va]
    print(f"\n[{task}] class share (full): {dict(zip(labels, np.round(np.bincount(y) / len(y), 3)))}")
    print(f"[{task}] validation n={len(va)} | majority-class accuracy={np.bincount(yv).max() / len(yv):.3f}")
    for kind in ("baseline", "hybrid"):
        m = results[task][kind]
        roc = f" roc_auc={m['roc_auc']}" if "roc_auc" in m else ""
        print(f"[{task}] {kind}: acc={m['accuracy']} prec={m['precision']} rec={m['recall']} f1={m['f1']}{roc}")
        print("    confusion_matrix =", m["confusion_matrix"])
        print("    per_class =", json.dumps(m["per_class"]))

row = df.iloc[0]
note = row["note"]
tab = {c: float(row[c]) for c in TABULAR_FEATURES}
b, h = get_baseline("readmission"), get_hybrid("readmission")
b.predict(note); h.predict(note, tabular=tab)          # warm-up (loads from disk)

def latency(fn, n=100):
    ts = []
    for _ in range(n):
        s = time.perf_counter(); fn(); ts.append((time.perf_counter() - s) * 1000)
    return np.percentile(ts, [50, 95])

print("\nLATENCY ms (p50, p95), incl. preprocessing, single note:")
print("  baseline:", np.round(latency(lambda: b.predict(note)), 1))
print("  hybrid:  ", np.round(latency(lambda: h.predict(note, tabular=tab)), 1))
print("ARTIFACTS: %d pkl files, %.2f MB total" % (
    len(list(MODEL_DIR.glob("*.pkl"))), sum(p.stat().st_size for p in MODEL_DIR.glob("*.pkl")) / 1e6))