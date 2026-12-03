import sys, time
sys.path.insert(0, ".")
import numpy as np
from sklearn.model_selection import train_test_split
from config import TASKS, GROQ_MODEL
from training.train import load_or_generate_data, get_label_column
from models import get_groq_model

N = int(sys.argv[1]) if len(sys.argv) > 1 else 60
df = load_or_generate_data(1200)
print("MODEL:", GROQ_MODEL, "| samples per task:", N)
for task in TASKS:
    y = df[get_label_column(task)].values
    _, va = train_test_split(np.arange(len(df)), test_size=0.2, random_state=42, stratify=y)
    sub = va[:N]
    m, ok, err, lat = get_groq_model(task), 0, 0, []
    for i in sub:
        try:
            s = time.perf_counter()
            pred, _, _ = m.predict(df["note"].iloc[i])
            lat.append(time.perf_counter() - s); ok += int(pred == y[i])
        except Exception as e:
            err += 1; print("  error:", str(e)[:100])
        time.sleep(1)
    n = len(sub) - err
    maj = np.bincount(y[sub]).max() / len(sub)
    print(f"[{task}] answered={n} errors={err} accuracy={ok / max(n, 1):.3f} "
          f"majority_on_subset={maj:.3f} mean_latency_s={np.mean(lat) if lat else float('nan'):.2f}")