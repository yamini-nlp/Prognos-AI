import sys; sys.path.insert(0, ".")
from models import get_baseline
from training.train import load_or_generate_data

b = get_baseline("readmission")
for note in load_or_generate_data(1200)["note"].iloc[:20]:
    a = dict(b.get_top_features(note, n=1000)); s = dict(b.get_shap_values(note, n=1000))
    common = set(a) & set(s)
    print(len(a), len(s), max(abs(a[k] - s[k]) for k in common) if common else None)