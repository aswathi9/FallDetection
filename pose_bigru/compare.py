"""Summary table + bar chart of every run in results/*.json (old runs live in results/archive/ and are skipped)."""
import glob, json
import pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

NAMES = {"gru_full_nested": "Pose BiGRU (ours)", "rf_full_nested": "Random forest (baseline)"}
rows = []
for f in sorted(glob.glob("results/*.json")):
    d = json.load(open(f)); rows.append(dict(model=d["model"], **{k: d["overall"][k] for k in ("acc", "precision", "recall", "f1", "auc")},
                     vid_recall=d.get("video", d["overall"])["recall"], vid_f1=d.get("video", d["overall"])["f1"]))
t = pd.DataFrame(rows).set_index("model").round(3)
print(t); t.to_csv("results/summary.csv")

cols = {"acc": "Accuracy", "precision": "Precision", "recall": "Recall", "f1": "F1", "auc": "AUC"}
p = t[list(cols)].rename(columns=cols, index=lambda m: NAMES.get(m, m))
ax = p.plot.bar(figsize=(9, 4.5), ylim=(0, 1.05), rot=0, width=0.8, title="Leave-one-subject-out results (nested validation)")
for c in ax.containers: ax.bar_label(c, fmt="%.2f", fontsize=8, padding=2)
ax.set_xlabel(""); ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=len(cols), frameon=False)
plt.tight_layout(); plt.savefig("results/comparison.png", dpi=150)
