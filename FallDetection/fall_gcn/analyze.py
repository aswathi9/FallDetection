"""Step 5: predictions -> metrics tables + robustness plots.

Metrics treat FALL as the positive class. Reported as mean +- std over training seeds,
with predictions pooled over the 4 leave-one-subject-out folds.
  window level : every non-ambiguous window
  clip level   : a clip is predicted FALL if its highest window probability >= 0.5
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

THR = 0.5


def prf(y, p):
    tp = int(((y == 1) & (p == 1)).sum()); fp = int(((y == 0) & (p == 1)).sum())
    fn = int(((y == 1) & (p == 0)).sum()); tn = int(((y == 0) & (p == 0)).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return dict(acc=(tp + tn) / max(1, len(y)), precision=prec, recall=rec, f1=f1, n=len(y))


def window_metrics(d):
    d = d[d["label"] >= 0]
    return prf(d["label"].values, (d["prob"].values >= THR).astype(int))


def clip_metrics(d):
    c = d.groupby("clip").agg(prob=("prob", "max"), kind=("kind", "first"))
    return prf((c["kind"] == "Fall").astype(int).values, (c["prob"].values >= THR).astype(int))


def table(df, level, group_cols, subset=None):
    fn = window_metrics if level == "window" else clip_metrics
    rows = []
    for keys, g in df.groupby(group_cols + ["seed"]):
        if subset is not None:
            g = g[subset(g)]
        if len(g) == 0:
            continue
        rows.append({**dict(zip(group_cols + ["seed"], keys)), **fn(g)})
    r = pd.DataFrame(rows)
    agg = r.groupby(group_cols)[["acc", "precision", "recall", "f1"]].agg(["mean", "std"])
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    agg["n"] = r.groupby(group_cols)["n"].first()
    return agg.round(3)


def main(results="results"):
    res = Path(results)
    df = pd.read_csv(res / "preds.csv")
    out = []

    def emit(title, t):
        out.append(f"\n### {title}\n\n" + t.to_markdown())
        t.to_csv(res / (title.lower().replace(" ", "_").replace("/", "_") + ".csv"))

    clean = df[df.condition == "clean"]
    emit("Clean - window level", table(clean, "window", ["variant"]))
    emit("Clean - clip level", table(clean, "clip", ["variant"]))
    emit("Clean per held-out subject - clip level", table(clean, "clip", ["variant", "subject"]))

    # low light vs normal light (clean input)
    for lvl in ("window", "clip"):
        t = pd.concat({"normal light": table(clean, lvl, ["variant"], lambda g: ~g.low_light),
                       "low light": table(clean, lvl, ["variant"], lambda g: g.low_light)},
                      names=["lighting"])
        emit(f"Lighting - {lvl} level", t)

    # synthetic occlusion
    occ = table(df, "window", ["variant", "condition"])
    emit("Occlusion - window level", occ)
    emit("Occlusion - clip level", table(df, "clip", ["variant", "condition"]))

    (res / "report_tables.md").write_text("\n".join(out))
    print("\n".join(out))

    # plot: F1 vs occlusion level
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), sharey=True)
    for ax, (prefix, xs, title) in zip(axes, [
            ("joints", [0, .1, .2, .3, .5], "Random joints hidden (fraction)"),
            ("frames", [0, .2, .4, .6], "Contiguous frames hidden (fraction)"),
            (None, None, "Body-part occlusion")]):
        for variant, colr in (("base", "#c0504d"), ("occaug", "#1f77b4")):
            if prefix:
                conds = ["clean"] + [f"{prefix}_{x}" for x in xs[1:]]
                m = [occ.loc[(variant, c), "f1_mean"] for c in conds]
                s = [occ.loc[(variant, c), "f1_std"] for c in conds]
                ax.errorbar(xs, m, yerr=s, marker="o", label=variant, color=colr, capsize=3)
            else:
                conds = ["clean", "legs", "lower"]
                m = [occ.loc[(variant, c), "f1_mean"] for c in conds]
                off = -0.18 if variant == "base" else 0.18
                ax.bar(np.arange(3) + off, m, 0.36, label=variant, color=colr)
                ax.set_xticks(range(3)); ax.set_xticklabels(["none", "legs hidden", "hips+legs hidden"])
        ax.set_title(title, fontsize=10); ax.set_ylim(0, 1.02); ax.grid(alpha=.3)
    axes[0].set_ylabel("window-level F1 (fall)"); axes[0].legend(title="training")
    plt.tight_layout(); plt.savefig(res / "occlusion_f1.png", dpi=160)


if __name__ == "__main__":
    main(*sys.argv[1:])
