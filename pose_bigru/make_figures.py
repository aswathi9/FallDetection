"""Figures of the GRU's predictions on GMDCSA24, from the out-of-fold (nested LOSO) predictions:
every window was scored by a model that never trained on that subject.
    python make_figures.py --tag gru_full_nested
-> results/figures/pred_examples.png   P(fall) over time for 6 example videos
   results/figures/pred_all_videos.png  every video's highest P(fall) vs its threshold
Note: in evaluation, windows after the fall (person lying) are not labelled, so fall-video curves stop
shortly after the fall starts."""
import os, argparse
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import common as C

ap = argparse.ArgumentParser(); ap.add_argument("--tag", default="gru_full_nested")
a = ap.parse_args()
OUT = "results/figures"; os.makedirs(OUT, exist_ok=True)

BLUE, RED, GREY, INK, INK2, GRID = "#2a78d6", "#e34948", "#9b9a95", "#0b0b0b", "#52514e", "#e6e5e1"
plt.rcParams.update({"font.size": 11, "axes.edgecolor": GREY, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlesize": 11.5, "axes.titleweight": "bold", "axes.titlecolor": INK})

W = pd.read_csv(f"results/{a.tag}_oof.csv")
W["flag"] = W.prob >= W.thr
onsets = C.parse_fall_onsets()
V = W.groupby("name").agg(mx=("prob", "max"), thr=("thr", "first"), flag=("flag", "any"),
                          n=("t0", "size"), subject=("subject", "first"))
V["fall"] = V.index.str.contains("_Fall_")
caught, missed = V[V.fall & V.flag], V[V.fall & ~V.flag]
quiet, false_al = V[~V.fall & ~V.flag], V[~V.fall & V.flag]


# ------------------------------------------------------------------ figure 1: example timelines
def pick(df, k, key, asc=False):
    """k videos from different subjects, preferring the longest (or by `key`)."""
    out = []
    for name, r in df.sort_values(key, ascending=asc).iterrows():
        if r.subject not in [V.subject[o] for o in out]: out.append(name)
        if len(out) == k: break
    return out


ex = [(n, "caught") for n in pick(caught, 2, "n")] + [(missed.mx.idxmax(), "missed")] + \
     [(n, "ok") for n in pick(quiet, 2, "n")] + [(false_al.sort_values("n").index[-1], "false")]

fig, axes = plt.subplots(2, 3, figsize=(13, 6.2), sharey=True)
for ax, (name, kind) in zip(axes.flat, ex):
    g = W[W.name == name].sort_values("t1"); thr = g.thr.iloc[0]
    ax.axhline(thr, color=GREY, ls="--", lw=1.2)
    ax.text(g.t1.min(), thr + 0.03, f"threshold {thr:.2f}", color=INK2, fontsize=9)
    ax.plot(g.t1, g.prob, color=BLUE, lw=2, marker="o", ms=3.5, zorder=3)
    hit = g[g.flag]
    if kind in ("caught", "false") and len(hit):
        ax.plot(hit.t1, hit.prob, "o", ms=6, color=RED if kind == "false" else BLUE, mec="white", mew=1.2, zorder=4)
    title = {"caught": "Fall - detected", "missed": "Fall - missed", "ok": "Normal activity - no alarm",
             "false": "Normal activity - false alarm"}[kind]
    if name in onsets:
        on = onsets[name][0]
        ax.axvline(on, color=INK, ls=":", lw=1.3)
        ax.text(on, 0.5, " fall starts", color=INK, fontsize=9, va="center")
        if kind == "caught":
            title += f" ({hit.t1.min() - on:.2f} s after onset)"
    ax.set_title(f"{title}\n{name}", loc="left")
    ax.set_ylim(-0.02, 1.08); ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
for ax in axes[1]: ax.set_xlabel("time in video (s) - end of each 2-s window")
for ax in axes[:, 0]: ax.set_ylabel("P(fall)")
fig.suptitle("The GRU's fall probability rises sharply at the fall and stays low during normal activity",
             x=0.01, ha="left", fontsize=13.5, fontweight="bold", color=INK)
fig.text(0.01, 0.925, "Out-of-fold predictions: each video scored by a model that never trained on that subject. "
         "Windows after the fall are not scored, so fall curves end shortly after onset.", fontsize=9.5, color=INK2)
fig.tight_layout(rect=(0, 0, 1, 0.91)); fig.savefig(f"{OUT}/pred_examples.png", dpi=200); plt.close(fig)

# ------------------------------------------------------------------ figure 2: every video
rng = np.random.default_rng(0)
fig, ax = plt.subplots(figsize=(11, 4.2))
rows = [("Fall videos", V[V.fall], 1, BLUE), ("Normal-activity videos", V[~V.fall], 0, GREY)]
for label, d, y, col in rows:
    m = d.mx - d.thr                                           # > 0: an alarm was raised
    wrong = (m < 0) if y == 1 else (m >= 0)
    yy = y + rng.uniform(-0.22, 0.22, len(d))
    ax.scatter(m[~wrong], yy[~wrong], s=34, color=col, alpha=0.85, edgecolor="white", lw=0.8, zorder=3)
    ax.scatter(m[wrong], yy[wrong], s=46, color=RED, edgecolor="white", lw=0.8, zorder=4)
ax.axvline(0, color=INK, lw=1.2)
ax.set_yticks([0, 1], ["Normal activity\n(81 videos)", "Falls\n(79 videos)"])
ax.set_ylim(-0.5, 1.75); ax.set_xlim(-0.95, 0.25)
ax.set_xlabel("highest P(fall) in the video minus that fold's threshold   (right of the line = alarm raised)")
ax.grid(axis="x", color=GRID, lw=0.8); ax.set_axisbelow(True)
for txt, x, y, c in [(f"{len(missed)} missed", -0.93, 1.45, RED), (f"{len(caught)} detected", 0.23, 1.45, BLUE),
                     (f"{len(quiet)} no alarm", -0.93, 0.45, INK2), (f"{len(false_al)} false alarms", 0.23, 0.45, RED)]:
    ax.text(x, y, txt, ha="left" if x < 0 else "right", fontsize=11, fontweight="bold", color=c)
ax.set_title(f"{len(caught)} of {len(V[V.fall])} falls detected; {len(false_al)} of {len(V[~V.fall])} normal videos raised a false alarm",
             loc="left", fontsize=13.5, pad=12)
fig.tight_layout(); fig.savefig(f"{OUT}/pred_all_videos.png", dpi=200); plt.close(fig)
print("saved", f"{OUT}/pred_examples.png", f"{OUT}/pred_all_videos.png")
