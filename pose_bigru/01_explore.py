"""Exploratory analysis -> processed/index.csv + figures (for report sections b, c)."""
import os, glob
import cv2, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import common as C

os.makedirs(C.PROC, exist_ok=True)
df = C.build_index()
assert len(df), f"No videos found under {C.ROOT} - set FALL_ROOT"

meta = []
for p in df.path:
    cap = cv2.VideoCapture(p)
    n, fps = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), cap.get(cv2.CAP_PROP_FPS)
    meta.append(dict(frames=n, fps=fps, width=int(cap.get(3)), height=int(cap.get(4)),
                     duration=n / fps if fps else np.nan))
    cap.release()
df = pd.concat([df, pd.DataFrame(meta)], axis=1)
df.to_csv(os.path.join(C.PROC, "index.csv"), index=False)

print("\n== videos per subject / class ==")
print(pd.crosstab(df.subject, df.cls, margins=True))
print("\n== duration (s) by class ==")
print(df.groupby("cls").duration.describe().round(2))
print("\n== resolutions / fps ==")
print(df.groupby(["width", "height", "fps"]).size())

# annotation CSVs (format is printed so you can adapt frame-level labelling later)
for f in sorted(glob.glob(os.path.join(C.ROOT, "Subject *", "*.csv")))[:4]:
    print(f"\n== {f} ==")
    print(pd.read_csv(f).head())

fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
pd.crosstab(df.subject, df.cls).plot.bar(ax=ax[0], title="Videos per subject")
for c, g in df.groupby("cls"):
    ax[1].hist(g.duration.dropna(), bins=15, alpha=.6, label=c)
ax[1].set(title="Video duration (s)"); ax[1].legend()
plt.tight_layout(); plt.savefig(os.path.join(C.PROC, "eda.png"), dpi=150)

# sample frames: first / middle / last for one ADL and one Fall video
fig, ax = plt.subplots(2, 3, figsize=(10, 5))
for r, cls in enumerate(["ADL", "Fall"]):
    row = df[df.cls == cls].iloc[0]
    cap = cv2.VideoCapture(row.path)
    for c, i in enumerate([0, row.frames // 2, row.frames - 2]):
        cap.set(cv2.CAP_PROP_POS_FRAMES, i); ok, fr = cap.read()
        if ok: ax[r, c].imshow(fr[..., ::-1])
        ax[r, c].axis("off"); ax[r, c].set_title(f"{cls} frame {i}")
plt.tight_layout(); plt.savefig(os.path.join(C.PROC, "samples.png"), dpi=150)
print("\nSaved processed/index.csv, eda.png, samples.png")
