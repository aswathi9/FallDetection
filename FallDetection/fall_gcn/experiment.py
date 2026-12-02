"""Step 4: leave-one-subject-out (LOSO) training + robustness evaluation.

For every held-out subject we train on the other three and predict every window of the
held-out subject under several test conditions (clean + synthetic occlusion types).
Two training variants are compared:
    base    : geometric augmentation only
    occaug  : geometric augmentation + random synthetic occlusion during training
Everything is written to results/preds.csv (one row per window x condition) and the
trained models to results/models/ so analysis can be re-run without retraining.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from data import add_motion, apply_occlusion, augment_geometry, build_windows, parse_annotations
from model import STGCN

SUBJECTS = ["Subject1", "Subject2", "Subject3", "Subject4"]
CONDITIONS = [("clean", "none", 0.0)] + \
             [(f"joints_{p}", "joints", p) for p in (0.1, 0.2, 0.3, 0.5)] + \
             [("legs", "legs", 1.0), ("lower", "lower", 1.0)] + \
             [(f"frames_{p}", "frames", p) for p in (0.2, 0.4, 0.6)]


def get_windows(kp_dir, data_root, cache="results/windows.npz"):
    cache = Path(cache)
    if cache.exists():
        d = np.load(cache, allow_pickle=True)
        return d["X"], list(d["meta"])
    info = parse_annotations(data_root)
    X, meta = build_windows(kp_dir, info)
    cache.parent.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(cache, X=X, meta=np.array(meta, dtype=object))
    return X, meta


def train_model(X, y, occ_aug, epochs, seed, bs=64, lr=2e-3):
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    model = STGCN()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    steps = epochs * int(np.ceil(len(X) / bs))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps)
    Xt, yt = torch.tensor(X), torch.tensor(y)
    w = torch.tensor([1.0, (y == 0).sum() / max(1, (y == 1).sum())], dtype=torch.float32)
    w = w / w.mean()                                           # balance fall / no-fall
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(Xt), generator=g)
        for i in range(0, len(Xt), bs):
            idx = perm[i:i + bs]
            if len(idx) < 4:
                continue
            xb = augment_geometry(Xt[idx], g)
            if occ_aug:
                xb = apply_occlusion(xb, "random", 0.0, g)
            loss = F.cross_entropy(model(add_motion(xb)), yt[idx], weight=w)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
    return model


@torch.no_grad()
def predict(model, X, mode="none", level=0.0, seed=1234, bs=256):
    """P(fall) for each window, optionally under synthetic occlusion (same masks every call)."""
    model.eval()
    g = torch.Generator().manual_seed(seed)
    Xt = torch.tensor(X)
    if mode != "none":
        Xt = apply_occlusion(Xt, mode, level, g)
    out = [torch.softmax(model(add_motion(Xt[i:i + bs])), -1)[:, 1] for i in range(0, len(Xt), bs)]
    return torch.cat(out).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kp", default="keypoints")
    ap.add_argument("--data", required=True)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--out", default="results")
    a = ap.parse_args()

    out = Path(a.out)
    (out / "models").mkdir(parents=True, exist_ok=True)
    X, meta = get_windows(a.kp, a.data, out / "windows.npz")
    df = pd.DataFrame(meta)
    y_all = df["label"].values
    print(f"{len(X)} windows | fall {np.sum(y_all == 1)} | no-fall {np.sum(y_all == 0)} | ambiguous {np.sum(y_all == -1)}", flush=True)

    rows = []
    for seed in range(a.seeds):
        for variant, occ_aug in (("base", 0), ("occaug", 1)):
            for held in SUBJECTS:
                t0 = time.time()
                tr = (df["subject"] != held).values & (y_all >= 0)
                te = (df["subject"] == held).values
                model = train_model(X[tr], y_all[tr], occ_aug, a.epochs, seed)
                torch.save(model.state_dict(), out / "models" / f"{variant}_s{seed}_{held}.pt")
                for name, mode, level in CONDITIONS:
                    p = predict(model, X[te], mode, level)
                    d = df[te][["clip", "subject", "kind", "low_light", "start", "label"]].copy()
                    d["variant"], d["seed"], d["condition"], d["prob"] = variant, seed, name, p
                    rows.append(d)
                print(f"{variant} seed{seed} {held}: {time.time() - t0:.0f}s", flush=True)
                pd.concat(rows).to_csv(out / "preds.csv", index=False)   # checkpoint after every fold
    print("done")


if __name__ == "__main__":
    main()
