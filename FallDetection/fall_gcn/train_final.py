"""Train the model that the demo app loads: all 4 subjects, no held-out data.

    python train_final.py --occ_aug 1      # (or 0) -> weights/stgcn_final.pt
Choose --occ_aug from the LOSO results (results/report_tables.md).
"""
import argparse

import numpy as np
import torch

from experiment import get_windows, train_model

ap = argparse.ArgumentParser()
ap.add_argument("--occ_aug", type=int, default=1)
ap.add_argument("--epochs", type=int, default=20)
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()

X, meta = get_windows("keypoints", None, "results/windows.npz")
y = np.array([m["label"] for m in meta])
keep = y >= 0
model = train_model(X[keep], y[keep], a.occ_aug, a.epochs, a.seed)
torch.save(model.state_dict(), "weights/stgcn_final.pt")
print(f"saved weights/stgcn_final.pt  (trained on {keep.sum()} windows, occ_aug={a.occ_aug})")
