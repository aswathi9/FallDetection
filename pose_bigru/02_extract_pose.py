"""MediaPipe BlazePose keypoints for every frame -> processed/pose/<name>.npy  (N,33,3)."""
import os, argparse
import numpy as np, pandas as pd
import common as C

ap = argparse.ArgumentParser(); ap.add_argument("--stride", type=int, default=1)
args = ap.parse_args()
os.makedirs(os.path.join(C.PROC, "pose"), exist_ok=True)
df = C.load_index()
log = []
for i, r in df.iterrows():
    out = os.path.join(C.PROC, "pose", r["name"] + ".npy")
    if os.path.exists(out):
        continue
    seq, _ = C.extract_pose(r["path"], args.stride)            # same extraction as predict.py
    np.save(out, seq)
    det = float(np.mean(~np.isnan(seq[:, 0, 0]))) if len(seq) else 0.0
    log.append(dict(name=r["name"], frames=len(seq), detect_rate=det))
    print(f"[{i+1}/{len(df)}] {r['name']}: {len(seq)} frames, detected {det:.0%}")
if log:
    pd.DataFrame(log).to_csv(os.path.join(C.PROC, "pose_detection_log.csv"), index=False)
