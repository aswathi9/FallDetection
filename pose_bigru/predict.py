"""Run the trained fall detector on any video.
    python predict.py my_video.mp4                 # prints FALL / NO FALL + when, saves a probability plot
    python predict.py a.mp4 b.mp4 --thr 0.7        # several videos, custom threshold
Pipeline (identical to training): MediaPipe pose per frame -> sliding 2-s windows (0.25 s stride) ->
pose features -> BiGRU fall probability per window. The video is called a FALL if any window reaches the
threshold; the alarm time is the END of the first such window (the model only uses past frames)."""
import os, argparse, warnings
os.environ.setdefault("GLOG_minloglevel", "2"); os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
warnings.filterwarnings("ignore")
import numpy as np, torch, torch.nn.functional as F
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import common as C, models as M

ap = argparse.ArgumentParser()
ap.add_argument("videos", nargs="+")
ap.add_argument("--model", default="models/gru_final.pt")
ap.add_argument("--thr", type=float, default=None, help="override the validated threshold saved with the model")
ap.add_argument("--out-dir", default="results/predictions")
a = ap.parse_args()

ck = torch.load(a.model, map_location="cpu", weights_only=False)
net = M.PoseGRU(f=ck["n_feat"]); net.load_state_dict(ck["state_dict"]); net.eval()
thr = a.thr if a.thr is not None else ck["thr"]
os.makedirs(a.out_dir, exist_ok=True)


def merge(times, gap):
    """Consecutive flagged window end-times -> list of (start, end) alarm intervals."""
    out = []
    for t in times:
        if out and t - out[-1][1] <= gap: out[-1][1] = t
        else: out.append([t, t])
    return out


used = set()
for path in a.videos:
    name = os.path.splitext(os.path.basename(path))[0]
    if name in used:                                  # e.g. two different 01.mp4 files: add the folder name
        name = f"{os.path.basename(os.path.dirname(os.path.abspath(path)))}_{name}".replace(" ", "")
    used.add(name)
    raw, fps = C.extract_pose(path)
    dur = len(raw) / fps
    det = float(np.mean(~np.isnan(raw[:, 0, 0]))) if len(raw) else 0.0
    if len(raw) < 2 or det == 0:
        print(f"\n{path}: no person detected by MediaPipe - cannot classify"); continue

    t0s = np.arange(0, max(dur - ck["win"], 0) + 1e-6, ck["stride"])
    X = np.stack([C.pose_features(*C.pose_sequence(C.window_raw(raw, fps, t, t + ck["win"]), return_aux=True), ck["feats"])
                  for t in t0s])
    with torch.no_grad():
        prob = F.softmax(net(torch.tensor((X - ck["mu"]) / ck["sd"], dtype=torch.float32)), 1)[:, 1].numpy()
    t1s = t0s + ck["win"]
    hits = t1s[prob >= thr]

    print(f"\n{path}  ({dur:.1f} s, {fps:.0f} fps, person detected in {det:.0%} of frames, {len(t0s)} windows)")
    if det < 0.7: print("  warning: pose often lost - prediction may be unreliable")
    if dur < ck["win"]: print(f"  warning: video shorter than the {ck['win']:.0f}-s window")
    if len(hits):
        print(f"  >>> FALL DETECTED  (max probability {prob.max():.2f}, threshold {thr:.2f})")
        print(f"      first alarm at {hits[0]:.2f} s")
        for s, e in merge(hits, 1.5 * ck["stride"]):
            print(f"      alarm active {s:.2f}-{e:.2f} s")
    else:
        print(f"  no fall  (max probability {prob.max():.2f} at {t1s[prob.argmax()]:.2f} s, threshold {thr:.2f})")

    plt.figure(figsize=(8, 3))
    plt.plot(t1s, prob, marker=".", label="fall probability (window ending at t)")
    plt.axhline(thr, color="r", ls="--", label=f"threshold {thr:.2f}")
    if len(hits): plt.axvline(hits[0], color="k", ls=":", label=f"first alarm {hits[0]:.2f} s")
    plt.ylim(0, 1.02); plt.xlabel("time (s)"); plt.ylabel("P(fall)")
    plt.title(f"{name}: {'FALL' if len(hits) else 'no fall'}"); plt.legend(loc="upper left", fontsize=8)
    plt.tight_layout(); f = os.path.join(a.out_dir, f"{name}.png"); plt.savefig(f, dpi=130); plt.close()
    print(f"  plot: {f}")
