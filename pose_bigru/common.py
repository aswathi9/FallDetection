"""Shared helpers: dataset index + pose preprocessing (used by every script)."""
import os, re, glob
import numpy as np
import pandas as pd

ROOT = os.environ.get("FALL_ROOT", "GMDCSA24-A-Dataset-for-Human-Fall-Detection-in-Videos-master")
PROC = os.environ.get("FALL_PROC", "processed")
T = 32                                   # frames per pose window (after resampling)

# 13 body keypoints from MediaPipe's 33 (nose, shoulders, elbows, wrists, hips, knees, ankles)
BODY = [0, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]
FLIP = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11]          # left<->right swap (positions in BODY)
L_SH, R_SH, L_HIP, R_HIP = 1, 2, 7, 8


# ------------------------------------------------------------------ index
def build_index(root=ROOT):
    rows = []
    for sdir in sorted(glob.glob(os.path.join(root, "Subject *"))):
        subj = int(re.findall(r"\d+", os.path.basename(sdir))[0])
        for cls, label in (("ADL", 0), ("Fall", 1)):
            for p in sorted(glob.glob(os.path.join(sdir, cls, "*.mp4"))):
                vid = os.path.splitext(os.path.basename(p))[0]
                rows.append(dict(path=p, subject=subj, cls=cls, label=label,
                                 name=f"S{subj}_{cls}_{vid}"))
    return pd.DataFrame(rows)


def load_index():
    f = os.path.join(PROC, "index.csv")
    if os.path.exists(f):
        return pd.read_csv(f)
    return build_index()


# ------------------------------------------------------------------ pose extraction (MediaPipe)
def extract_pose(path, stride=1):
    """MediaPipe BlazePose for every frame of a video -> ((N,33,3) [x in height units, y, visibility], fps).
    Frames where no person is found are NaN."""
    import cv2, mediapipe as mp
    pose = mp.solutions.pose.Pose(static_image_mode=False, model_complexity=1,
                                  min_detection_confidence=0.5, min_tracking_confidence=0.5)
    cap, seq, k = cv2.VideoCapture(path), [], 0
    if not cap.isOpened():
        raise IOError(f"cannot open video: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    while True:
        ok, fr = cap.read()
        if not ok: break
        if k % stride == 0:
            H, W = fr.shape[:2]
            res = pose.process(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
            if res.pose_landmarks:
                lm = np.array([[l.x * W / H, l.y, l.visibility] for l in res.pose_landmarks.landmark])
            else:
                lm = np.full((33, 3), np.nan)
            seq.append(lm)
        k += 1
    cap.release(); pose.close()
    return np.array(seq, dtype=np.float32).reshape(-1, 33, 3), fps / stride


# ------------------------------------------------------------------ pose preprocessing
def fill_nan(a):
    """Linear interpolation over frames where pose detection failed. a: (N,K)"""
    out, x = a.copy(), np.arange(len(a))
    for k in range(a.shape[1]):
        m = ~np.isnan(a[:, k])
        out[:, k] = np.interp(x, x[m], a[m, k]) if m.any() else 0.0
    return out


def resample(a, n_out):
    """Linear temporal resampling of (N,...) to (n_out,...)."""
    n = len(a)
    if n == 1:
        return np.repeat(a, n_out, 0)
    pos = np.linspace(0, n - 1, n_out)
    lo = np.floor(pos).astype(int)
    hi = np.minimum(lo + 1, n - 1)
    w = (pos - lo).reshape(-1, *[1] * (a.ndim - 1))
    return a[lo] * (1 - w) + a[hi] * w


def pose_sequence(raw, augment=False, rng=None, t=T, return_aux=False):
    """raw: (N,33,3) [x (height units), y, visibility] -> normalised keypoints (t,13,2).
    With return_aux=True also returns aux (t,14) = [visibility of 13 joints, 'person not detected' flag]."""
    n = len(raw)
    kp = raw[:, BODY, :2].astype(np.float32)
    miss = np.isnan(kp[:, 0, 0]).astype(np.float32)          # 1 where MediaPipe lost the person
    vis = np.nan_to_num(raw[:, BODY, 2].astype(np.float32), nan=0.0)
    aux = np.concatenate([vis, miss[:, None]], 1)
    kp = fill_nan(kp.reshape(n, -1)).reshape(n, len(BODY), 2)
    if augment:                                             # random temporal crop
        m = max(8, int(n * rng.uniform(0.7, 1.0)))
        s0 = rng.integers(0, n - m + 1)
        kp, aux = kp[s0:s0 + m], aux[s0:s0 + m]
    kp, aux = resample(kp, t), resample(aux, t)
    hip = (kp[:, L_HIP] + kp[:, R_HIP]) / 2
    sh = (kp[:, L_SH] + kp[:, R_SH]) / 2
    scale = max(float(np.median(np.linalg.norm(sh - hip, axis=1))), 0.02)   # torso length
    kp = (kp - hip.mean(0)) / scale                         # translation + scale invariant
    if augment:
        if rng.random() < 0.5:                              # mirror
            kp = kp[:, FLIP].copy()
            kp[..., 0] *= -1
            aux = np.concatenate([aux[:, :-1][:, FLIP], aux[:, -1:]], 1)
        kp = kp + rng.normal(0, 0.02, kp.shape)             # jitter
    kp, aux = kp.astype(np.float32), aux.astype(np.float32)
    return (kp, aux) if return_aux else kp


FEATS = ("coords", "cues", "angles", "full")     # ablation levels, each adds to the previous one
# (a, b, c): angle at joint b.  L/R elbow, L/R hip, L/R knee  (indices into BODY)
JOINT_ANGLES = [(1, 3, 5), (2, 4, 6), (1, 7, 9), (2, 8, 10), (7, 9, 11), (8, 10, 12)]


def _angle(a, b, c):
    v1, v2 = a - b, c - b
    cos = (v1 * v2).sum(-1) / (np.linalg.norm(v1, axis=-1) * np.linalg.norm(v2, axis=-1) + 1e-6)
    return np.arccos(np.clip(cos, -1, 1)) / np.pi


def pose_features(kp, aux=None, feats="cues"):
    """kp (t,13,2) -> per-frame features.
    coords : coordinates + velocity                                   (52)
    cues   : + torso angle, bbox aspect ratio, hip height, hip vy      (56)
    angles : + 6 joint angles (elbows, hips, knees)                    (62)
    full   : + joint visibility and 'person not detected' flag         (76)"""
    t = len(kp)
    vel = np.diff(kp, axis=0, prepend=kp[:1])
    parts = [kp.reshape(t, -1), vel.reshape(t, -1)]
    if feats != "coords":
        hip = (kp[:, L_HIP] + kp[:, R_HIP]) / 2
        sh = (kp[:, L_SH] + kp[:, R_SH]) / 2
        v = sh - hip
        angle = np.abs(np.arctan2(v[:, 0], -v[:, 1])) / np.pi       # 0 upright ... ~0.5 lying
        w = kp[..., 0].max(1) - kp[..., 0].min(1)
        h = kp[..., 1].max(1) - kp[..., 1].min(1)
        aspect = np.clip(w / (h + 1e-3), 0, 5)                       # bbox width/height
        hip_y = hip[:, 1]
        hip_vy = np.diff(hip_y, prepend=hip_y[0])
        parts += [angle[:, None], aspect[:, None], hip_y[:, None], hip_vy[:, None]]
    if feats in ("angles", "full"):
        parts.append(np.stack([_angle(kp[:, i], kp[:, j], kp[:, k]) for i, j, k in JOINT_ANGLES], 1))
    if feats == "full":
        assert aux is not None, "feats='full' needs pose_sequence(..., return_aux=True)"
        parts.append(aux)
    return np.concatenate(parts, 1).astype(np.float32)


def summary_features(f):
    """Sequence-level stats for classical models (min/max/mean/std of every channel)."""
    return np.concatenate([f.min(0), f.max(0), f.mean(0), f.std(0)]).astype(np.float32)


# ------------------------------------------------------------------ time-window labelling from Fall.csv
WIN_S, STRIDE_S, MARGIN_S = 2.0, 0.25, 0.5
_FALL = re.compile(r"fall\w*[^\[;]*\[\s*([\d.]+)\s*to\s*([\d.]+)\s*\]", re.I)


_FALL_LOOSE = re.compile(r"fall\w*[^\d;]*([\d.]+)(?:\s*(?:to|-|\u2013)\s*|\s+)([\d.]+)", re.I)   # typos: missing 'to'
_SEG = re.compile(r"\[\s*([\d.]+)\s*to\s*([\d.]+)\s*\]", re.I)
UNPARSED = {}                                                                          # name -> raw 'Classes' text
INFERRED = {}                                                                          # name -> raw text, onset inferred


def parse_fall_onsets(root=ROOT):
    """{video name: (fall_start_s, fall_end_s)} parsed from the 'Classes' column of every Fall.csv.
    1) 'Falling (XX)[a to b]'  2) typo variants such as '[a b]'
    3) a fall with NO times: onset = end of the last other activity in the row, end = video length
       (these are listed in INFERRED so the report can state it). Anything else goes to UNPARSED."""
    out = {}
    for sdir in sorted(glob.glob(os.path.join(root, "Subject *"))):
        subj = int(re.findall(r"\d+", os.path.basename(sdir))[0])
        d = pd.read_csv(os.path.join(sdir, "Fall.csv"))
        d.columns = [c.strip() for c in d.columns]
        for _, r in d.iterrows():
            vid = os.path.splitext(str(r["File Name"]).strip())[0]
            name, txt = f"S{subj}_Fall_{vid}", str(r["Classes"])
            m = _FALL.search(txt) or _FALL_LOOSE.search(txt)
            if m:
                out[name] = (float(m.group(1).rstrip(".")), float(m.group(2).rstrip(".")))
                continue
            others = [float(e) for _, e in _SEG.findall(txt)]
            length = pd.to_numeric(r.get("Length (seconds)"), errors="coerce")
            if re.search(r"fall", txt, re.I) and others and pd.notna(length):
                out[name] = (max(others), float(length))
                INFERRED[name] = txt
            else:
                UNPARSED[name] = txt
    return out


def make_windows(df, win=WIN_S, stride=STRIDE_S, margin=MARGIN_S):
    """Sliding real-time windows. Labels:
       ADL video: every window = 0.   Fall video: window ends before fall onset = 0;
       onset inside [t0, t1-margin] = 1; everything else (late onset / post-fall lying) is dropped."""
    onsets, rows, missing = parse_fall_onsets(), [], []
    for n, t in INFERRED.items():
        print(f"   note: fall time inferred for {n} from '{t}' -> onset {onsets[n][0]} s")
    for v, r in df.iterrows():
        n = np.load(os.path.join(PROC, "pose", r["name"] + ".npy"), mmap_mode="r").shape[0]
        dur = n / r["fps"]
        on = None
        if r["cls"] == "Fall":
            if r["name"] not in onsets:
                missing.append(r["name"]); continue
            on = onsets[r["name"]][0]
        for t0 in np.arange(0, max(dur - win, 0) + 1e-6, stride):
            t1 = t0 + win
            if on is None or t1 <= on: y = 0
            elif t0 <= on <= t1 - margin: y = 1
            else: continue
            rows.append(dict(video=v, name=r["name"], subject=r["subject"], t0=t0, t1=t1, label=y))
    return pd.DataFrame(rows), missing


def window_raw(raw, fps, t0, t1):
    a, b = int(round(t0 * fps)), int(round(t1 * fps))
    seg = raw[a:b]
    return seg if len(seg) >= 2 else raw[-2:]
