"""Step 2: keypoints + annotations -> training windows.

Design decisions (all documented so they can go straight into the report):
  * Each clip is cut into overlapping WINDOW-frame windows (3 s at 10 fps, stride 0.5 s).
  * A window is labelled FALL if >= 50% of it lies inside an annotated "Falling" segment,
    NO-FALL if it does not touch one. Windows in between (0-50% overlap) are ambiguous
    and are dropped from window-level metrics. Clip-level metrics use every window.
  * Coordinates are centred on the frame and divided by image height, so they are
    roughly comparable across the 1280x720 and 640x480 clips.
  * A joint with detector confidence < CONF_MIN is treated as MISSING: all its channels
    are zeroed. Synthetic occlusion uses exactly the same convention.
  * Network input channels per joint: x, y, confidence, dx, dy (frame-to-frame motion).
"""
import csv
import re
from pathlib import Path

import numpy as np
import torch

FPS = 10
WINDOW = 30
STRIDE = 5
CONF_MIN = 0.2

# COCO-17 left/right partner of each joint (used for horizontal-flip augmentation)
FLIP_IDX = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]
LEGS = [13, 14, 15, 16]            # knees + ankles
LOWER_BODY = [11, 12, 13, 14, 15, 16]

# tolerant of annotation typos such as "[2.3 6]" (missing "to")
SEG_RE = re.compile(r"(Fall[^\[;]*)\[\s*([\d.]+)\s*(?:to)?\s*([\d.]+)\s*\]", re.I)


# ----------------------------------------------------------------- annotations
def parse_annotations(data_root):
    """clip_id -> dict(subject, kind, lighting, length, fall_segments)."""
    info = {}
    for csv_path in sorted(Path(data_root).glob("Subject */*.csv")):
        subject = csv_path.parent.name.replace(" ", "")
        kind = csv_path.stem                       # ADL / Fall
        with open(csv_path, encoding="utf-8", errors="ignore") as f:
            for row in csv.DictReader(f):
                row = {k.strip(): (v or "").strip() for k, v in row.items()}
                stem = Path(row["File Name"]).stem.zfill(2)
                when = row["Time of Recording"].lower()
                low = "night" in when or "off" in when
                segs = [(float(a), float(b)) for _, a, b in SEG_RE.findall(row["Classes"])]
                length = float(row["Length (seconds)"] or 0)
                if kind == "Fall" and not segs:
                    # Subject4/Fall/15 lists "Falling (FW)" without a time range. Assumption:
                    # the fall starts when the other annotated activity ends and runs to the
                    # clip end (same convention as every other fall row).
                    ends = [float(b) for b in re.findall(r"\[\s*[\d.]+\s*(?:to)?\s*([\d.]+)\s*\]", row["Classes"])]
                    if not ends:
                        raise ValueError(f"no fall segment parsed: {csv_path} {row['File Name']}")
                    segs = [(max(ends), length)]
                info[f"{subject}_{kind}_{stem}"] = dict(
                    subject=subject, kind=kind, low_light=low,
                    length=float(row["Length (seconds)"] or 0),
                    fall_segments=segs if kind == "Fall" else [],
                    description=row["Description"],
                )
    return info


# ------------------------------------------------------------------ keypoints
def load_clip(npz_path):
    """-> array (T, 17, 3) = x, y, conf  (normalised, missing joints zeroed)."""
    d = np.load(npz_path)
    return normalize_keypoints(d["xy"], d["conf"], d["width"], d["height"])


def normalize_keypoints(xy, conf, w, h):
    """Raw pixel keypoints -> model input (T, 17, 3). Shared by training and the app."""
    xy, conf, w, h = xy.copy(), conf.copy(), float(w), float(h)
    # frames where the detector found nobody: hold the previous pose, confidence stays 0
    for t in range(1, len(xy)):
        if conf[t].sum() == 0:
            xy[t] = xy[t - 1]
    xy[:, :, 0] = (xy[:, :, 0] - w / 2) / h
    xy[:, :, 1] = (xy[:, :, 1] - h / 2) / h
    arr = np.concatenate([xy, conf[..., None]], axis=-1)
    arr[conf < CONF_MIN] = 0
    return arr.astype(np.float32)


def add_motion(x):
    """(..., T, V, 3) -> (..., T, V, 5): append frame-to-frame displacement * FPS."""
    xy = x[..., :2]
    vel = torch.zeros_like(xy) if torch.is_tensor(x) else np.zeros_like(xy)
    vel[..., 1:, :, :] = (xy[..., 1:, :, :] - xy[..., :-1, :, :]) * FPS
    # a displacement is meaningless if either end is a missing joint
    vis = x[..., 2] > 0
    ok = vis.clone() if torch.is_tensor(x) else vis.copy()
    ok[..., 1:, :] = vis[..., 1:, :] & vis[..., :-1, :]
    ok[..., 0, :] = False
    vel = vel * ok[..., None]
    mod = torch if torch.is_tensor(x) else np
    return mod.cat([x, vel], -1) if torch.is_tensor(x) else np.concatenate([x, vel], -1)


# -------------------------------------------------------------------- windows
def build_windows(kp_dir, info):
    """Returns (X, meta). X: (N, WINDOW, 17, 3) float32; meta: list of dicts."""
    X, meta = [], []
    for clip_id, ann in sorted(info.items()):
        path = Path(kp_dir) / f"{clip_id}.npz"
        if not path.exists():
            continue
        arr = load_clip(path)
        if len(arr) < WINDOW:                                   # pad very short clips
            arr = np.concatenate([arr, np.repeat(arr[-1:], WINDOW - len(arr), 0)])
        for s in range(0, len(arr) - WINDOW + 1, STRIDE):
            t0, t1 = s / FPS, (s + WINDOW) / FPS
            ov = sum(max(0.0, min(t1, b) - max(t0, a)) for a, b in ann["fall_segments"])
            frac = ov / (t1 - t0)
            label = 1 if frac >= 0.5 else (0 if frac == 0 else -1)
            X.append(arr[s:s + WINDOW])
            meta.append(dict(clip=clip_id, subject=ann["subject"], kind=ann["kind"],
                             low_light=ann["low_light"], start=s, label=label, frac=frac))
    return np.stack(X), meta


# --------------------------------------------------------------- augmentation
def augment_geometry(x, g):
    """x: (B, T, V, 3) torch. Random flip / scale / rotation / shift (same for whole window)."""
    B = x.shape[0]
    x = x.clone()
    vis = x[..., 2:3] > 0
    xy = x[..., :2]
    flip = torch.rand(B, generator=g) < 0.5
    xy[flip] = xy[flip][:, :, FLIP_IDX]
    xy[flip, ..., 0] *= -1
    conf = x[..., 2:3]
    conf[flip] = conf[flip][:, :, FLIP_IDX]
    vis = conf > 0
    scale = 1 + (torch.rand(B, 1, 1, 1, generator=g) - 0.5) * 0.2          # +-10 %
    ang = (torch.rand(B, generator=g) - 0.5) * 2 * np.deg2rad(8)           # +-8 deg camera tilt
    c, s = torch.cos(ang), torch.sin(ang)
    R = torch.stack([torch.stack([c, -s], -1), torch.stack([s, c], -1)], -2)   # (B,2,2)
    xy = torch.einsum("btvi,bji->btvj", xy, R) * scale
    xy = xy + (torch.rand(B, 1, 1, 2, generator=g) - 0.5) * 0.1            # shift
    x = torch.cat([xy, conf], -1) * vis                                    # keep missing joints at 0
    return x


def apply_occlusion(x, mode, level, g):
    """Synthetic occlusion on x: (B, T, V, 3) (before add_motion).

    mode  'joints' : each joint hidden for the whole window with prob `level`
          'legs'   : knees+ankles hidden (level = prob per window)
          'lower'  : hips+knees+ankles hidden (level = prob per window)
          'frames' : one contiguous block covering `level` of the frames hidden
          'random' : pick one of the above per window with a random level (training aug)
    """
    B, T, V, _ = x.shape
    hide = torch.zeros(B, T, V, dtype=torch.bool)
    if mode == "random":
        modes = ["joints", "legs", "lower", "frames"]
        for b in range(B):
            m = modes[int(torch.randint(len(modes), (1,), generator=g))]
            lv = float(torch.rand(1, generator=g)) * (0.5 if m in ("joints", "frames") else 1.0)
            hide[b] = _hide(1, T, V, m, lv, g)[0]
    else:
        hide = _hide(B, T, V, mode, level, g)
    return x * (~hide[..., None])


def _hide(B, T, V, mode, level, g):
    hide = torch.zeros(B, T, V, dtype=torch.bool)
    if mode == "joints":
        hide[:] = (torch.rand(B, 1, V, generator=g) < level)
    elif mode in ("legs", "lower"):
        idx = LEGS if mode == "legs" else LOWER_BODY
        on = torch.rand(B, generator=g) < level
        hide[on[:, None, None].expand(B, T, V) & _mask(V, idx)[None, None, :].expand(B, T, V)] = True
    elif mode == "frames":
        n = int(round(level * T))
        if n > 0:
            starts = torch.randint(0, T - n + 1, (B,), generator=g)
            for b in range(B):
                hide[b, starts[b]:starts[b] + n] = True
    else:
        raise ValueError(mode)
    return hide


def _mask(V, idx):
    m = torch.zeros(V, dtype=torch.bool)
    m[idx] = True
    return m
