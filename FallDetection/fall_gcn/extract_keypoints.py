"""Step 1: video -> pose keypoints.

For every clip in GMDCSA-24 this script
  1. resamples the video to a fixed frame rate (clips are 60 fps or ~15 fps),
  2. runs YOLO11-pose (COCO 17 joints) on each kept frame,
  3. keeps the single most prominent person (largest box above a confidence floor),
  4. saves (x, y) pixel coordinates and a per-joint confidence per frame.

Output: one .npz per clip in OUT_DIR. Re-running skips clips already done.
"""
import sys
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

TARGET_FPS = 10      # all clips resampled to this rate
IMGSZ = 480          # inference resolution (speed/accuracy trade-off on CPU)
BATCH = 16
MIN_BOX_CONF = 0.25  # ignore weak person detections


def read_resampled(path, target_fps):
    """Return (frames, src_fps). Keeps the frame nearest to each target timestamp."""
    cap = cv2.VideoCapture(str(path))
    src_fps = cap.get(cv2.CAP_PROP_FPS)
    n_src = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    n_out = int(n_src / src_fps * target_fps)
    keep = {min(n_src - 1, round(k * src_fps / target_fps)) for k in range(n_out)}
    frames, i = [], 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i in keep:
            frames.append(frame)
        i += 1
    cap.release()
    return frames, src_fps


def pick_person(result):
    """Index of the most prominent detected person, or None."""
    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        return None
    conf = boxes.conf.cpu().numpy()
    wh = boxes.xywh.cpu().numpy()[:, 2:]
    area = wh[:, 0] * wh[:, 1]
    area[conf < MIN_BOX_CONF] = -1
    best = int(area.argmax())
    return best if area[best] > 0 else None


def process_clip(model, path):
    frames, src_fps = read_resampled(path, TARGET_FPS)
    h, w = frames[0].shape[:2]
    xy = np.zeros((len(frames), 17, 2), dtype=np.float32)
    conf = np.zeros((len(frames), 17), dtype=np.float32)
    n_people = np.zeros(len(frames), dtype=np.int8)
    for s in range(0, len(frames), BATCH):
        results = model(frames[s:s + BATCH], imgsz=IMGSZ, verbose=False, device="cpu")
        for j, r in enumerate(results):
            n_people[s + j] = 0 if r.boxes is None else len(r.boxes)
            idx = pick_person(r)
            if idx is not None:
                xy[s + j] = r.keypoints.xy[idx].cpu().numpy()
                conf[s + j] = r.keypoints.conf[idx].cpu().numpy()
    return dict(xy=xy, conf=conf, n_people=n_people, fps=TARGET_FPS, src_fps=src_fps, width=w, height=h)


def main(data_root, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model = YOLO("weights/yolo11s-pose.pt")
    clips = sorted(Path(data_root).glob("Subject */*/*.mp4"))
    for n, clip in enumerate(clips, 1):
        subject = clip.parts[-3].replace(" ", "")      # Subject1
        kind = clip.parts[-2]                          # ADL / Fall
        out = out_dir / f"{subject}_{kind}_{clip.stem}.npz"
        if out.exists():
            continue
        np.savez_compressed(out, **process_clip(model, clip))
        print(f"[{n}/{len(clips)}] {out.name}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
