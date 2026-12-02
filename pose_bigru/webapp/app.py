"""Web demo of the pose BiGRU fall detector.
    .venv/bin/python webapp/app.py            # then open http://localhost:7860
    .venv/bin/python webapp/app.py --port 8000

Same pipeline as predict.py: MediaPipe pose per frame -> 2-s windows every 0.25 s -> 76 pose features
-> BiGRU P(fall) per window -> alarm at the end of the first window with P(fall) >= threshold.
Optional test conditions damage each frame BEFORE pose estimation (lower-body occlusion, cutout patches,
low light), so you can see how robust the model is."""
import os, sys, argparse, tempfile, time, warnings
os.environ.setdefault("GLOG_minloglevel", "2"); os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); os.chdir(ROOT)              # so common.py / models/ / processed/ resolve

import numpy as np, torch, torch.nn.functional as F, cv2
from fastapi import FastAPI, File, Form, UploadFile, HTTPException
from fastapi.responses import FileResponse
import common as C, models as M

ck = torch.load("models/gru_final.pt", map_location="cpu", weights_only=False)
NET = M.PoseGRU(f=ck["n_feat"]); NET.load_state_dict(ck["state_dict"]); NET.eval()
THR, WIN, STRIDE = float(ck["thr"]), float(ck["win"]), float(ck["stride"])
STATIC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
MAX_BYTES = 200 * 1024 * 1024

# test conditions; rectangles are fractions of the frame (x, y, w, h) so the page can draw the same thing
CUTOUT = [(0.12, 0.20, 0.20, 0.22), (0.55, 0.12, 0.18, 0.20), (0.30, 0.55, 0.22, 0.20), (0.68, 0.60, 0.20, 0.22)]
CONDITIONS = {
    "clean":   dict(label="Clean", rects=[], dark=1.0),
    "occ40":   dict(label="Lower 40% hidden", rects=[(0, 0.60, 1, 0.40)], dark=1.0),
    "occ55":   dict(label="Lower 55% hidden", rects=[(0, 0.45, 1, 0.55)], dark=1.0),
    "cutout":  dict(label="Cutout patches", rects=CUTOUT, dark=1.0),
    "lowlight": dict(label="Low light", rects=[], dark=0.25),
}
BONES = [(0, 1), (0, 2), (1, 2), (1, 3), (3, 5), (2, 4), (4, 6), (1, 7), (2, 8), (7, 8),
         (7, 9), (9, 11), (8, 10), (10, 12)]                       # indices into C.BODY


def damage(frame, cond, rng):
    c = CONDITIONS[cond]
    H, W = frame.shape[:2]
    if c["dark"] < 1:
        frame = np.clip(frame.astype(np.float32) * c["dark"] + rng.normal(0, 4, frame.shape), 0, 255).astype(np.uint8)
    for x, y, w, h in c["rects"]:
        frame[int(y * H):int((y + h) * H), int(x * W):int((x + w) * W)] = 0
    return frame


def extract(path, cond):
    """Like common.extract_pose, but applies the test condition to each frame first."""
    import mediapipe as mp
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise HTTPException(400, "This file could not be opened as a video. Try an .mp4 file.")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    pose = mp.solutions.pose.Pose(static_image_mode=False, model_complexity=1,
                                  min_detection_confidence=0.5, min_tracking_confidence=0.5)
    rng, seq, size = np.random.default_rng(0), [], (0, 0)
    while True:
        ok, fr = cap.read()
        if not ok: break
        H, W = fr.shape[:2]; size = (W, H)
        res = pose.process(cv2.cvtColor(damage(fr, cond, rng), cv2.COLOR_BGR2RGB))
        if res.pose_landmarks:
            seq.append([[l.x * W / H, l.y, l.visibility] for l in res.pose_landmarks.landmark])
        else:
            seq.append(np.full((33, 3), np.nan))
    cap.release(); pose.close()
    return np.array(seq, dtype=np.float32).reshape(-1, 33, 3), float(fps), size


def analyse(path, cond):
    t_start = time.time()
    raw, fps, (W, H) = extract(path, cond)
    n = len(raw); dur = n / fps if fps else 0.0
    found = ~np.isnan(raw[:, 0, 0]) if n else np.zeros(0, bool)
    det = float(found.mean()) if n else 0.0
    out = dict(condition=cond, fps=fps, frames=n, duration=round(dur, 2), width=W, height=H, threshold=THR,
               window=WIN, stride=STRIDE, detected=round(det, 3), bones=BONES, rects=CONDITIONS[cond]["rects"],
               dark=CONDITIONS[cond]["dark"], warnings=[])
    # skeleton for the overlay: 13 joints per frame in 0..1 frame coordinates, null when the person is lost
    sk = []
    for f in raw[:, C.BODY, :2]:
        sk.append(None if np.isnan(f[0, 0]) else [[round(float(x * H / W), 4), round(float(y), 4)] for x, y in f])
    out["skeleton"] = sk
    if n < 2 or det == 0:
        out.update(verdict="no_person", times=[], probs=[], alarms=[], seconds=round(time.time() - t_start, 1))
        return out
    t0s = np.arange(0, max(dur - WIN, 0) + 1e-6, STRIDE)
    X = np.stack([C.pose_features(*C.pose_sequence(C.window_raw(raw, fps, t, t + WIN), return_aux=True), ck["feats"])
                  for t in t0s])
    with torch.no_grad():
        prob = F.softmax(NET(torch.tensor((X - ck["mu"]) / ck["sd"], dtype=torch.float32)), 1)[:, 1].numpy()
    t1s = t0s + WIN
    hits = t1s[prob >= THR]
    alarms = []
    for t in hits:                                      # merge consecutive flagged windows into alarm intervals
        if alarms and t - alarms[-1][1] <= 1.5 * STRIDE: alarms[-1][1] = float(t)
        else: alarms.append([float(t), float(t)])
    if det < 0.7: out["warnings"].append(f"The person was found in only {det:.0%} of frames, so this result may be unreliable.")
    if dur < WIN: out["warnings"].append(f"The video is shorter than the {WIN:.0f}-second window the model needs.")
    out.update(verdict="fall" if len(hits) else "no_fall", times=[round(float(t), 3) for t in t1s],
               probs=[round(float(p), 4) for p in prob], alarms=alarms,
               first_alarm=float(hits[0]) if len(hits) else None, max_prob=float(prob.max()),
               max_at=float(t1s[prob.argmax()]), seconds=round(time.time() - t_start, 1))
    return out


# ------------------------------------------------------------------ sample videos from GMDCSA24
def samples():
    idx = C.load_index()
    pick = []
    for cls in ("Fall", "ADL"):
        d = idx[idx.cls == cls]
        for s in sorted(d.subject.unique())[:3]:
            r = d[d.subject == s].iloc[0]
            if os.path.exists(r.path): pick.append(dict(id=r["name"], path=r.path, cls=cls, subject=int(s)))
    return pick


SAMPLES = {s["id"]: s for s in samples()}
app = FastAPI(title="Pose BiGRU fall detector")


@app.get("/")
def index():
    return FileResponse(os.path.join(STATIC, "index.html"))


@app.get("/api/info")
def info():
    return dict(threshold=THR, window=WIN, stride=STRIDE,
                conditions=[dict(id=k, label=v["label"]) for k, v in CONDITIONS.items()],
                samples=[dict(id=s["id"], label=f"Subject {s['subject']} · {'fall' if s['cls'] == 'Fall' else 'normal activity'}",
                              cls=s["cls"]) for s in SAMPLES.values()])


@app.get("/api/sample/{sid}")
def sample_video(sid: str):
    if sid not in SAMPLES: raise HTTPException(404, "Unknown sample video.")
    return FileResponse(SAMPLES[sid]["path"], media_type="video/mp4")


@app.post("/api/analyze")
def analyze(video: UploadFile = File(None), sample: str = Form(""), condition: str = Form("clean")):
    if condition not in CONDITIONS: raise HTTPException(400, "Unknown test condition.")
    if sample:
        if sample not in SAMPLES: raise HTTPException(404, "Unknown sample video.")
        return analyse(SAMPLES[sample]["path"], condition)
    if video is None: raise HTTPException(400, "Choose a video file or a sample first.")
    suffix = os.path.splitext(video.filename or "")[1] or ".mp4"
    tmp = tempfile.NamedTemporaryFile(suffix=suffix, delete=False)
    try:
        with tmp:
            size = 0
            while chunk := video.file.read(1 << 20):
                size += len(chunk)
                if size > MAX_BYTES: raise HTTPException(413, "The video is larger than 200 MB. Trim it and try again.")
                tmp.write(chunk)
        return analyse(tmp.name, condition)
    finally:
        os.unlink(tmp.name)


if __name__ == "__main__":
    import uvicorn
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--host", default="127.0.0.1")
    a = ap.parse_args()
    print(f"Fall detector demo: http://localhost:{a.port}")
    uvicorn.run(app, host=a.host, port=a.port, log_level="warning")
