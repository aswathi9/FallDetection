"""Step 6: Streamlit demo. Upload a video -> pose -> ST-GCN -> fall probability over time.

Run from the project folder:   streamlit run app.py
"""
import tempfile
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
import torch
from ultralytics import YOLO

import extract_keypoints as ek
from data import CONF_MIN, FPS, STRIDE, WINDOW, add_motion, apply_occlusion, normalize_keypoints
from model import EDGES, STGCN

MODEL_PATH = Path("weights/stgcn_final.pt")
MAX_SECONDS = 20

st.set_page_config(page_title="Fall detection (ST-GCN)", layout="wide")


@st.cache_resource
def load_models():
    pose = YOLO("weights/yolo11s-pose.pt")
    gcn = STGCN()
    gcn.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
    gcn.eval()
    return pose, gcn


def windows_from(arr):
    if len(arr) < WINDOW:
        arr = np.concatenate([arr, np.repeat(arr[-1:], WINDOW - len(arr), 0)])
    starts = list(range(0, len(arr) - WINDOW + 1, STRIDE))
    return starts, np.stack([arr[s:s + WINDOW] for s in starts]).astype(np.float32)


@torch.no_grad()
def score(gcn, W, hide_mode, hide_level):
    x = torch.tensor(W)
    if hide_mode != "none":
        x = apply_occlusion(x, hide_mode, hide_level, torch.Generator().manual_seed(0))
    return torch.softmax(gcn(add_motion(x)), -1)[:, 1].numpy(), x


def draw_skeleton(frame, xy, conf):
    out = frame.copy()
    for i, j in EDGES:
        if conf[i] >= CONF_MIN and conf[j] >= CONF_MIN:
            cv2.line(out, tuple(map(int, xy[i])), tuple(map(int, xy[j])), (0, 220, 0), 3)
    for k in range(len(xy)):
        if conf[k] >= CONF_MIN:
            cv2.circle(out, tuple(map(int, xy[k])), 5, (0, 0, 255), -1)
    return out


st.title("Video-based fall detection - skeleton ST-GCN")
st.caption("Pipeline: video -> YOLO11 pose (17 joints) -> windows of 3 s -> ST-GCN -> P(fall) per window")

if not MODEL_PATH.exists():
    st.error(f"Trained model not found at {MODEL_PATH}. Run train_final.py first.")
    st.stop()

with st.sidebar:
    st.header("Settings")
    thr = st.slider("Decision threshold", 0.1, 0.95, 0.5, 0.05)
    st.subheader("Simulate occlusion")
    hide_mode = st.selectbox("Hide body parts", ["none", "legs", "lower", "joints", "frames"],
                             format_func=lambda m: {"none": "None", "legs": "Knees + ankles", "lower": "Hips + legs",
                                                    "joints": "Random joints", "frames": "Block of frames"}[m])
    hide_level = st.slider("Amount (random joints / frames)", 0.0, 0.8, 0.3, 0.1) if hide_mode in ("joints", "frames") else 1.0

up = st.file_uploader("Upload a video (mp4, mov, avi)", type=["mp4", "mov", "avi"])
if up is None:
    st.info("Upload a short clip of a person (up to 20 s). Example clips are in the GMDCSA-24 dataset.")
    st.stop()

pose, gcn = load_models()
with tempfile.NamedTemporaryFile(suffix=Path(up.name).suffix, delete=False) as f:
    f.write(up.read())
    path = f.name

cap = cv2.VideoCapture(path)
dur = cap.get(cv2.CAP_PROP_FRAME_COUNT) / max(cap.get(cv2.CAP_PROP_FPS), 1)
cap.release()
if dur > MAX_SECONDS:
    st.warning(f"Clip is {dur:.0f} s; please upload one under {MAX_SECONDS} s to keep the demo responsive.")
    st.stop()

with st.spinner("Estimating poses..."):
    kp = ek.process_clip(pose, path)
frames, _ = ek.read_resampled(path, FPS)
arr = normalize_keypoints(kp["xy"], kp["conf"], kp["width"], kp["height"])
starts, W = windows_from(arr)
prob, x_used = score(gcn, W, hide_mode, hide_level)

t_win = [(s + WINDOW / 2) / FPS for s in starts]
peak = float(prob.max())
fall = peak >= thr
c1, c2, c3 = st.columns(3)
c1.metric("Verdict", "FALL DETECTED" if fall else "No fall")
c2.metric("Peak fall probability", f"{peak:.2f}")
c3.metric("Person detected in", f"{(kp['conf'].sum(1) > 0).mean():.0%} of frames")
(st.error if fall else st.success)(
    f"Fall-like motion around t = {t_win[int(prob.argmax())]:.1f} s." if fall else "No window exceeded the threshold.")

left, right = st.columns([3, 2])
with left:
    fig, ax = plt.subplots(figsize=(7, 3))
    ax.plot(t_win, prob, marker="o", color="#1f77b4")
    ax.axhline(thr, color="#c0504d", ls="--", label=f"threshold {thr:.2f}")
    ax.set_ylim(0, 1.02); ax.set_xlabel("time at window centre (s)"); ax.set_ylabel("P(fall)")
    ax.grid(alpha=.3); ax.legend()
    st.pyplot(fig)
    st.caption("Each point = one 3-second window. The model sees joint positions, motion and detector confidence, "
               "never the pixels.")
with right:
    i = st.slider("Frame", 0, len(frames) - 1, int(prob.argmax() * STRIDE + WINDOW // 2) if fall else 0)
    i = min(i, len(frames) - 1)
    conf = kp["conf"][i].copy()
    if hide_mode != "none":                               # show which joints the simulated occlusion removed
        wi = min(max((i - WINDOW // 2) // STRIDE, 0), len(starts) - 1)
        conf = conf * (x_used[wi, min(max(i - starts[wi], 0), WINDOW - 1), :, 2].numpy() > 0)
    st.image(cv2.cvtColor(draw_skeleton(frames[i], kp["xy"][i], conf), cv2.COLOR_BGR2RGB),
             caption=f"t = {i / FPS:.1f} s  (green = skeleton the model can see)")
