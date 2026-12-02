# Pose-based fall detection on GMDCSA24

Run everything from this folder, with the dataset folder next to the scripts.

Not in the repo: the GMDCSA24 videos (~1 GB, download the dataset and put the
`GMDCSA24-A-Dataset-for-Human-Fall-Detection-in-Videos-master` folder here) and `processed/pose/`
(run `02_extract_pose.py` to regenerate it). The trained model (`models/gru_final.pt`) and all results are
included, so `predict.py` and the web demo work without retraining.

```
export FALL_ROOT="GMDCSA24-A-Dataset-for-Human-Fall-Detection-in-Videos-master"
python 01_explore.py         # index.csv (fps, duration, ...), figures, annotation heads
python 02_extract_pose.py    # MediaPipe keypoints -> processed/pose/*.npy  (resumable)

# all train.py runs use nested validation by default (results saved as <model>_<feats>_nested);
# add --val none for the old fixed-settings / threshold-0.5 runs (saved without the _nested suffix)

# baseline: random forest (same windows, features and splits)
python train.py --model rf --feats full

# our algorithm: pose BiGRU (reported results use seed 0; add --seed N for other seeds, saved as _sN)
python train.py --model gru --feats full

python 03_alarm_eval.py --tag gru_full_nested   # detection delay + false alarms/min ('val' row = chosen threshold)
python 03_alarm_eval.py --tag rf_full_nested
python compare.py                            # summary table + chart in results/

# deployable model + prediction on new videos
python train_final.py                        # GRU on all 4 subjects (epochs/threshold from the nested run) -> models/gru_final.pt
python predict.py my_video.mp4               # FALL / no fall, alarm time, plot in results/predictions/

# web demo (upload a video, skeleton overlay, P(fall) timeline, robustness test conditions)
pip install fastapi uvicorn python-multipart  # once
python webapp/app.py                          # open http://localhost:7860
tailscale funnel 7860                         # optional: public https link (stop it with: tailscale funnel reset)
```

Files: `common.py` (index, pose preprocessing, window labelling) - `models.py` (PoseGRU) -
`train.py` (leave-one-subject-out test, with an inner leave-one-subject-out validation split
that picks hyperparameters / GRU epochs and the decision threshold) - `03_alarm_eval.py` - `compare.py`.
`--feats`: coords < cues < angles < full (adds torso/hip cues, joint angles, visibility + missing flag).
