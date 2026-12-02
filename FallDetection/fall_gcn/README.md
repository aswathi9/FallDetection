# Skeleton ST-GCN fall detection (GMDCSA-24)

Pipeline: video -> YOLO11s-pose (17 COCO joints, 10 fps) -> 3 s windows -> compact ST-GCN (291k params) -> P(fall).

## Run order
```
python -m venv .venv && source .venv/bin/activate
pip install torch numpy scipy scikit-learn pandas matplotlib opencv-python-headless ultralytics streamlit tabulate
# weights/yolo11s-pose.pt: https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11s-pose.pt
python extract_keypoints.py <GMDCSA24 folder> keypoints   # ~20 min on 2 CPU cores
python experiment.py --data <GMDCSA24 folder> --seeds 2 --epochs 20   # LOSO, ~35 min
python analyze.py results                                  # tables + results/occlusion_f1.png
python train_final.py --occ_aug 1                          # -> weights/stgcn_final.pt
streamlit run app.py
```

## Files
extract_keypoints.py (pose), data.py (labels, windows, augmentation, synthetic occlusion), model.py (ST-GCN),
experiment.py (leave-one-subject-out training + robustness eval), analyze.py (metrics/plots), app.py (demo).

## Method notes for the report
* Split: leave-one-subject-out (4 folds) - the model is always tested on a person it never saw.
* Label: window = FALL if >=50% inside an annotated Falling segment, NO-FALL if 0%; 116 ambiguous windows
  (0-50%) excluded from window metrics. Clip prediction = FALL if max window probability >= 0.5.
* Low light = clips recorded at "Night" or "Lights Off" (47 of 160).
* Annotation fixes: "[2.3 6]" typo in Subject4/Fall/09 parsed as 2.3-6; Subject4/Fall/15 has no time range,
  assumed fall starts when the sitting segment ends (1.7 s) and runs to the clip end.
* Dataset paper's abstract swaps the class counts; the actual counts are 79 fall / 81 ADL.
* Only 2 seeds were run, so std values are rough.

## AI-usage statement (adapt for the report)
Claude (Anthropic) was used to implement the keypoint-extraction pipeline, the ST-GCN model, the training and
evaluation scripts and the Streamlit app, and to run the experiments, as permitted by the course instructor.
[Add: what you reviewed/changed yourself.]
