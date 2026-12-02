"""Detection delay and false alarms per minute, from the out-of-fold window predictions.
python 03_alarm_eval.py --tag gru_full
An alarm is raised at the END of a window (the model has only seen the past), so
delay = (end of first flagged fall window) - (annotated fall start)."""
import argparse
import numpy as np, pandas as pd
import common as C

ap = argparse.ArgumentParser()
ap.add_argument("--tag", required=True, help="e.g. gru_full, rf_full")
ap.add_argument("--stride", type=float, default=C.STRIDE_S)
ap.add_argument("--thr", type=float, nargs="+", default=[0.3, 0.5, 0.7, 0.9])
a = ap.parse_args()

W = pd.read_csv(f"results/{a.tag}_oof.csv")
onsets = C.parse_fall_onsets()


def union_len(g):                       # seconds of video covered by a set of windows
    tot, cur_s, cur_e = 0.0, None, None
    for s, e in sorted(zip(g.t0, g.t1)):
        if cur_e is None or s > cur_e:
            if cur_e is not None: tot += cur_e - cur_s
            cur_s, cur_e = s, e
        else:
            cur_e = max(cur_e, e)
    return tot + (cur_e - cur_s if cur_e is not None else 0.0)


rows = []
# runs from train.py --val nested also store the threshold chosen on the validation subjects ('thr' column):
# that row is the honest operating point; the fixed thresholds are shown for the trade-off curve.
for thr in list(a.thr) + (["val"] if "thr" in W.columns and not (W.thr == 0.5).all() else []):
    flag = lambda d: d.prob >= (d.thr if thr == "val" else thr)
    delays, n_fall, hit, events, neg_s = [], 0, 0, 0, 0.0
    for name, g in W.groupby("name"):
        neg = g[g.label == 0]
        neg_s += union_len(neg)
        fl = np.sort(neg[flag(neg)].t0.values)               # false alarms = flagged normal windows,
        if len(fl):                                          # consecutive ones merged into one event
            events += 1 + int((np.diff(fl) > 1.5 * a.stride).sum())
        if name in onsets:
            n_fall += 1
            pos = g[(g.label == 1) & flag(g)]
            if len(pos):
                hit += 1
                delays.append(pos.t1.min() - onsets[name][0])
    rows.append(dict(threshold=thr, falls_detected=f"{hit}/{n_fall}", recall=round(hit / max(n_fall, 1), 3),
                     median_delay_s=round(float(np.median(delays)), 2) if delays else np.nan,
                     mean_delay_s=round(float(np.mean(delays)), 2) if delays else np.nan,
                     false_alarms=events, normal_minutes=round(neg_s / 60, 1),
                     false_alarms_per_min=round(events / max(neg_s / 60, 1e-9), 3)))
out = pd.DataFrame(rows)
print(out.to_string(index=False))
out.to_csv(f"results/{a.tag}_alarm.csv", index=False)
