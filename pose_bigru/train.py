"""Leave-one-subject-out evaluation of the pose-based models, with nested validation.
    python train.py --model gru --feats full          # pose BiGRU (our algorithm)
    python train.py --model rf --feats full           # random forest baseline, same features/splits
    python train.py --model gru --val none            # old behaviour: fixed settings, threshold 0.5
Samples are 2-second real-time windows labelled from the Fall.csv annotations.

Nested validation (--val nested, the default)
    outer loop: each subject in turn is the TEST subject (never seen while choosing anything).
    inner loop: the remaining subjects are split leave-one-subject-out again; each one in turn is the
                VALIDATION subject. The validation predictions choose
                  - random forest: the hyperparameters from a small grid (best average precision),
                  - BiGRU:     the number of training epochs (early stopping, best average precision),
                  - both:      the decision threshold (best F1 on the validation predictions).
    The model is then retrained on all training subjects with those choices and scored once on the test subject."""
import os, json, argparse, time
import numpy as np, pandas as pd
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
                             confusion_matrix, average_precision_score)
import common as C

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True, choices=["gru", "rf"])
ap.add_argument("--feats", default="full", choices=C.FEATS, help="feature ablation level")
ap.add_argument("--val", default="nested", choices=["nested", "none"],
                help="nested: tune hyperparameters/epochs + threshold on validation subjects; none: fixed, thr 0.5")
ap.add_argument("--epochs", type=int, default=60, help="GRU: max epochs (nested: early stopping picks <= this)")
ap.add_argument("--eval-every", type=int, default=5, help="GRU: validation check interval (epochs)")
ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--bs", type=int, default=16)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--device", default="auto", choices=["auto", "cpu", "mps", "cuda"])
ap.add_argument("--win", type=float, default=2.0)
ap.add_argument("--stride", type=float, default=0.25)
args = ap.parse_args()
np.random.seed(args.seed)
os.makedirs("results", exist_ok=True)
tag = f"{args.model}_{args.feats}" + ("_nested" if args.val == "nested" else "") + (f"_s{args.seed}" if args.seed else "")
NESTED = args.val == "nested"


def metrics(y, prob, thr=0.5):
    """thr can be a scalar or one threshold per sample (pooled results over folds with different thresholds)."""
    p = (prob >= thr).astype(int)
    return dict(acc=float(accuracy_score(y, p)), precision=float(precision_score(y, p, zero_division=0)),
                recall=float(recall_score(y, p, zero_division=0)), f1=float(f1_score(y, p, zero_division=0)),
                auc=float(roc_auc_score(y, prob)) if len(set(y)) > 1 else float("nan"),
                cm=confusion_matrix(y, p, labels=[0, 1]).tolist())


THR_GRID = np.round(np.arange(0.05, 0.951, 0.01), 2)


def best_threshold(y, prob):
    """Threshold with the best F1 on validation predictions."""
    f = [f1_score(y, (prob >= t).astype(int), zero_division=0) for t in THR_GRID]
    return float(THR_GRID[int(np.argmax(f))])


def val_score(y, prob):
    """Model-selection criterion: average precision (threshold-free, suited to rare positives)."""
    return float(average_precision_score(y, prob))


def build(r, aug=False, rng=None):
    kp, aux = C.pose_sequence(r, aug, rng, return_aux=True)
    return C.pose_features(kp, aux, args.feats)


# ------------------------------------------------------------ data: labelled 2-s windows
df = C.load_index().reset_index(drop=True)
W, missing = C.make_windows(df, args.win, args.stride)
print(f"{len(W)} windows  (pos={int(W.label.sum())}, neg={int((1 - W.label).sum())});",
      f"{len(missing)} fall videos without a parsable fall time: {missing}")
for n in missing:
    print("   unparsed annotation:", n, "->", repr(C.UNPARSED.get(n)))
y_all, subs = W.label.values, W.subject.values
idx = np.arange(len(W))
cache = {}


def seq_of(k):
    r = W.iloc[k]; v = int(r.video)
    if v not in cache: cache[v] = np.load(f"{C.PROC}/pose/{df.name[v]}.npy")
    return C.window_raw(cache[v], df.fps[v], r.t0, r.t1)


raws = [seq_of(k) for k in range(len(W))]
subjects = sorted(set(subs))
oof = np.zeros(len(y_all)); oof_thr = np.full(len(y_all), 0.5); folds = {}
t_start = time.time()
print(f"validation: {args.val}")

# ------------------------------------------------------------ random forest baseline
if args.model == "rf":
    from sklearn.ensemble import RandomForestClassifier
    X = np.stack([C.summary_features(build(r)) for r in raws])   # min/max/mean/std of each feature per window

    def mk(p):
        return RandomForestClassifier(300, max_depth=p["max_depth"], min_samples_leaf=p["min_samples_leaf"],
                                      class_weight="balanced", random_state=args.seed, n_jobs=-1)

    DEFAULT = dict(max_depth=None, min_samples_leaf=1)
    GRID = [dict(max_depth=d, min_samples_leaf=l) for d in (None, 8) for l in (1, 5)]

    for s in subjects:
        te, trn = subs == s, subs != s
        p, thr, sc = DEFAULT, 0.5, float("nan")
        if NESTED:
            best = None
            for cand in GRID:
                vp = np.zeros(len(y_all))
                for v in subjects:
                    if v == s: continue
                    itr, iva = trn & (subs != v), subs == v
                    vp[iva] = mk(cand).fit(X[itr], y_all[itr]).predict_proba(X[iva])[:, 1]
                c_sc = val_score(y_all[trn], vp[trn])
                print(f"  test {s}  {cand}  val AP={c_sc:.3f}")
                if best is None or c_sc > best[0]: best = (c_sc, cand, vp[trn])
            sc, p, vp_tr = best
            thr = best_threshold(y_all[trn], vp_tr)
        clf = mk(p).fit(X[trn], y_all[trn])
        oof[te] = clf.predict_proba(X[te])[:, 1]; oof_thr[te] = thr
        folds[int(s)] = dict(metrics(y_all[te], oof[te], thr), params=p, thr=thr, val_ap=sc)
        print("subject", s, folds[int(s)])

# ------------------------------------------------------------ pose BiGRU (our algorithm)
else:
    import torch, torch.nn.functional as F
    import models as M
    torch.manual_seed(args.seed)
    dev = torch.device(args.device if args.device != "auto" else
                       "cuda" if torch.cuda.is_available() else
                       "mps" if torch.backends.mps.is_available() else "cpu")
    print("device:", dev)
    rng = np.random.default_rng(args.seed)
    X0 = np.stack([build(r) for r in raws])                    # un-augmented features, computed once
    nf = X0.shape[2]

    def predict(net, x):
        net.eval()
        with torch.no_grad():
            return F.softmax(net(x), 1)[:, 1].cpu().numpy()

    def train_gru(tr, n_epochs, val=None, label=""):
        """Train on windows `tr` for n_epochs. The cosine LR schedule always spans args.epochs, so stopping
        at epoch E gives exactly the model the validation run had at epoch E.
        With `val`, returns {epoch: validation probabilities} every --eval-every epochs."""
        mu, sd = X0[tr].mean((0, 1)), X0[tr].std((0, 1)) + 1e-6   # statistics from training subjects only
        norm = lambda x: torch.tensor((x - mu) / sd, dtype=torch.float32, device=dev)
        net = M.PoseGRU(f=nf).to(dev)
        opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)
        c = np.bincount(y_all[tr], minlength=2).astype(float)
        w = torch.tensor(len(tr) / (2 * np.maximum(c, 1)), dtype=torch.float32, device=dev)
        xva = norm(X0[val]) if val is not None else None
        snaps = {}
        for ep in range(n_epochs):
            net.train(); tot = 0.0
            order = np.random.permutation(tr)
            for i in range(0, len(order), args.bs):
                b = order[i:i + args.bs]
                x = norm(np.stack([build(raws[j], True, rng) for j in b]))
                y = torch.tensor(y_all[b], device=dev)
                loss = F.cross_entropy(net(x), y, weight=w, label_smoothing=0.05)
                opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item() * len(b)
            sched.step()
            msg = ""
            if val is not None and ((ep + 1) % args.eval_every == 0 or ep + 1 == n_epochs):
                snaps[ep + 1] = predict(net, xva)
                msg = f"  val AP {val_score(y_all[val], snaps[ep + 1]):.3f}"
            if (ep + 1) % 10 == 0 or ep == 0 or ep + 1 == n_epochs:
                print(f"  {label} epoch {ep + 1}/{n_epochs} loss {tot / len(tr):.4f}{msg} "
                      f"({time.time() - t_start:.0f}s)", flush=True)
        return net, norm, snaps

    for s in subjects:
        te, tr = idx[subs == s], idx[subs != s]
        best_ep, thr, curve = args.epochs, 0.5, None
        if NESTED:
            inner = []                                          # (validation windows, {epoch: probs})
            for v in subjects:
                if v == s: continue
                iva, itr = idx[subs == v], idx[(subs != s) & (subs != v)]
                inner.append((iva, train_gru(itr, args.epochs, iva, f"test {s} | val {v}")[2]))
            vidx = np.concatenate([iva for iva, _ in inner])
            pooled = {e: np.concatenate([sn[e] for _, sn in inner]) for e in inner[0][1]}
            curve = {e: val_score(y_all[vidx], p) for e, p in pooled.items()}
            best_ep = max(curve, key=curve.get)                 # earliest epoch with the best validation AP
            thr = best_threshold(y_all[vidx], pooled[best_ep])
            print(f"  test {s}: chosen epochs={best_ep} (val AP {curve[best_ep]:.3f}), threshold={thr:.2f}")
        net, norm, _ = train_gru(tr, best_ep, label=f"test {s} | final")
        oof[te] = predict(net, norm(X0[te])); oof_thr[te] = thr
        folds[int(s)] = dict(metrics(y_all[te], oof[te], thr), epochs=best_ep, thr=thr,
                             val_ap=curve[best_ep] if curve else float("nan"), val_curve=curve)
        print("subject", s, {k: v for k, v in folds[int(s)].items() if k != "val_curve"})

# ------------------------------------------------------------ results
overall = metrics(y_all, oof, oof_thr)
W["prob"], W["thr"] = oof, oof_thr   # video-level decision: fall if ANY window is flagged
V = W.groupby("name").agg(y=("label", "max"), prob=("prob", "max"), thr=("thr", "first"))
video = metrics(V.y.values, V.prob.values, V.thr.values)
W.to_csv(f"results/{tag}_oof.csv", index=False)
print("video-level (max over windows):", "  ".join(f"{k}={video[k]:.3f}" for k in ("acc", "precision", "recall", "f1", "auc")))
print(f"\n{tag}: pooled LOSO (window-level)  " + "  ".join(f"{k}={overall[k]:.3f}" for k in ("acc", "precision", "recall", "f1", "auc")),
      f"({time.time() - t_start:.0f}s)")
json.dump(dict(model=tag, overall=overall, video=video, folds=folds, args=vars(args)),
          open(f"results/{tag}.json", "w"), indent=2)
