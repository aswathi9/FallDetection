"""Train the deployable pose BiGRU on ALL subjects and save it for predict.py.
    python train_final.py                      # settings taken from results/gru_full_nested.json
The number of epochs and the decision threshold are the medians of what the nested validation chose in
each LOSO fold, so nothing here is tuned on test data. The LOSO numbers in results/ remain the performance
estimate; this model is only for running on new videos (don't score it on GMDCSA24 videos: it has seen them)."""
import os, json, argparse, time
import numpy as np, torch, torch.nn.functional as F
import common as C, models as M

ap = argparse.ArgumentParser()
ap.add_argument("--from-run", default="results/gru_full_nested.json", help="nested run to take epochs/threshold from")
ap.add_argument("--out", default="models/gru_final.pt")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--device", default="auto", choices=["auto", "cpu", "mps", "cuda"])
args = ap.parse_args()

run = json.load(open(args.from_run))
ra = run["args"]
epochs = int(np.median([f["epochs"] for f in run["folds"].values()]))
thr = float(np.median([f["thr"] for f in run["folds"].values()]))
print(f"from {args.from_run}: feats={ra['feats']}  epochs={epochs} (of a {ra['epochs']}-epoch cosine schedule)  threshold={thr:.3f}")

np.random.seed(args.seed); torch.manual_seed(args.seed); rng = np.random.default_rng(args.seed)
dev = torch.device(args.device if args.device != "auto" else
                   "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")

# ---------------------------------------------------------------- same windows / features as train.py
df = C.load_index().reset_index(drop=True)
W, _ = C.make_windows(df, ra["win"], ra["stride"])
cache = {}
def seq_of(r):
    v = int(r.video)
    if v not in cache: cache[v] = np.load(f"{C.PROC}/pose/{df.name[v]}.npy")
    return C.window_raw(cache[v], df.fps[v], r.t0, r.t1)
raws = [seq_of(r) for r in W.itertuples()]
y = W.label.values
build = lambda r, aug=False: C.pose_features(*C.pose_sequence(r, aug, rng, return_aux=True), ra["feats"])
X0 = np.stack([build(r) for r in raws])
mu, sd = X0.mean((0, 1)), X0.std((0, 1)) + 1e-6
norm = lambda x: torch.tensor((x - mu) / sd, dtype=torch.float32, device=dev)
print(f"{len(W)} windows from {W.subject.nunique()} subjects (pos={int(y.sum())}), device {dev}")

# ---------------------------------------------------------------- training (same recipe as train.py)
net = M.PoseGRU(f=X0.shape[2]).to(dev)
opt = torch.optim.AdamW(net.parameters(), lr=ra["lr"], weight_decay=1e-2)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, ra["epochs"])
c = np.bincount(y, minlength=2).astype(float)
w = torch.tensor(len(y) / (2 * np.maximum(c, 1)), dtype=torch.float32, device=dev)
t0 = time.time()
for ep in range(epochs):
    net.train(); tot = 0.0
    order = np.random.permutation(len(y))
    for i in range(0, len(order), ra["bs"]):
        b = order[i:i + ra["bs"]]
        loss = F.cross_entropy(net(norm(np.stack([build(raws[j], True) for j in b]))),
                               torch.tensor(y[b], device=dev), weight=w, label_smoothing=0.05)
        opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item() * len(b)
    sched.step()
    print(f"  epoch {ep + 1}/{epochs} loss {tot / len(y):.4f} ({time.time() - t0:.0f}s)", flush=True)

os.makedirs(os.path.dirname(args.out), exist_ok=True)
torch.save(dict(state_dict=net.cpu().state_dict(), mu=mu, sd=sd, thr=thr, n_feat=int(X0.shape[2]),
                feats=ra["feats"], win=ra["win"], stride=ra["stride"], epochs=epochs, source=args.from_run), args.out)
print("saved", args.out)
