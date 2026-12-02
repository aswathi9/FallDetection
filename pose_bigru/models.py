import torch.nn as nn


class PoseGRU(nn.Module):
    """Pose-based model: per-frame pose features -> 2-layer BiGRU -> mean pool -> classifier."""
    def __init__(s, f=76, h=96, n_cls=2, p=0.3):
        super().__init__()
        s.inp = nn.Sequential(nn.Linear(f, h), nn.ReLU(), nn.Dropout(p))
        s.gru = nn.GRU(h, h, num_layers=2, batch_first=True, bidirectional=True, dropout=p)
        s.head = nn.Sequential(nn.Dropout(p), nn.Linear(2 * h, n_cls))

    def forward(s, x):
        o, _ = s.gru(s.inp(x))
        return s.head(o.mean(1))
