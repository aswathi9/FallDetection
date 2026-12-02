"""Step 3: the ST-GCN (Spatial-Temporal Graph Convolutional Network), a compact variant.

Idea in one paragraph: the 17 COCO joints form a graph (bones = edges). A *spatial*
graph convolution lets every joint mix in features from the joints it is connected to;
a *temporal* convolution then slides along the time axis of every joint. Stacking a few
of these blocks lets the network see how posture evolves, e.g. hips dropping fast
while the torso rotates toward horizontal.

Follows Yan et al., "Spatial Temporal Graph Convolutional Networks for Skeleton-Based
Action Recognition" (AAAI 2018): 3-way "spatial configuration" partitioning of the
adjacency matrix and a learnable edge-importance mask. Smaller than the original
(4 blocks instead of 9) because the dataset only has 160 clips.
"""
import numpy as np
import torch
import torch.nn as nn

NUM_JOINTS = 17
EDGES = [(15, 13), (13, 11), (16, 14), (14, 12), (11, 12), (5, 11), (6, 12), (5, 6),
         (5, 7), (6, 8), (7, 9), (8, 10), (1, 2), (0, 1), (0, 2), (1, 3), (2, 4),
         (3, 5), (4, 6)]
ROOTS = (11, 12)   # hips = body centre; hop distance to them defines the partitions


def build_adjacency():
    """(3, V, V): subset 0 = self + same-distance, 1 = closer to centre, 2 = farther."""
    V = NUM_JOINTS
    A = np.zeros((V, V))
    for i, j in EDGES:
        A[i, j] = A[j, i] = 1
    # hop distance to the hips (BFS)
    dist = np.full(V, np.inf)
    dist[list(ROOTS)] = 0
    frontier = list(ROOTS)
    while frontier:
        nxt = []
        for u in frontier:
            for v in np.nonzero(A[u])[0]:
                if dist[v] == np.inf:
                    dist[v] = dist[u] + 1
                    nxt.append(v)
        frontier = nxt
    parts = np.zeros((3, V, V))
    for i in range(V):
        parts[0, i, i] = 1
        for j in np.nonzero(A[i])[0]:
            k = 0 if dist[j] == dist[i] else (1 if dist[j] < dist[i] else 2)
            parts[k, i, j] = 1
    deg = parts.sum(axis=(0, 2))                  # total neighbours per joint
    parts = parts / deg[None, :, None]            # row-normalise
    return torch.tensor(parts, dtype=torch.float32)


class STGCNBlock(nn.Module):
    def __init__(self, cin, cout, A, stride=1, kernel_t=9, dropout=0.2, residual=True):
        super().__init__()
        K = A.shape[0]
        self.register_buffer("A", A)
        self.edge_importance = nn.Parameter(torch.ones_like(A))     # learnable mask per bone
        self.gcn = nn.Conv2d(cin, cout * K, kernel_size=1)           # per-joint feature transform
        self.K, self.cout = K, cout
        self.tcn = nn.Sequential(
            nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, (kernel_t, 1), (stride, 1), ((kernel_t - 1) // 2, 0)),
            nn.BatchNorm2d(cout), nn.Dropout(dropout),
        )
        if not residual:
            self.res = lambda x: 0
        elif cin == cout and stride == 1:
            self.res = nn.Identity()
        else:
            self.res = nn.Sequential(nn.Conv2d(cin, cout, 1, (stride, 1)), nn.BatchNorm2d(cout))
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):                                  # x: (N, C, T, V)
        res = self.res(x)
        y = self.gcn(x)
        N, _, T, V = y.shape
        y = y.view(N, self.K, self.cout, T, V)
        y = torch.einsum("nkctv,kvw->nctw", y, self.A * self.edge_importance)  # mix along bones
        return self.relu(self.tcn(y) + res)


class STGCN(nn.Module):
    def __init__(self, in_channels=5, num_classes=2, widths=(32, 64, 64, 128), dropout=0.3):
        super().__init__()
        A = build_adjacency()
        self.data_bn = nn.BatchNorm1d(in_channels * NUM_JOINTS)
        chans = (in_channels,) + tuple(widths)
        strides = (1, 2, 1, 2)
        self.blocks = nn.ModuleList(
            STGCNBlock(chans[i], chans[i + 1], A, stride=strides[i], dropout=dropout, residual=i > 0)
            for i in range(len(widths))
        )
        self.fc = nn.Linear(widths[-1], num_classes)

    def forward(self, x):                                  # x: (N, T, V, C)
        N, T, V, C = x.shape
        x = x.permute(0, 3, 2, 1).reshape(N, C * V, T)     # BN over each (channel, joint)
        x = self.data_bn(x).view(N, C, V, T).permute(0, 1, 3, 2)   # -> (N, C, T, V)
        for blk in self.blocks:
            x = blk(x)
        return self.fc(x.mean(dim=(2, 3)))                 # global average pool over time+joints
