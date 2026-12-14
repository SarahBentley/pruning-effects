"""Sanity checks. Run: python tests/test_metrics.py"""
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
from metrics import best_layer_score, prepare  # noqa: E402
from prune import prune, sparsity_report  # noqa: E402

torch.manual_seed(0)
N, L, D = 256, 3, 64
X = prepare(torch.randn(N, L, D))
R = prepare(torch.randn(N, L, D))

# identical features -> perfect alignment
for m, kw in [("mutual_knn", {"topk": 10}), ("cka", {}), ("unbiased_cka", {})]:
    s, _ = best_layer_score(X, X, m, pairing="diag", **kw)
    assert abs(s - 1) < 1e-4, (m, s)

# independent features -> near chance (k/N for mutual_knn)
s, _ = best_layer_score(X, R, "mutual_knn", pairing="diag", topk=10)
assert s < 0.1, s

# vectorized all-pairs path == per-pair loop
import torch.nn.functional as F  # noqa: E402
from metrics import METRICS, layer_score_matrix  # noqa: E402
A, B = prepare(torch.randn(N, 4, D)), prepare(torch.randn(N, 5, 32) + 0.3 * torch.randn(N, 5, 1))
As = [F.normalize(A[:, i], dim=-1) for i in range(4)]
Bs = [F.normalize(B[:, j], dim=-1) for j in range(5)]
for m, kw in [("mutual_knn", {"topk": 10}), ("cka", {})]:
    S = layer_score_matrix(As, Bs, m, **kw)
    for i in range(4):
        for j in range(5):
            assert abs(S[i, j].item() - METRICS[m](As[i], Bs[j], **kw)) < 1e-4, (m, i, j)

# pruning hits the target sparsity (the shared library needs a model with an nn.ModuleList of blocks)
class Net(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = torch.nn.ModuleList(
            [torch.nn.Sequential(torch.nn.Linear(64, 128), torch.nn.ReLU(), torch.nn.Linear(128, 64))])

    def forward(self, input):
        return self.blocks[0](input)


for method in ["random", "magnitude"]:
    net = Net()
    prune(net, method, 0.75)
    assert abs(sparsity_report(net) - 0.75) < 1e-3
net = Net()
prune(net, "wanda-c4", 0.5, calib_batches=[{"input": torch.randn(32, 64)}])
assert abs(sparsity_report(net) - 0.5) < 1e-3

print("all tests passed")
