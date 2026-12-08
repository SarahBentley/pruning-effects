"""Representational alignment metrics.

Re-implements the conventions of Huh et al. (2024), "The Platonic Representation
Hypothesis" (github.com/minyoungg/platonic-rep, metrics.py + measure_alignment.py):

  1. clamp outliers at the 0.95 quantile of |feats| (over all layers of a model)
  2. L2-normalize each layer's features
  3. score every (layer_x, layer_y) pair and report the max

Features are tensors of shape [N, L, D] (samples, layers, hidden dim).
"""
import torch
import torch.nn.functional as F


def mutual_knn(A, B, topk=10):
    """Mean fraction of the top-k nearest neighbors (inner product) shared by A and B."""
    n = A.shape[0]
    mask_A = torch.zeros(n, n, device=A.device).scatter_(1, _knn(A, topk), 1.0)
    mask_B = torch.zeros(n, n, device=B.device).scatter_(1, _knn(B, topk), 1.0)
    return ((mask_A * mask_B).sum(1) / topk).mean().item()


def cka(A, B, unbiased=False):
    """Linear CKA. unbiased=True uses the unbiased HSIC estimator (Song et al. 2012)."""
    K, L = A @ A.T, B @ B.T
    hsic = _hsic_unbiased if unbiased else _hsic_biased
    return (hsic(K, L) / (torch.sqrt(hsic(K, K) * hsic(L, L)) + 1e-6)).item()


def unbiased_cka(A, B):
    return cka(A, B, unbiased=True)


METRICS = {"mutual_knn": mutual_knn, "cka": cka, "unbiased_cka": unbiased_cka}


def prepare(feats, q=0.95):
    """Clamp outliers at the q-quantile of |feats| (exact, over the whole tensor)."""
    feats = torch.nan_to_num(feats.float(), nan=0.0)  # collapsed pruned models can emit NaN; inf is clamped below
    if q < 1:
        flat = feats.abs().flatten()
        thr = flat.kthvalue(int(q * flat.numel()) + 1).values
        feats = feats.clamp(-thr, thr)
    return feats


def best_layer_score(X, Y, metric, pairing="max", **kw):
    """X: [N, Lx, D], Y: [N, Ly, D] (already prepared).

    pairing="max":  max over all layer pairs (Huh et al.)
    pairing="diag": mean over matched layers i<->i (same architecture only)
    Returns (score, (i, j)) — for "diag", (i, j) = (-1, -1).
    """
    fn = METRICS[metric]
    Xs = [F.normalize(X[:, i], dim=-1) for i in range(X.shape[1])]
    Ys = [F.normalize(Y[:, j], dim=-1) for j in range(Y.shape[1])]
    if metric in ("mutual_knn", "cka"):
        S = layer_score_matrix(Xs, Ys, metric, **kw)
        return score_from_matrix(S, pairing)
    if pairing == "diag":
        assert len(Xs) == len(Ys), "diag pairing needs equal layer counts"
        return sum(fn(x, y, **kw) for x, y in zip(Xs, Ys)) / len(Xs), (-1, -1)
    best, idx = float("-inf"), None
    for i, x in enumerate(Xs):
        for j, y in enumerate(Ys):
            s = fn(x, y, **kw)
            if s > best:
                best, idx = s, (i, j)
    return best, idx


def all_layer_scores(X, Y, metric, **kw):
    """[Lx, Ly] score matrix for prepared X: [N, Lx, D], Y: [N, Ly, D] (mutual_knn / cka only)."""
    Xs = [F.normalize(X[:, i], dim=-1) for i in range(X.shape[1])]
    Ys = [F.normalize(Y[:, j], dim=-1) for j in range(Y.shape[1])]
    return layer_score_matrix(Xs, Ys, metric, **kw)


VECTORIZED = ("mutual_knn", "cka")


def score_from_matrix(S, pairing="max"):
    """(score, (i, j)) from an [Lx, Ly] layer-score matrix; same conventions as best_layer_score."""
    if pairing == "diag":
        assert S.shape[0] == S.shape[1], "diag pairing needs equal layer counts"
        return S.diagonal().mean().item(), (-1, -1)
    i, j = divmod(S.argmax().item(), S.shape[1])
    return S[i, j].item(), (i, j)


def layer_score_matrix(Xs, Ys, metric, topk=10):
    """[Lx, Ly] scores for all layer pairs at once (same values as the per-pair functions).

    Each layer's k-NN mask / centered Gram is computed once, so all pairs reduce to one
    matrix product: mutual_knn = <mask_x, mask_y> / (N k);  biased HSIC(K, L) = <HKH, HLH>.
    """
    def per_layer(Z):
        n = Z.shape[0]
        if metric == "mutual_knn":
            return torch.zeros(n, n, device=Z.device).scatter_(1, _knn(Z, topk), 1.0).flatten()
        H = torch.eye(n, dtype=Z.dtype, device=Z.device) - 1.0 / n
        return (H @ (Z @ Z.T) @ H).flatten()

    A = torch.stack([per_layer(x) for x in Xs])  # [Lx, N*N]
    B = torch.stack([per_layer(y) for y in Ys])  # [Ly, N*N]
    n = Xs[0].shape[0]
    if metric == "mutual_knn":
        return (A @ B.T) / (n * topk)
    hsic = A @ B.T
    na, nb = (A * A).sum(1), (B * B).sum(1)
    return hsic / (torch.sqrt(na[:, None] * nb[None, :]) + 1e-6)


def _knn(X, topk):
    sim = X @ X.T
    sim.fill_diagonal_(-1e8)
    return sim.topk(topk, dim=1).indices


def _hsic_biased(K, L):
    n = K.shape[0]
    H = torch.eye(n, dtype=K.dtype, device=K.device) - 1.0 / n
    return torch.trace(K @ H @ L @ H)


def _hsic_unbiased(K, L):
    m = K.shape[0]
    K, L = K.clone().fill_diagonal_(0), L.clone().fill_diagonal_(0)
    val = (
        (K * L.T).sum()
        + K.sum() * L.sum() / ((m - 1) * (m - 2))
        - 2 * (K @ L).sum() / (m - 2)
    )
    return val / (m * (m - 3))
