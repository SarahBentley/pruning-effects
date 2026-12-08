"""One-shot pruning of nn.Linear weights (no fine-tuning).

Pruned layers: every nn.Linear except the LM head. Embeddings, norms and the
ViT patch-embedding conv are left dense. Sparsity is applied per layer.

  random    : uniformly random mask                       (Liu et al. 2022)
  magnitude : smallest |W| within each layer              (Han et al. 2015)
  wanda     : smallest |W| * ||X||_2 within each output row (Sun et al. 2024)
  wanda-c4  : wanda, calibrated on C4 as in Sun et al. (LLMs only; see calib.py)
  wanda-in  : wanda, calibrated on ImageNet train images (ViTs only; the vision analogue of wanda-c4)
  ch-random / ch-magnitude / ch-wanda[-c4|-in] : MLP channel (intermediate-neuron) pruning, structured.
              `sparsity` = c, the fraction of MLP channels removed in every block (uniform). Attention is untouched,
              so block-weight sparsity (sparsity_report) = c * (MLP share of block weights). A removed channel j has
              its gate/up rows (+ up/gate bias) and down column zeroed, which is equivalent to deleting it.
              Channel scores:  random: U(0,1) (seeded);  magnitude: L2 norm of all weights of the channel;
              wanda (Wanda-sp, An et al. 2024): ||X_j||_2 * sum_i |W_down[i, j]|, X_j = input to down_proj;
              calibration as the unstructured variant: WIT (ch-wanda), C4 (ch-wanda-c4), ImageNet (ch-wanda-in).
  ch-zero   : c = 1, every MLP channel removed (all channel scores coincide): attention-only blocks.
  zero      : 100% sparsity (every pruned weight set to 0). Same model for every method at 100%:
              an "embeddings only" baseline (LLM: hidden states = token embeddings; ViT: CLS is constant)

Simplification vs. the Wanda reference code: input-activation norms are
collected in one pass through the *dense* model, rather than layer by layer
through the partially-pruned model.
"""
import torch
import torch.nn as nn

METHODS = ["none", "random", "magnitude", "wanda", "wanda-c4", "wanda-in", "zero",  # wanda-*: same scoring, other calibration
           "ch-random", "ch-magnitude", "ch-wanda", "ch-wanda-c4", "ch-wanda-in", "ch-zero"]  # MLP channel pruning
CALIBRATED = {"wanda", "wanda-c4", "wanda-in", "ch-wanda", "ch-wanda-c4", "ch-wanda-in"}


def prunable_linears(model):
    return {
        n: m for n, m in model.named_modules()
        if isinstance(m, nn.Linear) and "lm_head" not in n
    }


@torch.no_grad()
def prune(model, method, sparsity, calib_batches=None, seed=0):
    """Prune model in place. calib_batches: iterable of kwargs dicts for model(**b) (wanda only)."""
    if method == "none" or sparsity == 0:
        return
    assert method in METHODS, method
    layers = prunable_linears(model)
    if method == "zero":
        for lin in layers.values():
            lin.weight.zero_()
        return
    norms = _input_norms(model, layers, calib_batches) if method in CALIBRATED else None
    gen = torch.Generator().manual_seed(seed)
    if method.startswith("ch-"):
        return _prune_channels(model, method[3:], sparsity, norms, gen)

    for name, lin in layers.items():
        W = lin.weight
        if method == "random":
            score = torch.rand(W.shape, generator=gen).to(W.device)
        elif method == "magnitude":
            score = W.abs().float()
        else:  # wanda
            score = W.abs().float() * norms[name].to(W.device)[None, :]
        W.mul_(_mask(score, sparsity, per_row=method.startswith("wanda")).to(W.dtype))


def mlp_blocks(model):
    """{name: module} for every transformer MLP (has up_proj and down_proj; gate_proj optional)."""
    return {n: m for n, m in model.named_modules() if hasattr(m, "up_proj") and hasattr(m, "down_proj")}


def _prune_channels(model, score_type, c, norms, gen):
    for name, mlp in mlp_blocks(model).items():
        ins = [mlp.up_proj] + ([mlp.gate_proj] if hasattr(mlp, "gate_proj") else [])
        down = mlp.down_proj
        n_ch = down.weight.shape[1]
        if score_type == "zero":
            score = torch.zeros(n_ch, device=down.weight.device)  # c = 1: every channel goes
        elif score_type == "random":
            score = torch.rand(n_ch, generator=gen).to(down.weight.device)
        elif score_type == "magnitude":
            sq = down.weight.float().pow(2).sum(0) + sum(lin.weight.float().pow(2).sum(1) for lin in ins)
            score = sq.sqrt()
        else:  # wanda*: Wanda scores summed over the channel's down_proj column
            score = down.weight.float().abs().sum(0) * norms[f"{name}.down_proj"].to(down.weight.device)
        k = int(n_ch * c)
        if k == 0:
            continue
        drop = score.topk(k, largest=False).indices
        for lin in ins:
            lin.weight[drop] = 0
            if lin.bias is not None:
                lin.bias[drop] = 0
        down.weight[:, drop] = 0


def sparsity_report(model):
    """Fraction of exactly-zero weights across prunable linears."""
    zeros = total = 0
    for lin in prunable_linears(model).values():
        zeros += (lin.weight == 0).sum().item()
        total += lin.weight.numel()
    return zeros / total


def _mask(score, sparsity, per_row):
    mask = torch.ones_like(score, dtype=torch.bool)
    if per_row:
        k = int(score.shape[1] * sparsity)
        if k > 0:
            mask.scatter_(1, score.topk(k, dim=1, largest=False).indices, False)
    else:
        k = int(score.numel() * sparsity)
        if k > 0:
            mask.view(-1)[score.flatten().argsort()[:k]] = False
    return mask


def _input_norms(model, layers, calib_batches):
    assert calib_batches is not None, "wanda needs calibration data"
    sq = {}

    def hook(name):
        def fn(_, inp, __):
            x = inp[0].detach().float()
            s = x.pow(2).sum(dim=tuple(range(x.dim() - 1)))
            sq[name] = sq.get(name, 0) + s
        return fn

    handles = [m.register_forward_hook(hook(n)) for n, m in layers.items()]
    try:
        for b in calib_batches:
            model(**b)
    finally:
        for h in handles:
            h.remove()
    return {n: v.sqrt() for n, v in sq.items()}
