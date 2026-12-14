"""Model registry, loading, and layerwise feature extraction.

Pooling follows Huh et al. (2024):
  language: mean over non-pad tokens, at every hidden state (embeddings + each block)
  vision:   CLS token at the output of every transformer block
"""
import torch
import torch.nn.functional as F
from transformers import AutoImageProcessor, AutoModel, AutoModelForCausalLM, AutoTokenizer

MODELS = {
    # language (base, not instruction-tuned, matching the original paper's LLMs)
    "qwen3-0.6b": ("language", "Qwen/Qwen3-0.6B-Base"),
    "qwen3-1.7b": ("language", "Qwen/Qwen3-1.7B-Base"),
    "qwen3-4b": ("language", "Qwen/Qwen3-4B-Base"),
    "qwen3-8b": ("language", "Qwen/Qwen3-8B-Base"),
    "qwen3-14b": ("language", "Qwen/Qwen3-14B-Base"),
    # vision (gated on HF: request access on any dinov3 model page first)
    "dinov3-vits16": ("vision", "facebook/dinov3-vits16-pretrain-lvd1689m"),
    "dinov3-vits16plus": ("vision", "facebook/dinov3-vits16plus-pretrain-lvd1689m"),
    "dinov3-vitb16": ("vision", "facebook/dinov3-vitb16-pretrain-lvd1689m"),
    "dinov3-vitl16": ("vision", "facebook/dinov3-vitl16-pretrain-lvd1689m"),
    "dinov3-vith16plus": ("vision", "facebook/dinov3-vith16plus-pretrain-lvd1689m"),
    "dinov3-vit7b16": ("vision", "facebook/dinov3-vit7b16-pretrain-lvd1689m"),
}


def load(name, device, dtype):
    """Returns (model, processor, modality)."""
    modality, hf_id = MODELS[name]
    if modality == "language":
        model = AutoModelForCausalLM.from_pretrained(hf_id, dtype=dtype)
        proc = AutoTokenizer.from_pretrained(hf_id, padding_side="right")
        if proc.pad_token is None:
            proc.pad_token = proc.eos_token
    else:
        model = AutoModel.from_pretrained(hf_id, dtype=dtype)
        proc = AutoImageProcessor.from_pretrained(hf_id)
    return model.to(device).eval(), proc, modality


def model_inputs(proc, modality, batch, device):
    """batch: list of strings (language) or PIL images (vision) -> kwargs for model(**...)."""
    if modality == "language":
        enc = proc(batch, padding="longest", return_tensors="pt")
    else:
        enc = proc(images=[im.convert("RGB") for im in batch], return_tensors="pt")
    return {k: v.to(device) for k, v in enc.items()}


@torch.no_grad()
def features(model, modality, inputs):
    """Returns (feats [B, L, D] float32 on CPU, per-sample LM loss [B] or None)."""
    out = model(**inputs, output_hidden_states=True)
    hs = out.hidden_states
    if modality == "language":
        mask = inputs["attention_mask"].unsqueeze(-1).float()  # [B, T, 1]
        feats = torch.stack([(h.float() * mask).sum(1) / mask.sum(1) for h in hs], dim=1)
        return feats.cpu(), _lm_loss(out.logits, inputs).cpu()
    feats = torch.stack([h[:, 0].float() for h in hs[1:]], dim=1)  # CLS after each block
    return feats.cpu(), None


def _lm_loss(logits, inputs):
    """Mean next-token NLL per sample (looped to avoid a [B, T, vocab] float32 copy)."""
    ids, mask = inputs["input_ids"][:, 1:], inputs["attention_mask"][:, 1:].float()
    nll = torch.stack([
        F.cross_entropy(logits[b, :-1].float(), ids[b], reduction="none") for b in range(ids.shape[0])
    ])
    return (nll * mask).sum(1) / mask.sum(1)
