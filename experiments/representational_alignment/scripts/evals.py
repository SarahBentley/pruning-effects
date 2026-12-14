"""Task-performance evals that sit next to the alignment scores.

language: WikiText-2 (raw, test split) perplexity and bits-per-byte.
  Protocol follows the Wanda / SparseGPT eval: join the split with "\n\n", tokenize once,
  cut into non-overlapping windows of `seqlen` tokens (remainder dropped), mean NLL over
  all predicted tokens. Bits-per-byte (the x-axis of Huh et al. Fig. 3, who used
  OpenWebText) = total NLL in bits / UTF-8 bytes of the predicted tokens, which makes
  the number comparable across tokenizers.
"""
import math

import torch
import torch.nn.functional as F
from datasets import load_dataset


@torch.no_grad()
def wikitext2(model, tok, device, seqlen=2048):
    text = "\n\n".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")["text"])
    ids = tok(text, return_tensors="pt").input_ids[0]
    n_win = ids.numel() // seqlen
    nll_sum, n_tok, n_bytes = 0.0, 0, 0
    for w in range(n_win):
        x = ids[w * seqlen:(w + 1) * seqlen].to(device)[None]
        logits = model(input_ids=x).logits[0, :-1].float()
        nll_sum += F.cross_entropy(logits, x[0, 1:], reduction="sum").item()
        n_tok += seqlen - 1
        # bytes of the predicted tokens; decoding the window as one string avoids
        # splitting multi-byte characters except possibly at the window edge
        n_bytes += len(tok.decode(x[0, 1:].tolist()).encode("utf-8"))
    return {
        "wikitext_ppl": math.exp(min(nll_sum / n_tok, 700.0)),  # avoid OverflowError for collapsed models
        "wikitext_bpb": nll_sum / math.log(2) / n_bytes,
        "wikitext_tokens": n_tok,
    }
