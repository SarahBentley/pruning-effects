"""Parameter counts per model (meta device, no weights loaded) -> results/param_counts.csv.
total = all parameters except lm_head (lm_head is not used for features); prunable = nn.Linear weights+biases
pruned by prune.py (every nn.Linear except lm_head). Effective size of a pruned model =
total - achieved_sparsity * prunable_weights (achieved_sparsity is over prunable weights)."""
import pandas as pd
import torch.nn as nn
from accelerate import init_empty_weights
from transformers import AutoConfig, AutoModel, AutoModelForCausalLM

from models import MODELS

rows = []
for name, (modality, hf_id) in MODELS.items():
    cfg = AutoConfig.from_pretrained(hf_id)
    with init_empty_weights():
        m = (AutoModelForCausalLM if modality == "language" else AutoModel).from_config(cfg)
    seen, total = set(), 0
    for n, p in m.named_parameters(remove_duplicate=False):
        if "lm_head" in n or id(p) in seen:
            continue
        seen.add(id(p)); total += p.numel()
    prunable = sum(mod.weight.numel() for n, mod in m.named_modules() if isinstance(mod, nn.Linear) and "lm_head" not in n)
    rows.append(dict(model=name, total_params=total, prunable_weights=prunable))
    print(rows[-1])
pd.DataFrame(rows).to_csv("results/param_counts.csv", index=False)
