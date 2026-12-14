"""Tokenize the start of FineWeb-Edu (sample-10BT, shards in order) with the Qwen3 tokenizer, for recover.py.

    python scripts/prepare_fineweb.py [--tokens 100_000_000] [--out data/fineweb_edu_qwen3.u32]

Shards 000_00000, 001_00000, ... are read in order until --tokens is reached, so a longer stream starts with exactly
the same tokens as a shorter one (runs trained on the short stream can --resume on the long one). Documents are read in file order, each followed by the EOS token, and concatenated into one uint32 token stream
(Qwen3's vocabulary, 151,936, does not fit in uint16). Every Qwen3 size uses the same tokenizer (checked), so the pruned
1.7B and the dense 0.6B see exactly the same tokens in the same order.
"""
import argparse
import os

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer

from models import MODELS

p = argparse.ArgumentParser()
p.add_argument("--tokens", type=int, default=100_000_000)
p.add_argument("--max-shards", type=int, default=14, help="sample-10BT has 14 shards")
p.add_argument("--out", default="data/fineweb_edu_qwen3.u32")
args = p.parse_args()

toks = {m: AutoTokenizer.from_pretrained(MODELS[m][1]) for m in ("qwen3-0.6b", "qwen3-1.7b")}
assert toks["qwen3-0.6b"].get_vocab() == toks["qwen3-1.7b"].get_vocab(), "Qwen3 tokenizers differ"
tok = toks["qwen3-0.6b"]
eos = tok.eos_token_id

os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
tmp = args.out + ".tmp"
n, docs = 0, 0
with open(tmp, "wb") as fh:
    for shard in range(args.max_shards):
        path = hf_hub_download("HuggingFaceFW/fineweb-edu", f"sample/10BT/{shard:03d}_00000.parquet", repo_type="dataset")
        pf = pq.ParquetFile(path)
        for rg in range(pf.num_row_groups):
            texts = pf.read_row_group(rg, columns=["text"]).column("text").to_pylist()
            for i in range(0, len(texts), 1000):
                ids = tok(texts[i:i + 1000], add_special_tokens=False).input_ids
                arr = np.fromiter((t for doc in ids for t in (*doc, eos)), dtype=np.uint32)
                arr = arr[:args.tokens - n]
                fh.write(arr.tobytes())
                n += len(arr)
                docs += len(ids)
                if n >= args.tokens:
                    break
            print(f"shard {shard} row group {rg}: {n / 1e6:.1f}M tokens, {docs} docs", flush=True)
            if n >= args.tokens:
                break
        if n >= args.tokens:
            break
assert n == args.tokens, f"only {n} tokens in {args.max_shards} shards"
os.replace(tmp, args.out)
print(f"saved {n} tokens ({docs} docs) -> {args.out}")
