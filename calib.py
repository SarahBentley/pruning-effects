"""Calibration batches for Wanda (shared by extract.py and eval_imagenet.py).

  wit: 128 captions/images from `wit_4096` that are not in the eval set (`wit_1024`)
  c4:  128 random 2048-token windows from the first C4 train shard, seed 0 (Sun et al.; LLMs only)
  in:  128 random ImageNet-1k train images from the last train shard (00293), seed 0 (ViTs only):
       out-of-sample calibration for vision, the analogue of c4. Disjoint from the ImageNet k-NN eval
       (bank = train shards 0-11, queries = val).
"""
import gzip
import json
import os
import random

from datasets import load_dataset
from huggingface_hub import hf_hub_download

from models import model_inputs


def wit_batches(proc, modality, device, n_eval=1024, n_calib=128, bs=16,
                revision="wit_1024", calib_revision="wit_4096"):
    ds = load_dataset("minhuh/prh", revision=revision, split="train").select(range(n_eval))
    eval_texts = set(r["text"][0] for r in ds)  # keep calibration disjoint from eval
    cds = load_dataset("minhuh/prh", revision=calib_revision, split="train")
    cidx = [i for i, t in enumerate(cds["text"]) if t[0] not in eval_texts][:n_calib]
    get = (lambda r: r["text"][0]) if modality == "language" else (lambda r: r["image"])
    cdata = [get(cds[i]) for i in cidx]
    bs = 1 if modality == "language" else bs  # bs=1 -> no pad tokens in the norms
    return (model_inputs(proc, modality, cdata[i:i + bs], device) for i in range(0, len(cdata), bs))


def c4_batches(tok, device, n_calib=128, seqlen=2048, seed=0):
    shard = hf_hub_download("allenai/c4", "en/c4-train.00000-of-01024.json.gz", repo_type="dataset")
    with gzip.open(shard, "rt") as fh:
        docs = [json.loads(line)["text"] for line in fh]
    rng, windows = random.Random(seed), []
    while len(windows) < n_calib:
        ids = tok(docs[rng.randint(0, len(docs) - 1)], return_tensors="pt").input_ids
        if ids.shape[1] > seqlen:
            i = rng.randint(0, ids.shape[1] - seqlen - 1)
            windows.append(ids[:, i:i + seqlen])
    return ({"input_ids": w.to(device)} for w in windows)


def imagenet_batches(proc, device, n_calib=128, bs=16, seed=0, shard="data/train-00293-of-00294.parquet"):
    import io

    import pyarrow.parquet as pq
    from PIL import Image
    path = hf_hub_download("ILSVRC/imagenet-1k", shard, repo_type="dataset")
    blobs = [d["bytes"] for d in pq.read_table(path, columns=["image"]).column("image").to_pylist()]
    idx = sorted(random.Random(seed).sample(range(len(blobs)), n_calib))
    imgs = [Image.open(io.BytesIO(blobs[i])).convert("RGB") for i in idx]
    return (model_inputs(proc, "vision", imgs[i:i + bs], device) for i in range(0, len(imgs), bs))


def batches(method, proc, modality, device, **kw):
    method = method.removeprefix("ch-")  # channel-pruning variants use the same calibration as unstructured ones
    if method == "wanda":
        return wit_batches(proc, modality, device, **kw)
    if method == "wanda-c4":
        assert modality == "language", "wanda-c4 is for language models"
        return c4_batches(proc, device)
    if method == "wanda-in":
        assert modality == "vision", "wanda-in is for vision models"
        return imagenet_batches(proc, device, bs=kw.get("bs", 16))
    return None


COCO5K_DIR = os.path.expanduser("~/orcd/pool/data/coco5k")  # nlphuji/mscoco_2014_5k_test_image_text_retrieval


def coco5k(root=COCO5K_DIR):
    """COCO Karpathy 5k test split as in Balestriero & LeCun (2026, arXiv 2610.39302; code galilai-group/prh-proof):
    all 5,000 images in CSV order, first raw caption each. Images are returned as paths (opened lazily)."""
    import pandas as pd
    df = pd.read_csv(os.path.join(root, "test_5k_mscoco_2014.csv"))
    img_dir = os.path.join(root, "images_mscoco_2014_5k_test")
    return [{"text": [json.loads(r)[0]], "image": os.path.join(img_dir, f)} for r, f in zip(df.raw, df.filename)]


def eval_set(set_id, n=1024, revision="wit_1024", calib_revision="wit_4096", n_calib=128, seed=0):
    """Rows of the alignment eval set. 0 = `wit_1024` (default, as in Huh et al.).
    1, 2, ... = disjoint n-pair sets drawn from `wit_4096` minus set 0, minus the Wanda calibration
    captions, minus duplicate captions; shuffled with `seed`. Used for eval-set error bars."""
    if set_id == "coco5k":
        return coco5k()
    base = load_dataset("minhuh/prh", revision=revision, split="train").select(range(n))
    if set_id == 0:
        return base
    cds = load_dataset("minhuh/prh", revision=calib_revision, split="train")
    texts = [t[0] for t in cds["text"]]
    used = set(r["text"][0] for r in base)
    used |= {texts[i] for i in [i for i, t in enumerate(texts) if t not in used][:n_calib]}  # == wit_batches' pick
    seen, pool = set(), []
    for i, t in enumerate(texts):
        if t not in used and t not in seen:
            seen.add(t)
            pool.append(i)
    random.Random(seed).shuffle(pool)
    assert len(pool) >= n * set_id, f"only {len(pool)} unused pairs; set {set_id} needs {n * set_id}"
    return cds.select(pool[n * (set_id - 1):n * set_id])
