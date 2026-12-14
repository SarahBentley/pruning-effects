# Representational alignment (Platonic Representation Hypothesis)

Run everything from this folder: `cd experiments/representational_alignment`.

## Setup

```bash
conda create -n pruning-rep python=3.11 -y && conda activate pruning-rep
pip install -r requirements.txt
```

## Reproduce the figures (from committed results, CPU)

```bash
bash reproduce.sh
```

## Rerun all experiments (Slurm, GPU)

Requires `hf auth login` with access to the gated DINOv3 and `ILSVRC/imagenet-1k` repos, and
[COCO-5k](https://huggingface.co/datasets/nlphuji/mscoco_2014_5k_test_image_text_retrieval) downloaded to
`COCO5K_DIR` in `calib.py`.

```bash
bash reproduce.sh experiments [sbatch args, e.g. -p <partition>]
```
