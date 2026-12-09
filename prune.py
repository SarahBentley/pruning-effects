"""Pruning for this branch: a thin wrapper around the shared library (standardized_pruning.py,
spec in pruning_spec.md), keeping the method names and call signature used by extract.py and
eval_imagenet.py.

Method name -> shared-library method (calibration data is chosen by calib.batches from the name):
  random / magnitude / wanda          -> same
  wanda-c4 / wanda-in                 -> wanda, calibrated on C4 / ImageNet train images
  ch-random / ch-magnitude / ch-wanda -> same (ch-wanda-c4 / ch-wanda-in: ch-wanda on C4 / ImageNet)
  zero    -> every block weight matrix zeroed (any unstructured method at sparsity 1.0)
  ch-zero -> every MLP channel removed: attention-only blocks (any channel method at c = 1.0)
For ch-* methods `sparsity` is c, the fraction of MLP channels removed in every block.

The previous implementation is in git history (prune.py before the switch); differences are
listed in pruning_spec.md ("Changes needed in each branch").
"""
import standardized_pruning as sp

METHODS = ["none", "random", "magnitude", "wanda", "wanda-c4", "wanda-in", "zero",
           "ch-random", "ch-magnitude", "ch-wanda", "ch-wanda-c4", "ch-wanda-in", "ch-zero"]
CALIBRATED = {"wanda", "wanda-c4", "wanda-in", "ch-wanda", "ch-wanda-c4", "ch-wanda-in"}
SPARSITIES = sp.SPARSITIES


def shared_method(method):
    """This branch's method name -> (shared-library method, forced sparsity or None)."""
    if method == "zero":
        return "magnitude", 1.0
    if method == "ch-zero":
        return "ch-magnitude", 1.0
    for suffix in ("-c4", "-in"):
        if method.endswith(suffix) and method.removesuffix(suffix) in ("wanda", "ch-wanda"):
            return method.removesuffix(suffix), None
    return method, None


def prune(model, method, sparsity, calib_batches=None, seed=0):
    """Prune model in place. calib_batches: iterable of kwargs dicts for model(**b) (Wanda methods only)."""
    assert method in METHODS, method
    shared, forced = shared_method(method)
    if forced is not None:
        sparsity = forced
    if shared == "none" or sparsity == 0:
        return
    if method in CALIBRATED:
        assert calib_batches is not None, f"{method} needs calibration data"
    sp.prune(model, shared, sparsity, calib=calib_batches if method in CALIBRATED else None,
             seed=seed, return_masks=False)


def sparsity_report(model):
    """Fraction of exactly-zero weights across the pruned (block) weight matrices."""
    return sp.sparsity_report(model)["block_weight_sparsity"]
