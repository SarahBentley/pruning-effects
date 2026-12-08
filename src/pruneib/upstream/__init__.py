"""Model code copied unchanged from keyonvafa/inductive-bias-probes (MIT licence, see LICENSE).

Source commit: 75152cc30d3d7dcd37995cba45fe9476a056b1b0
Files: inductivebiasprobes/src/{model,nanogpt,mamba}.py

Keep these files byte-identical to upstream so that checkpoints and probe numbers stay
comparable with the paper. Put project changes in the modules one level up.
"""

from .model import Model, ModelConfig

UPSTREAM_REPO = "https://github.com/keyonvafa/inductive-bias-probes"
UPSTREAM_COMMIT = "75152cc30d3d7dcd37995cba45fe9476a056b1b0"

__all__ = ["Model", "ModelConfig", "UPSTREAM_REPO", "UPSTREAM_COMMIT"]
