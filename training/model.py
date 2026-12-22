import math
import os

from huggingface_hub import hf_hub_download
from safetensors.torch import load_file

from mose3.models.mose3 import MoSE3
from mose3.models.pi3 import Pi3


def load_pi3_weights(source: str):
    """pi3 state dict from a local .safetensors file or a Hugging Face repo id (e.g. yyfz233/Pi3)."""
    path = source if os.path.isfile(source) else hf_hub_download(source, "model.safetensors")
    return load_file(path)


class MoSE3ForTraining(MoSE3):
    """MoSE3 (same modules and keys) whose tracking branch starts as a copy of pretrained pi3; pi3 stays in eval mode."""

    def __init__(self,
                 pi3_weights: str = "yyfz233/Pi3",
                 track_start_layer: int = 10,
                 rigidity_emb_dim: int = 16,
                 grad_ckpt_start_layer: int = -1,
                 track_qk_norm: bool = True):
        # load pi3 first: MoSE3.__init__ copies the tracking branch from it
        base = Pi3(pos_type="rope100", decoder_size="large")
        if pi3_weights:
            base.load_state_dict(load_pi3_weights(pi3_weights))
        super().__init__(track_start_layer=track_start_layer,
                         rigidity_emb_dim=rigidity_emb_dim,
                         track_qk_norm=track_qk_norm,
                         base=base)
        self.grad_ckpt_start_layer = grad_ckpt_start_layer
        self.reinit_track_z()

    def reinit_track_z(self):
        """Constant unit depth: the head's z channel reads asinh(z), so bias = asinh(1)."""
        z0 = 2 * self.track_head.patch_size ** 2
        self.track_head.proj.weight.data[z0:].zero_()
        self.track_head.proj.bias.data[z0:].fill_(math.asinh(1.0))

    def train(self, mode: bool = True):
        """model.train() / model.eval() call this with mode True / False. The frozen pi3 always stays in eval mode."""
        super().train(mode)
        if mode:
            self.base.eval()
        return self
