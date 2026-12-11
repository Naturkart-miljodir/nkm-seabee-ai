import os

# patch_timm reads this at import time. FlexAttention avoids materializing the
# dense ALiBi mask, which exhausts memory at the configured tile sizes.
# FLEX_ATTENTION_COMPILE_MODE must remain unset/default; max-autotune is unstable.
os.environ.setdefault("USE_FLEX_ATTENTION", "1")

import torch.nn as nn  # noqa: E402
import thor_terratorch_ext  # noqa: F401, E402  — registers THOR backbones
from terratorch.models import EncoderDecoderFactory  # noqa: E402
from terratorch.registry import (  # noqa: E402
    TERRATORCH_DECODER_REGISTRY,
    TERRATORCH_NECK_REGISTRY,
)

import nrseabee.model.decoders  # noqa: F401  — registers decoders with terratorch


class THOR(nn.Module):
    """Frozen THOR encoder with trainable neck, decoder, and segmentation head."""

    def __init__(
        self,
        n_classes,
        *,
        decoder,
        backbone,
        bands,
        ground_cover,
        patch_size,
        merge_method,
        out_indices,
        decoder_channels=(),
        necks=(),
        backbone_pretrained=True,
    ):
        super().__init__()
        assert len(bands) == 5, (
            f"THOR expects 5-channel input; configured bands list has {len(bands)}."
        )
        # Validate decoder and neck names before loading the encoder.
        if decoder not in TERRATORCH_DECODER_REGISTRY:
            available = sorted(TERRATORCH_DECODER_REGISTRY)
            raise ValueError(
                f"decoder={decoder!r} is not registered in "
                f"TERRATORCH_DECODER_REGISTRY. Available decoders: {available}"
            )
        for neck_name in necks:
            if neck_name not in TERRATORCH_NECK_REGISTRY:
                available = sorted(TERRATORCH_NECK_REGISTRY)
                raise ValueError(
                    f"neck={neck_name!r} is not registered in "
                    f"TERRATORCH_NECK_REGISTRY. Available necks: {available}"
                )

        factory_kwargs = {}
        if necks:
            factory_kwargs["necks"] = [{"name": neck_name} for neck_name in necks]
        if decoder_channels:
            factory_kwargs["decoder_channels"] = list(decoder_channels)

        factory = EncoderDecoderFactory()
        self.model = factory.build_model(
            task="segmentation",
            backbone=backbone,
            backbone_pretrained=backbone_pretrained,
            backbone_model_bands=bands,
            backbone_ground_cover=ground_cover,
            backbone_patch_sizes=patch_size,
            backbone_merge_method=merge_method,
            backbone_out_indices=out_indices,
            decoder=decoder,
            num_classes=n_classes,
            **factory_kwargs,
        )
        self.model.freeze_encoder()
        self.model.encoder.eval()

    @property
    def encoder(self):
        return self.model.encoder

    @property
    def decoder(self):
        return self.model.decoder

    def train(self, mode=True):
        # THOR only builds compact ALiBi while its encoder is in eval mode.
        super().train(mode)
        self.model.encoder.eval()
        return self

    def forward(self, x):
        return self.model(x).output
