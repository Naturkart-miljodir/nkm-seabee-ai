import torch
import torch.nn as nn
import torch.nn.functional as F
from terratorch.registry import TERRATORCH_DECODER_REGISTRY


@TERRATORCH_DECODER_REGISTRY.register
class MLPDecoder(nn.Module):
    """Two-1x1-conv stack (c → 128 → channels). Adapted from the oil-detection
    MLPDecoder (see 02-decoder-from-olek.md). The factory's SegmentationHead
    adds the final 1x1 conv (channels → num_classes), so the assembled
    {decoder + head} pipeline matches Olek's original three-conv stack.

    NOTE: this class shadows terratorch's built-in identity-style MLPDecoder
    when this module is imported.
    """

    def __init__(self, embed_dim: list[int], channels: int = 32, normalize: bool = False):
        super().__init__()
        c = embed_dim[-1]
        self.normalize = normalize
        self.out_channels = channels
        self.conv1 = nn.Conv2d(c, 128, kernel_size=1)
        self.conv2 = nn.Conv2d(128, channels, kernel_size=1)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(p=0.2)

    def forward(self, x: list[torch.Tensor]) -> torch.Tensor:
        x = x[-1]
        if self.normalize:
            x = F.normalize(x, p=2, dim=1)
        x = self.dropout(self.relu(self.conv1(x)))
        x = self.dropout(self.conv2(x))
        return x
