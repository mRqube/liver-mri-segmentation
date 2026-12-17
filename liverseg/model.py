"""2D U-Net used in the paper (same definition as the training and test notebooks)."""

import torch
import torch.nn as nn
import torch.nn.functional as F


def cb(i: int, o: int) -> nn.Sequential:
    """Two 3x3 convolutions, each followed by GroupNorm(8) and SiLU."""
    return nn.Sequential(
        nn.Conv2d(i, o, 3, padding=1, bias=False),
        nn.GroupNorm(8, o),
        nn.SiLU(),
        nn.Conv2d(o, o, 3, padding=1, bias=False),
        nn.GroupNorm(8, o),
        nn.SiLU(),
    )


class UNet(nn.Module):
    """2D U-Net: 5 levels, channels (32, 64, 128, 256, 256), bilinear upsampling, 1 logit output."""

    def __init__(self, ch: tuple[int, ...] = (32, 64, 128, 256, 256)) -> None:
        super().__init__()
        self.enc = nn.ModuleList([cb(1, ch[0])] + [cb(ch[i], ch[i + 1]) for i in range(4)])
        self.dec = nn.ModuleList([cb(ch[i + 1] + ch[i], ch[i]) for i in range(3, -1, -1)])
        self.out = nn.Conv2d(ch[0], 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """(N, 1, H, W) preprocessed slices -> (N, 1, H, W) liver logits; H and W divisible by 16."""
        skips = []
        for i, e in enumerate(self.enc):
            x = e(x if i == 0 else F.max_pool2d(x, 2))
            skips.append(x)
        x = skips.pop()
        for d in self.dec:
            x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
            x = d(torch.cat([x, skips.pop()], 1))
        return self.out(x)
