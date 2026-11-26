"""2D U-Net in the nnU-Net style, for the shapes warm-up.

Layout for depth=3, base=32, with the sizes for a 128x128 input:

    encoder (self.down)                          decoder (self.up + self.merge)
    stage 0: 128², 32 ch   ─────── skip ──────>  128², 32 ch  ─> 1x1 conv ─> logits
    stage 1:  64², 64 ch   ─────── skip ──────>   64², 64 ch
    stage 2:  32², 128 ch  ─────── skip ──────>   32², 128 ch
    stage 3:  16², 256 ch  (bottleneck) ──────────────┘

Conventions taken from nnU-Net:
- every 3x3 conv is followed by InstanceNorm (with a learned scale and shift) and LeakyReLU(0.01);
- going down uses a stride-2 3x3 conv, so the network learns how to summarise;
- going up uses a 2x2 transposed conv with stride 2.
Convs followed directly by a norm have no bias: the norm subtracts the mean, which cancels it.

The output is logits (any real number; > 0 means "blob"), not probabilities. The sigmoid
lives in the loss, where it is computed together with the log for numerical stability.
"""

import torch
from torch import nn


def conv_norm_act(c_in: int, c_out: int, stride: int = 1) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, kernel_size=3, stride=stride, padding=1, bias=False),
        nn.InstanceNorm2d(c_out, affine=True),  # PyTorch's default is affine=False; nnU-Net learns them
        nn.LeakyReLU(0.01, inplace=True),
    )


def stage(c_in: int, c_out: int, stride: int) -> nn.Sequential:
    """Two conv-norm-act layers. With stride 2, the first one also halves the size."""
    return nn.Sequential(conv_norm_act(c_in, c_out, stride), conv_norm_act(c_out, c_out))


class UNet(nn.Module):
    def __init__(self, in_channels: int = 1, out_channels: int = 1, base: int = 32, depth: int = 3):
        super().__init__()
        self.depth = depth
        widths = [base * 2**k for k in range(depth + 1)]  # 32, 64, 128, 256

        self.down = nn.ModuleList(
            [stage(in_channels, widths[0], stride=1)]
            + [stage(widths[k - 1], widths[k], stride=2) for k in range(1, depth + 1)]
        )
        # Listed deepest first, the order the decoder runs in.
        self.up = nn.ModuleList(
            [nn.ConvTranspose2d(widths[k], widths[k - 1], kernel_size=2, stride=2) for k in range(depth, 0, -1)]
        )
        self.merge = nn.ModuleList(  # input is upsampled + skip, so twice the channels
            [stage(2 * widths[k - 1], widths[k - 1], stride=1) for k in range(depth, 0, -1)]
        )
        self.head = nn.Conv2d(widths[0], out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """(B, in_channels, H, W) -> logits (B, out_channels, H, W). H and W must divide by 2**depth."""
        h, w = x.shape[-2:]
        if h % 2**self.depth or w % 2**self.depth:
            raise ValueError(f"height and width must be divisible by {2**self.depth}, got {h}x{w}")

        skips = []
        for block in self.down:
            x = block(x)
            skips.append(x)
        skips.pop()  # the bottleneck's output is x itself, not a skip

        for up, merge in zip(self.up, self.merge):
            x = up(x)                                     # double the size, halve the channels
            x = merge(torch.cat([x, skips.pop()], dim=1))  # stack the matching skip on the channel axis
        return self.head(x)
