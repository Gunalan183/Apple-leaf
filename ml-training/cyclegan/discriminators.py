"""
CycleGAN Discriminators
PatchGAN discriminator architecture (70x70 receptive field)
"""

import torch
import torch.nn as nn


class PatchDiscriminator(nn.Module):
    """
    PatchGAN discriminator.

    Architecture:
        C64-s2 -> C128-s2(IN) -> C256-s2(IN) -> C512-s1(IN) -> C1-s1

    Input: (B, 3, 224, 224) in [-1, 1]
    Output: (B, 1, 30, 30) patch-level real/fake logits
    """

    def __init__(self, in_channels=3, base_channels=64):
        super().__init__()

        def block(cin, cout, stride=2, norm=True):
            layers = [nn.Conv2d(cin, cout, 4, stride=stride, padding=1)]
            if norm:
                layers.append(nn.InstanceNorm2d(cout))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
            return nn.Sequential(*layers)

        b = base_channels
        self.model = nn.Sequential(
            # First layer: no normalization (standard PatchGAN)
            nn.Conv2d(in_channels, b, 4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            block(b, b * 2, stride=2, norm=True),       # 56
            block(b * 2, b * 4, stride=2, norm=True),   # 28
            block(b * 4, b * 8, stride=1, norm=True),   # 28
            nn.ReflectionPad2d(1),
            nn.Conv2d(b * 8, 1, 4, stride=1, padding=0), # -> 25
        )

    def forward(self, x):
        return self.model(x)


def create_discriminator(in_channels=3, base_channels=64):
    """Factory for discriminator."""
    return PatchDiscriminator(in_channels, base_channels)


if __name__ == '__main__':
    model = PatchDiscriminator()
    x = torch.randn(2, 3, 224, 224)
    y = model(x)
    print(f"PatchDiscriminator: {x.shape} -> {y.shape}, params={sum(p.numel() for p in model.parameters()):,}")
