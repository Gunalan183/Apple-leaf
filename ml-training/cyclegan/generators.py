"""
CycleGAN Generators
ResNet-based generator architecture (9 residual blocks)
Standard CycleGAN generator: downsample -> residual blocks -> upsample
"""

import torch
import torch.nn as nn


def _conv_block(in_ch, out_ch, kernel_size=3, stride=1, padding=1, norm=True, activation=True):
    """Conv + InstanceNorm + ReLU block with reflection padding."""
    layers = [
        nn.ReflectionPad2d(padding),
        nn.Conv2d(in_ch, out_ch, kernel_size, stride=stride, padding=0),
    ]
    if norm:
        layers.append(nn.InstanceNorm2d(out_ch))
    if activation:
        layers.append(nn.ReLU(inplace=True))
    return nn.Sequential(*layers)


class ResidualBlock(nn.Module):
    """Residual block: conv-IN-ReLU-conv-IN + skip connection."""

    def __init__(self, channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.ReflectionPad2d(1),
            nn.Conv2d(channels, channels, 3, padding=0),
            nn.InstanceNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.ReflectionPad2d(1),
            nn.Conv2d(channels, channels, 3, padding=0),
            nn.InstanceNorm2d(channels),
        )

    def forward(self, x):
        return x + self.block(x)


class ResNetGenerator(nn.Module):
    """
    CycleGAN ResNet generator.

    Architecture:
        c7s1-64 -> d128 -> d256 -> R256 x N -> u128 -> u64 -> c7s1-3 (tanh)

    Input/Output: (B, 3, 224, 224) in [-1, 1]
    """

    def __init__(self, in_channels=3, out_channels=3, base_channels=64,
                 num_residual_blocks=9):
        super().__init__()

        # Initial conv: 7x7 stride 1
        self.initial = nn.Sequential(
            nn.ReflectionPad2d(3),
            nn.Conv2d(in_channels, base_channels, 7, padding=0),
            nn.InstanceNorm2d(base_channels),
            nn.ReLU(inplace=True),
        )

        # Downsampling: stride-2 convs
        self.down1 = _conv_block(base_channels, base_channels * 2, kernel_size=3, stride=2, padding=1)
        self.down2 = _conv_block(base_channels * 2, base_channels * 4, kernel_size=3, stride=2, padding=1)

        # Residual blocks
        self.residuals = nn.Sequential(*[
            ResidualBlock(base_channels * 4) for _ in range(num_residual_blocks)
        ])

        # Upsampling: nearest-neighbor resize + conv (avoids checkerboard artifacts)
        self.up1 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='nearest'),
            nn.ReflectionPad2d(1),
            nn.Conv2d(base_channels * 4, base_channels * 2, 3, padding=0),
            nn.InstanceNorm2d(base_channels * 2),
            nn.ReLU(inplace=True),
        )
        self.up2 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='nearest'),
            nn.ReflectionPad2d(1),
            nn.Conv2d(base_channels * 2, base_channels, 3, padding=0),
            nn.InstanceNorm2d(base_channels),
            nn.ReLU(inplace=True),
        )

        # Output conv: 7x7 stride 1 -> tanh
        self.output = nn.Sequential(
            nn.ReflectionPad2d(3),
            nn.Conv2d(base_channels, out_channels, 7, padding=0),
            nn.Tanh(),
        )

    def forward(self, x):
        x = self.initial(x)
        x = self.down1(x)
        x = self.down2(x)
        x = self.residuals(x)
        x = self.up1(x)
        x = self.up2(x)
        return self.output(x)


class UnetGenerator(nn.Module):
    """
    Alternative U-Net generator with skip connections.
    Lighter than ResNet; useful on CPU-constrained setups.
    """

    def __init__(self, in_channels=3, out_channels=3, base_channels=32):
        super().__init__()
        b = base_channels

        def enc_block(cin, cout):
            return nn.Sequential(
                nn.Conv2d(cin, cout, 4, stride=2, padding=1),
                nn.LeakyReLU(0.2, inplace=True),
                nn.Conv2d(cout, cout, 3, padding=1),
                nn.InstanceNorm2d(cout),
                nn.LeakyReLU(0.2, inplace=True),
            )

        def dec_block(cin, cout):
            return nn.Sequential(
                nn.ConvTranspose2d(cin, cout, 4, stride=2, padding=1),
                nn.InstanceNorm2d(cout),
                nn.ReLU(inplace=True),
                nn.Conv2d(cout, cout, 3, padding=1),
                nn.InstanceNorm2d(cout),
                nn.ReLU(inplace=True),
            )

        self.enc1 = enc_block(in_channels, b)
        self.enc2 = enc_block(b, b * 2)
        self.enc3 = enc_block(b * 2, b * 4)
        self.enc4 = enc_block(b * 4, b * 8)

        self.dec3 = dec_block(b * 8, b * 4)
        self.dec2 = dec_block(b * 8, b * 2)
        self.dec1 = dec_block(b * 4, b)
        self.final = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='nearest'),
            nn.ReflectionPad2d(3),
            nn.Conv2d(b, out_channels, 7, padding=0),
            nn.Tanh(),
        )

    def forward(self, x):
        e1 = self.enc1(x)      # 112
        e2 = self.enc2(e1)     # 56
        e3 = self.enc3(e2)     # 28
        e4 = self.enc4(e3)     # 14

        d3 = self.dec3(e4)     # 28
        d3 = torch.cat([d3, e3], dim=1)
        d2 = self.dec2(d3)     # 56
        d2 = torch.cat([d2, e2], dim=1)
        d1 = self.dec1(d2)     # 112
        d1 = torch.cat([d1, e1], dim=1)
        return self.final(d1)


def create_generator(arch='resnet', in_channels=3, out_channels=3, **kwargs):
    """Factory for generator architectures."""
    if arch.lower() == 'resnet':
        return ResNetGenerator(in_channels, out_channels, **kwargs)
    elif arch.lower() == 'unet':
        return UnetGenerator(in_channels, out_channels, **kwargs)
    raise ValueError(f"Unknown generator architecture: {arch}")


if __name__ == '__main__':
    # Forward-pass smoke test
    model = ResNetGenerator()
    x = torch.randn(2, 3, 224, 224)
    y = model(x)
    print(f"ResNetGenerator: {x.shape} -> {y.shape}, params={sum(p.numel() for p in model.parameters()):,}")

    unet = UnetGenerator()
    y2 = unet(x)
    print(f"UnetGenerator:   {x.shape} -> {y2.shape}, params={sum(p.numel() for p in unet.parameters()):,}")
