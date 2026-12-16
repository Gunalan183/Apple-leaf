"""
SCIT Encoders
Content encoder (image + mask -> spatial latent) and style encoder
(reference image -> style vector)
"""

import torch
import torch.nn as nn


def _norm_layer(channels):
    return nn.InstanceNorm2d(channels, affine=True)


class ContentEncoder(nn.Module):
    """
    Encodes content image + lesion mask into a spatial latent representation.

    Input:  (B, 4, 224, 224)  [RGB image, mask]
    Output: (B, latent_channels, 14, 14)

    Architecture: 4 downsampling stages (stride-2 convs)
        4ch -> 64 -> 128 -> 256 -> 512  (each stage: 2 conv blocks)
    """

    def __init__(self, in_channels=4, base_channels=64, latent_channels=512):
        super().__init__()
        b = base_channels

        def stage(cin, cout):
            return nn.Sequential(
                # stride-2 downsample
                nn.Conv2d(cin, cout, 4, stride=2, padding=1),
                _norm_layer(cout),
                nn.LeakyReLU(0.2, inplace=True),
                # refine
                nn.Conv2d(cout, cout, 3, padding=1),
                _norm_layer(cout),
                nn.LeakyReLU(0.2, inplace=True),
            )

        self.stage1 = stage(in_channels, b)        # 224 -> 112
        self.stage2 = stage(b, b * 2)              # 112 -> 56
        self.stage3 = stage(b * 2, b * 4)          # 56 -> 28
        self.stage4 = stage(b * 4, b * 8)          # 28 -> 14

        # Project to latent channels if different
        self.proj = nn.Conv2d(b * 8, latent_channels, 1) if b * 8 != latent_channels else nn.Identity()

    def forward(self, x):
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        return self.proj(x)


class StyleEncoder(nn.Module):
    """
    Encodes a style reference image into a style vector.

    Input:  (B, 3, 224, 224) RGB image
    Output: (B, style_dim)

    Architecture: VGG-style CNN with global average pooling + FC head.
    Uses InstanceNorm for style robustness.
    """

    def __init__(self, in_channels=3, base_channels=32, style_dim=512):
        super().__init__()
        b = base_channels

        def block(cin, cout, stride=2):
            return nn.Sequential(
                nn.Conv2d(cin, cout, 4, stride=stride, padding=1),
                _norm_layer(cout),
                nn.ReLU(inplace=True),
            )

        self.features = nn.Sequential(
            block(in_channels, b, stride=2),       # 112
            block(b, b * 2, stride=2),             # 56
            block(b * 2, b * 4, stride=2),         # 28
            block(b * 4, b * 8, stride=2),         # 14
            block(b * 8, b * 16, stride=2),        # 7
        )

        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(b * 16, style_dim),
            nn.ReLU(inplace=True),
            nn.Linear(style_dim, style_dim),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.pool(x).flatten(1)
        return self.fc(x)


class VGGFeatureExtractor(nn.Module):
    """
    Frozen VGG19 feature extractor for perceptual and style losses.
    Returns intermediate feature maps at relu3_3 and relu4_3.
    """

    def __init__(self):
        super().__init__()
        from torchvision import models
        vgg = models.vgg19(weights=models.VGG19_Weights.IMAGENET1K_V1)
        features = vgg.features
        # Cut at relu4_3 (index 30 in vgg.features)
        self.slice1 = nn.Sequential(*features[:19])   # up to relu3_3
        self.slice2 = nn.Sequential(*features[19:30])  # relu3_3 -> relu4_3
        for p in self.parameters():
            p.requires_grad = False

    def forward(self, x):
        """
        Args:
            x: (B, 3, H, W) ImageNet-normalized image
        Returns:
            (relu3_3 features, relu4_3 features)
        """
        h = self.slice1(x)
        h = self.slice2(h)
        return h  # relu4_3 output (deepest)

    def forward_multi(self, x):
        """Return both relu3_3 and relu4_3 features."""
        f3 = self.slice1(x)
        f4 = self.slice2(f3)
        return f3, f4


if __name__ == '__main__':
    ce = ContentEncoder()
    se = StyleEncoder()
    x = torch.randn(2, 4, 224, 224)
    s = torch.randn(2, 3, 224, 224)
    z = ce(x)
    v = se(s)
    print(f'ContentEncoder: {x.shape} -> {z.shape}')
    print(f'StyleEncoder:   {s.shape} -> {v.shape}')
    print(f'Params: content={sum(p.numel() for p in ce.parameters()):,}, style={sum(p.numel() for p in se.parameters()):,}')
