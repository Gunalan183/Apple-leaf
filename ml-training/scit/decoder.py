"""
SCIT Decoder
Decodes content latent + style vector back into an RGB image.
Includes the full SCITModel wrapper (content + style + decoder).
"""

import torch
import torch.nn as nn

try:
    from .encoder import ContentEncoder, StyleEncoder
except ImportError:
    from encoder import ContentEncoder, StyleEncoder


def _norm_layer(channels):
    return nn.InstanceNorm2d(channels, affine=True)


class SCITDecoder(nn.Module):
    """
    Decoder that fuses content latent with style vector.

    Input:
        content: (B, latent_channels, 14, 14)
        style:   (B, style_dim)

    Fusion: style vector broadcast + concatenated channel-wise with latent,
    then conv fusion -> 3 upsampling stages -> RGB output.

    Output: (B, 3, 224, 224) in ImageNet-normalized space
    """

    def __init__(self, latent_channels=512, style_dim=512, out_channels=3,
                 base_channels=64):
        super().__init__()
        b = base_channels

        # Style projection to match latent channels
        self.style_proj = nn.Sequential(
            nn.Linear(style_dim, latent_channels),
            nn.ReLU(inplace=True),
        )

        # Fusion: concat latent + broadcast style -> conv
        self.fusion = nn.Sequential(
            nn.Conv2d(latent_channels * 2, b * 8, 3, padding=1),
            _norm_layer(b * 8),
            nn.ReLU(inplace=True),
        )

        # Upsampling stages: 14 -> 28 -> 56 -> 112 -> 224
        # We need 4 upsamples (14*16=224)
        def up_block(cin, cout):
            return nn.Sequential(
                nn.Upsample(scale_factor=2, mode='nearest'),
                nn.Conv2d(cin, cout, 3, padding=1),
                _norm_layer(cout),
                nn.ReLU(inplace=True),
                nn.Conv2d(cout, cout, 3, padding=1),
                _norm_layer(cout),
                nn.ReLU(inplace=True),
            )

        self.up1 = up_block(b * 8, b * 4)      # 28
        self.up2 = up_block(b * 4, b * 2)      # 56
        self.up3 = up_block(b * 2, b)          # 112
        self.up4 = up_block(b, b // 2)         # 224

        self.output = nn.Conv2d(b // 2, out_channels, 3, padding=1)

    def forward(self, content, style):
        # Broadcast style vector to spatial dims of content
        style_feat = self.style_proj(style)                      # (B, latent_channels)
        style_map = style_feat.unsqueeze(-1).unsqueeze(-1)       # (B, C, 1, 1)
        style_map = style_map.expand(-1, -1, content.shape[2], content.shape[3])

        x = torch.cat([content, style_map], dim=1)               # (B, 2C, H, W)
        x = self.fusion(x)
        x = self.up1(x)
        x = self.up2(x)
        x = self.up3(x)
        x = self.up4(x)
        return self.output(x)


class SCITModel(nn.Module):
    """
    Full SCIT model: content encoder + style encoder + decoder.

    forward(content_img, mask, style_img) -> translated image
        content_img: (B, 3, H, W) RGB content (healthy leaf)
        mask:        (B, 1, H, W) lesion mask (zeros allowed)
        style_img:   (B, 3, H, W) style reference (diseased leaf)
    """

    def __init__(self, content_channels=4, style_channels=3, out_channels=3,
                 latent_channels=512, style_dim=512, base_channels=64):
        super().__init__()
        self.content_encoder = ContentEncoder(
            in_channels=content_channels,
            base_channels=base_channels,
            latent_channels=latent_channels,
        )
        self.style_encoder = StyleEncoder(
            in_channels=style_channels,
            style_dim=style_dim,
        )
        self.decoder = SCITDecoder(
            latent_channels=latent_channels,
            style_dim=style_dim,
            out_channels=out_channels,
            base_channels=base_channels,
        )

    def forward(self, content_img, mask, style_img):
        x = torch.cat([content_img, mask], dim=1)   # 4ch input
        content = self.content_encoder(x)
        style = self.style_encoder(style_img)
        return self.decoder(content, style)

    def encode_content(self, content_img, mask):
        x = torch.cat([content_img, mask], dim=1)
        return self.content_encoder(x)

    def encode_style(self, style_img):
        return self.style_encoder(style_img)


def create_scit_model(**kwargs):
    """Factory for SCITModel with config defaults."""
    return SCITModel(**kwargs)


if __name__ == '__main__':
    model = SCITModel()
    content = torch.randn(2, 3, 224, 224)
    mask = torch.randn(2, 1, 224, 224)
    style = torch.randn(2, 3, 224, 224)
    out = model(content, mask, style)
    print(f'SCITModel: content{tuple(content.shape)} + mask{tuple(mask.shape)} + style{tuple(style.shape)} -> {tuple(out.shape)}')
    print(f'Params: {sum(p.numel() for p in model.parameters()):,}')
