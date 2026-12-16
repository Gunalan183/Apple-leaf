"""
SCIT Image Generation
Translates healthy apple leaf images into diseased variants using a
trained SCIT checkpoint and style reference images.

Style can come from:
    --disease scab|rust   -> mean style of that disease's real images
    --style-dir PATH      -> mean/random style of images in a directory
    --style-image PATH    -> style of a single reference image
"""

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision import transforms
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))

try:
    from scit.config import *
    from scit.decoder import SCITModel
except ImportError:
    from config import *
    from decoder import SCITModel


IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def get_transform(image_size=IMAGE_SIZE):
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def denormalize(tensor):
    mean = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
    arr = (tensor * std + mean).clamp(0, 1).squeeze(0).cpu().numpy()
    return Image.fromarray((arr.transpose(1, 2, 0) * 255).astype(np.uint8))


def load_model(checkpoint_path, device):
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model = SCITModel().to(device)
    state = ckpt.get('model_state_dict', ckpt)
    model.load_state_dict(state)
    model.eval()
    epoch = ckpt.get('epoch', 'unknown')
    print(f'Loaded checkpoint: {checkpoint_path} (epoch {epoch})')
    return model


@torch.no_grad()
def encode_style_vector(model, image_path, transform, device):
    """Encode a single style reference image to a style vector."""
    img = Image.open(image_path).convert('RGB')
    tensor = transform(img).unsqueeze(0).to(device)
    return model.encode_style(tensor)


@torch.no_grad()
def translate(model, content_path, mask_mode, style_vec, transform, device):
    """Translate one content image with a given style vector."""
    img = Image.open(content_path).convert('RGB')
    content = transform(img).unsqueeze(0).to(device)

    # Mask channel: zeros (model trained with mask dropout) or simple ellipse
    if mask_mode == 'ellipse':
        mask_np = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.float32)
        cv2_mask = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.uint8)
        import cv2
        cv2.ellipse(cv2_mask, (IMAGE_SIZE // 2, IMAGE_SIZE // 2),
                    (IMAGE_SIZE // 3, IMAGE_SIZE // 3), 0, 0, 360, 1, -1)
        mask_np = cv2_mask.astype(np.float32)
        mask = torch.from_numpy(mask_np).unsqueeze(0).unsqueeze(0).to(device)
    else:
        mask = torch.zeros(1, 1, IMAGE_SIZE, IMAGE_SIZE, device=device)

    # Decoder forward with precomputed style vector
    content_latent = model.encode_content(content, mask)
    # style_vec: (1, style_dim) -> need decoder directly
    output = model.decoder(content_latent, style_vec)
    return denormalize(output)


def collect_style_images(args):
    """Resolve style reference images from CLI args."""
    if args.style_image:
        return [Path(args.style_image)]
    if args.style_dir:
        d = Path(args.style_dir)
        files = sorted(d.glob('*.jpg')) + sorted(d.glob('*.png'))
        return files[:args.max_style_images]
    if args.disease:
        d = DISEASE_DIRS.get(args.disease)
        if d and d.exists():
            files = sorted(d.glob('*.jpg'))[:args.max_style_images]
            return files
    return []


def main():
    parser = argparse.ArgumentParser(description='Generate diseased leaves with SCIT')
    parser.add_argument('--checkpoint', type=str, default='')
    parser.add_argument('--input-dir', type=str, required=True,
                        help='Directory of healthy leaf images to translate')
    parser.add_argument('--output-dir', type=str, default=str(GENERATED_DIR))
    parser.add_argument('--disease', choices=['scab', 'rust'], default='',
                        help='Use mean style of this disease class')
    parser.add_argument('--style-dir', type=str, default='',
                        help='Directory of style reference (diseased) images')
    parser.add_argument('--style-image', type=str, default='',
                        help='Single style reference image')
    parser.add_argument('--style-mode', choices=['mean', 'random'], default='mean',
                        help='mean: average style vector; random: per-image random style')
    parser.add_argument('--mask-mode', choices=['zeros', 'ellipse'], default='zeros',
                        help='Mask channel mode (zeros recommended; trained with dropout)')
    parser.add_argument('--num-images', type=int, default=0)
    parser.add_argument('--max-style-images', type=int, default=32,
                        help='Max style reference images to encode')
    parser.add_argument('--grid', action='store_true', help='Save comparison grid')
    args = parser.parse_args()

    # Resolve checkpoint
    checkpoint = Path(args.checkpoint) if args.checkpoint else CHECKPOINT_BEST
    if not checkpoint.exists():
        checkpoint = CHECKPOINT_LATEST
    if not checkpoint.exists():
        print(f'ERROR: No SCIT checkpoint found. Train first: python train_scit.py')
        return

    input_dir = Path(args.input_dir)
    if not input_dir.exists():
        print(f'ERROR: Input directory not found: {input_dir}')
        return

    # Style references
    style_images = collect_style_images(args)
    if not style_images:
        print('ERROR: No style references. Provide --disease, --style-dir, or --style-image')
        return
    print(f'Style references: {len(style_images)} images ({args.style_mode} mode)')

    device = DEVICE
    transform = get_transform()
    model = load_model(checkpoint, device)

    # Encode style vectors
    style_vecs = []
    for p in tqdm(style_images, desc='Encoding styles', leave=False):
        try:
            style_vecs.append(encode_style_vector(model, p, transform, device))
        except Exception as e:
            print(f'\n Failed to encode style {p.name}: {e}')

    if not style_vecs:
        print('ERROR: Could not encode any style references')
        return

    mean_style = torch.stack(style_vecs).mean(dim=0, keepdim=True)  # (1, style_dim)

    # Input images
    images = sorted(input_dir.glob('*.jpg')) + sorted(input_dir.glob('*.png'))
    if args.num_images > 0:
        images = images[:args.num_images]
    if not images:
        print(f'No images found in {input_dir}')
        return

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f'\nTranslating {len(images)} images -> {out_dir}')
    grid_pairs = []
    rng = random.Random(42)

    for p in tqdm(images, desc='Translating'):
        try:
            if args.style_mode == 'random':
                sv = style_vecs[rng.randrange(len(style_vecs))]
            else:
                sv = mean_style
            result = translate(model, p, args.mask_mode, sv, transform, device)
            result.save(out_dir / p.name, quality=95)

            if args.grid and len(grid_pairs) < 16:
                orig = Image.open(p).convert('RGB').resize((IMAGE_SIZE, IMAGE_SIZE))
                grid_pairs.append((p.name, orig, result.copy()))
        except Exception as e:
            print(f'\n Failed on {p.name}: {e}')

    if args.grid and grid_pairs:
        import matplotlib.pyplot as plt
        n = len(grid_pairs)
        fig, axes = plt.subplots(n, 2, figsize=(8, 4 * n))
        if n == 1:
            axes = axes.reshape(1, -1)
        for i, (name, orig, trans) in enumerate(grid_pairs):
            axes[i, 0].imshow(orig); axes[i, 0].set_title(f'{name} (original)'); axes[i, 0].axis('off')
            axes[i, 1].imshow(trans); axes[i, 1].set_title(f'{name} (SCIT)'); axes[i, 1].axis('off')
        plt.tight_layout()
        grid_path = out_dir / 'comparison_scit.png'
        plt.savefig(grid_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f'\nComparison grid saved: {grid_path}')

    print('\nGeneration complete!')


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print('\n\n Interrupted by user')
    except Exception as e:
        print(f'\n\n Failed: {e}')
        import traceback
        traceback.print_exc()
