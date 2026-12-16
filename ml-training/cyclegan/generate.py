"""
CycleGAN Image Generation
Translates images between healthy (A) and diseased (B) domains
using a trained CycleGAN checkpoint.

Directions:
    a2b: healthy -> diseased
    b2a: diseased -> healthy
    both: both directions
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision import transforms
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))

try:
    from cyclegan.config import *
    from cyclegan.generators import create_generator
except ImportError:
    from config import *
    from generators import create_generator


def get_transform(image_size=IMAGE_SIZE):
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
    ])


def denormalize(tensor):
    """[-1,1] tensor -> PIL Image."""
    arr = ((tensor + 1) / 2).clamp(0, 1).squeeze(0).cpu().numpy()
    arr = (arr.transpose(1, 2, 0) * 255).astype(np.uint8)
    return Image.fromarray(arr)


def load_generators(checkpoint_path, device):
    """Load G_A2B and G_B2A from a CycleGAN checkpoint."""
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)

    G_A2B = create_generator(arch='resnet', in_channels=CHANNELS, out_channels=CHANNELS,
                             base_channels=GEN_BASE_CHANNELS,
                             num_residual_blocks=GEN_RESIDUAL_BLOCKS).to(device)
    G_B2A = create_generator(arch='resnet', in_channels=CHANNELS, out_channels=CHANNELS,
                             base_channels=GEN_BASE_CHANNELS,
                             num_residual_blocks=GEN_RESIDUAL_BLOCKS).to(device)

    G_A2B.load_state_dict(ckpt['G_A2B'])
    G_B2A.load_state_dict(ckpt['G_B2A'])
    G_A2B.eval()
    G_B2A.eval()

    epoch = ckpt.get('epoch', 'unknown')
    print(f'Loaded checkpoint: {checkpoint_path} (epoch {epoch})')
    return G_A2B, G_B2A


@torch.no_grad()
def translate_image(generator, image_path, transform, device):
    img = Image.open(image_path).convert('RGB')
    tensor = transform(img).unsqueeze(0).to(device)
    output = generator(tensor)
    return denormalize(output)


def main():
    parser = argparse.ArgumentParser(description='Generate images with trained CycleGAN')
    parser.add_argument('--checkpoint', type=str, default=str(CHECKPOINT_LATEST),
                        help='Path to cyclegan checkpoint (.pth)')
    parser.add_argument('--input-dir', type=str, required=True,
                        help='Directory of images to translate')
    parser.add_argument('--output-dir', type=str, default=str(GENERATED_DIR),
                        help='Output directory for translated images')
    parser.add_argument('--direction', choices=['a2b', 'b2a', 'both'], default='a2b',
                        help='a2b: healthy->diseased, b2a: diseased->healthy')
    parser.add_argument('--num-images', type=int, default=0,
                        help='Max images to translate (0 = all)')
    parser.add_argument('--grid', action='store_true',
                        help='Also save a comparison grid (original | translated)')
    args = parser.parse_args()

    checkpoint = Path(args.checkpoint)
    if not checkpoint.exists():
        print(f'ERROR: Checkpoint not found: {checkpoint}')
        print('Train first: python train_cyclegan.py')
        return

    input_dir = Path(args.input_dir)
    if not input_dir.exists():
        print(f'ERROR: Input directory not found: {input_dir}')
        return

    device = DEVICE
    transform = get_transform()
    G_A2B, G_B2A = load_generators(checkpoint, device)

    images = sorted(input_dir.glob('*.jpg')) + sorted(input_dir.glob('*.png'))
    if args.num_images > 0:
        images = images[:args.num_images]
    if not images:
        print(f'No images found in {input_dir}')
        return

    # Determine output dirs per direction
    out_root = Path(args.output_dir)
    directions = {
        'a2b': ('a2b_diseased', G_A2B),
        'b2a': ('b2a_healthy', G_B2A),
    }
    selected = ['a2b', 'b2a'] if args.direction == 'both' else [args.direction]

    print(f'\nTranslating {len(images)} images from {input_dir}')
    for d in selected:
        print(f'   {d}: -> {out_root / directions[d][0]}')

    grid_pairs = []
    for direction in selected:
        subdir_name, generator = directions[direction]
        out_dir = out_root / subdir_name
        out_dir.mkdir(parents=True, exist_ok=True)

        for p in tqdm(images, desc=direction):
            try:
                result = translate_image(generator, p, transform, device)
                out_path = out_dir / p.name
                result.save(out_path, quality=95)

                if args.grid and len(grid_pairs) < 16:
                    orig = Image.open(p).convert('RGB').resize((IMAGE_SIZE, IMAGE_SIZE))
                    grid_pairs.append((p.name, orig, result.copy()))
            except Exception as e:
                print(f'\n Failed on {p.name}: {e}')

    # Comparison grid
    if args.grid and grid_pairs:
        import matplotlib.pyplot as plt
        n = len(grid_pairs)
        fig, axes = plt.subplots(n, 2, figsize=(8, 4 * n))
        if n == 1:
            axes = axes.reshape(1, -1)
        for i, (name, orig, trans) in enumerate(grid_pairs):
            axes[i, 0].imshow(orig); axes[i, 0].set_title(f'{name} (original)'); axes[i, 0].axis('off')
            axes[i, 1].imshow(trans); axes[i, 1].set_title(f'{name} ({args.direction})'); axes[i, 1].axis('off')
        plt.tight_layout()
        grid_path = out_root / f'comparison_{args.direction}.png'
        out_root.mkdir(parents=True, exist_ok=True)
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
