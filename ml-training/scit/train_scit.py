"""
SCIT Training Script
Trains the Style-Consistent Image Translation model on aligned
(content, target) image pairs produced by the simulation module.

Losses:
    - L1 reconstruction between output and target
    - VGG19 perceptual loss (relu3_3 + relu4_3 feature L1)
    - VGG19 style loss (Gram matrix L2)
    - Total variation smoothness
"""

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))

try:
    from scit.config import *
    from scit.decoder import SCITModel
    from scit.encoder import VGGFeatureExtractor
except ImportError:
    from config import *
    from decoder import SCITModel
    from encoder import VGGFeatureExtractor


IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def get_image_transform(image_size=IMAGE_SIZE, augment=True):
    ops = []
    if augment:
        ops.append(transforms.RandomHorizontalFlip(p=0.5))
    ops += [
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ]
    return transforms.Compose(ops)


def compute_diff_mask(content_img, target_img, threshold=0.08):
    """
    Derive a lesion mask from pixel difference between content and target.
    Used as mask-guidance channel during training (no stored masks needed).
    """
    c = np.asarray(content_img, dtype=np.float32) / 255.0
    t = np.asarray(target_img, dtype=np.float32) / 255.0
    diff = np.abs(c - t).mean(axis=2)
    mask = (diff > threshold).astype(np.float32)
    return mask


class PairedTranslationDataset(Dataset):
    """
    Aligned pairs: content/{name}.jpg <-> target/{name}.jpg
    Returns (content, mask, target) all as tensors.
    """

    def __init__(self, content_dir, target_dir, transform=None, mask_dropout=MASK_DROPOUT,
                 max_pairs=0):
        self.content_dir = Path(content_dir)
        self.target_dir = Path(target_dir)
        self.transform = transform or get_image_transform()
        self.mask_dropout = mask_dropout

        content_files = sorted(self.content_dir.glob('*.jpg')) + sorted(self.content_dir.glob('*.png'))
        target_set = {p.name for p in self.target_dir.glob('*.jpg')} | \
                     {p.name for p in self.target_dir.glob('*.png')}
        self.filenames = [p.name for p in content_files if p.name in target_set]

        if max_pairs > 0:
            self.filenames = self.filenames[:max_pairs]

        if not self.filenames:
            raise FileNotFoundError(
                f'No matched pairs in {content_dir} <-> {target_dir}. '
                'Run simulation_augmentation.py first.'
            )

    def __len__(self):
        return len(self.filenames)

    def __getitem__(self, idx):
        name = self.filenames[idx]
        c_img = Image.open(self.content_dir / name).convert('RGB')
        t_img = Image.open(self.target_dir / name).convert('RGB')

        # Resize both to working size first (diff mask at same resolution)
        c_img = c_img.resize((IMAGE_SIZE, IMAGE_SIZE))
        t_img = t_img.resize((IMAGE_SIZE, IMAGE_SIZE))

        # Derive lesion mask from content/target difference
        mask_np = compute_diff_mask(c_img, t_img)

        # Joint horizontal flip augmentation
        if random.random() < 0.5:
            c_img = c_img.transpose(Image.FLIP_LEFT_RIGHT)
            t_img = t_img.transpose(Image.FLIP_LEFT_RIGHT)
            mask_np = np.fliplr(mask_np).copy()

        content = self.transform(c_img)
        target = self.transform(t_img)
        mask = torch.from_numpy(mask_np).unsqueeze(0)  # (1, H, W)

        # Mask dropout: train model to work without mask guidance too
        if random.random() < self.mask_dropout:
            mask = torch.zeros_like(mask)

        return content, mask, target


# ----------------------------------------------------------------------
# Losses
# ----------------------------------------------------------------------

def gram_matrix(features):
    """Compute Gram matrix for style loss. features: (B, C, H, W)"""
    b, c, h, w = features.shape
    f = features.view(b, c, h * w)
    return torch.bmm(f, f.transpose(1, 2)) / (c * h * w)


def compute_losses(model, vgg, content, mask, target, args):
    """
    Forward pass + all losses.
    Style reference = target image (teacher forcing during training).
    """
    output = model(content, mask, target)  # style_img = target

    # L1 reconstruction
    loss_l1 = F.l1_loss(output, target)

    # VGG perceptual + style losses (both in ImageNet-normalized space)
    with torch.no_grad():
        tgt_f3, tgt_f4 = vgg.forward_multi(target)
    out_f3, out_f4 = vgg.forward_multi(output)

    loss_perceptual = F.l1_loss(out_f4, tgt_f4) + 0.5 * F.l1_loss(out_f3, tgt_f3)

    loss_style = F.mse_loss(gram_matrix(out_f4), gram_matrix(tgt_f4)) + \
                 0.5 * F.mse_loss(gram_matrix(out_f3), gram_matrix(tgt_f3))

    # Total variation smoothness on output
    tv_h = (output[:, :, 1:, :] - output[:, :, :-1, :]).abs().mean()
    tv_w = (output[:, :, :, 1:] - output[:, :, :, :-1]).abs().mean()
    loss_tv = tv_h + tv_w

    total = (args.lambda_l1 * loss_l1 +
             args.lambda_perceptual * loss_perceptual +
             args.lambda_style * loss_style +
             args.lambda_tv * loss_tv)

    losses = {
        'l1': loss_l1.item(),
        'perceptual': loss_perceptual.item(),
        'style': loss_style.item(),
        'tv': loss_tv.item(),
        'total': total.item(),
    }
    return total, losses, output


# ----------------------------------------------------------------------
# Visualization
# ----------------------------------------------------------------------

@torch.no_grad()
def save_sample_grid(model, dataset, device, epoch, num=8):
    """Save content | mask | output | target comparison grid."""
    import matplotlib.pyplot as plt

    mean = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)

    def denorm(t):
        return (t * std + mean).clamp(0, 1).cpu().numpy().transpose(0, 2, 3, 1)

    loader = DataLoader(dataset, batch_size=num, shuffle=False)
    content, mask, target = next(iter(loader))
    content, mask, target = content.to(device), mask.to(device), target.to(device)

    output = model(content, mask, target)

    def denorm_img(t):
        return (t * std + mean).clamp(0, 1).cpu().numpy().transpose(0, 2, 3, 1)

    mask_img = mask.repeat(1, 3, 1, 1).clamp(0, 1).cpu().numpy().transpose(0, 2, 3, 1)

    rows = [
        ('Content', denorm_img(content)), ('Mask', mask_img),
        ('Output', denorm_img(output)), ('Target', denorm_img(target)),
    ]

    fig, axes = plt.subplots(len(rows), num, figsize=(num * 1.5, len(rows) * 1.5))
    for i, (title, imgs) in enumerate(rows):
        for j in range(num):
            axes[i, j].imshow(imgs[j])
            axes[i, j].axis('off')
            if j == 0:
                axes[i, j].set_ylabel(title, fontsize=9, rotation=0, ha='right', va='center')

    plt.tight_layout()
    out = SAMPLES_DIR / f'epoch_{epoch:04d}.png'
    plt.savefig(out, dpi=120, bbox_inches='tight')
    plt.close()
    return out


# ----------------------------------------------------------------------
# Checkpointing
# ----------------------------------------------------------------------

def save_checkpoint(model, epoch, loss, path):
    torch.save({'epoch': epoch, 'loss': loss, 'model_state_dict': model.state_dict()}, path)


def load_checkpoint(model, path, device):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt['model_state_dict'])
    return ckpt.get('epoch', 0), ckpt.get('loss', None)


# ----------------------------------------------------------------------
# Training
# ----------------------------------------------------------------------

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main():
    parser = argparse.ArgumentParser(description='Train SCIT image translation model')
    parser.add_argument('--epochs', type=int, default=NUM_EPOCHS)
    parser.add_argument('--batch-size', type=int, default=BATCH_SIZE)
    parser.add_argument('--lr', type=float, default=LEARNING_RATE)
    parser.add_argument('--pairs-dir', type=str, default=str(PAIRS_DIR))
    parser.add_argument('--lambda-l1', type=float, default=LAMBDA_L1)
    parser.add_argument('--lambda-perceptual', type=float, default=LAMBDA_PERCEPTUAL)
    parser.add_argument('--lambda-style', type=float, default=LAMBDA_STYLE)
    parser.add_argument('--lambda-tv', type=float, default=LAMBDA_TV)
    parser.add_argument('--mask-dropout', type=float, default=MASK_DROPOUT)
    parser.add_argument('--resume', type=str, default='')
    parser.add_argument('--seed', type=int, default=RANDOM_SEED)
    parser.add_argument('--num-workers', type=int, default=0)
    parser.add_argument('--max-pairs', type=int, default=0, help='Limit pairs (0=all)')
    args = parser.parse_args()

    set_seed(args.seed)
    print_config()

    device = DEVICE
    print(f'Using device: {device}')

    pairs_dir = Path(args.pairs_dir)
    content_dir = pairs_dir / 'train' / 'content'
    target_dir = pairs_dir / 'train' / 'target'

    if not content_dir.exists() or not target_dir.exists():
        print(f'ERROR: Pairs directory not found: {pairs_dir}')
        print('Run simulation_augmentation.py first to generate pairs.')
        return

    # Dataset (80/20 split for train/val monitoring)
    print('\nLoading paired dataset...')
    dataset = PairedTranslationDataset(
        content_dir, target_dir,
        transform=get_image_transform(augment=True),
        mask_dropout=args.mask_dropout,
        max_pairs=args.max_pairs,
    )
    print(f'   Pairs: {len(dataset)}')

    n_val = max(1, int(len(dataset) * 0.1))
    n_train = len(dataset) - n_val
    train_set, val_set = torch.utils.data.random_split(
        dataset, [n_train, n_val],
        generator=torch.Generator().manual_seed(args.seed)
    )

    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, drop_last=True)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.num_workers)

    # Model + frozen VGG
    print('\nBuilding SCIT model...')
    model = SCITModel().to(device)
    vgg = VGGFeatureExtractor().to(device).eval()
    for p in vgg.parameters():
        p.requires_grad = False

    params = sum(p.numel() for p in model.parameters())
    print(f'   Parameters: {params:,}')

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=WEIGHT_DECAY,
                                 betas=(BETA1, BETA2))

    # Resume
    start_epoch = 0
    best_loss = float('inf')
    if args.resume and Path(args.resume).exists():
        start_epoch, best_loss = load_checkpoint(model, args.resume, device)
        print(f'   Resumed from epoch {start_epoch}')

    history = {'total': [], 'l1': [], 'perceptual': [], 'style': [], 'tv': [], 'val': []}
    print(f'\nStarting training: {args.epochs} epochs, batch={args.batch_size}')
    print('=' * 70)

    for epoch in range(start_epoch, args.epochs):
        model.train()
        ep = {'total': 0.0, 'l1': 0.0, 'perceptual': 0.0, 'style': 0.0, 'tv': 0.0}
        n_batches = 0
        t0 = time.time()

        pbar = tqdm(train_loader, desc=f'Epoch {epoch + 1}/{args.epochs}',
                    leave=False, ncols=100)
        for content, mask, target in pbar:
            content = content.to(device)
            mask = mask.to(device)
            target = target.to(device)

            optimizer.zero_grad()
            total, losses, _ = compute_losses(model, vgg, content, mask, target, args)
            total.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            for k in ep:
                ep[k] += losses[k] * content.size(0)
            n_batches += content.size(0)
            pbar.set_postfix(loss=f'{losses["total"]:.3f}')

        epoch_time = time.time() - t0
        for k in history:
            if k != 'val':
                history[k].append(ep[k] / max(n_batches, 1))

        # Validation (teacher-forced style = target)
        model.eval()
        val_loss = 0.0
        n_val_samples = 0
        with torch.no_grad():
            for content, mask, target in val_loader:
                content, mask, target = content.to(device), mask.to(device), target.to(device)
                total, _, _ = compute_losses(model, vgg, content, mask, target, args)
                val_loss += total.item() * content.size(0)
                n_val_samples += content.size(0)
        val_loss /= max(n_val_samples, 1)
        history['val'].append(val_loss)

        print(f'Epoch {epoch + 1:3d}/{args.epochs} | '
              f'total={history["total"][-1]:.4f} l1={history["l1"][-1]:.4f} '
              f'perc={history["perceptual"][-1]:.4f} style={history["style"][-1]:.4f} '
              f'tv={history["tv"][-1]:.4f} val={val_loss:.4f} | {epoch_time:.0f}s')

        # Checkpoint
        if (epoch + 1) % SAVE_EVERY == 0 or epoch + 1 == args.epochs:
            save_checkpoint(model, epoch + 1, val_loss, CHECKPOINT_LATEST)
            print(f'   Checkpoint saved: {CHECKPOINT_LATEST.name}')

        if val_loss < best_loss:
            best_loss = val_loss
            save_checkpoint(model, epoch + 1, val_loss, CHECKPOINT_BEST)
            print(f'   New best val loss: {best_loss:.4f}')

        if (epoch + 1) % SAMPLE_EVERY == 0 or epoch + 1 == args.epochs:
            out = save_sample_grid(model, val_set, device, epoch + 1)
            if out:
                print(f'   Samples saved: {out.name}')

        with open(HISTORY_PATH, 'w') as f:
            json.dump(history, f, indent=2)

    print('\n' + '=' * 70)
    print('SCIT TRAINING COMPLETED')
    print('=' * 70)
    print(f'Best checkpoint: {CHECKPOINT_BEST} (val={best_loss:.4f})')
    print(f'Latest checkpoint: {CHECKPOINT_LATEST}')
    print(f'History: {HISTORY_PATH}')
    print(f'Samples: {SAMPLES_DIR}/')
    print('\nNext step: python generate.py to translate images')
    print('=' * 70 + '\n')


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print('\n\n Interrupted by user')
    except Exception as e:
        print(f'\n\n Training failed: {e}')
        import traceback
        traceback.print_exc()
