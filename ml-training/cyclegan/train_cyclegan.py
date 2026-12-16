"""
CycleGAN Training Script
Trains unpaired image translation between healthy and diseased apple leaves.

Domains:
    A = healthy leaves
    B = diseased leaves (scab + rust combined)

Losses:
    - GAN loss (MSE/LSGAN): D_A, D_B, G_A2B, G_B2A
    - Cycle-consistency loss (L1): G_A2B -> G_B2A -> back to A (and vice versa)
    - Identity loss (L1): preserves color composition when domains overlap
"""

import argparse
import itertools
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))

try:
    from cyclegan.config import *
    from cyclegan.generators import create_generator
    from cyclegan.discriminators import create_discriminator
except ImportError:
    from config import *
    from generators import create_generator
    from discriminators import create_discriminator


# ----------------------------------------------------------------------
# Dataset
# ----------------------------------------------------------------------

def get_transforms(image_size=IMAGE_SIZE, augment=True):
    """Image transforms for CycleGAN: scale to [-1, 1]."""
    ops = []
    if augment:
        ops.append(transforms.RandomHorizontalFlip(p=0.5))
    ops += [
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
    ]
    return transforms.Compose(ops)


class UnpairedDomainDataset(Dataset):
    """
    Dataset for one CycleGAN domain.
    Accepts a single directory or a list of directories (flattened).
    """

    def __init__(self, root_dirs, transform=None):
        if isinstance(root_dirs, (str, Path)):
            root_dirs = [root_dirs]
        self.transform = transform or get_transforms()
        self.image_paths = []
        for d in root_dirs:
            d = Path(d)
            if not d.exists():
                print(f'  WARNING: Domain directory not found: {d}')
                continue
            self.image_paths += sorted(d.glob('*.jpg')) + sorted(d.glob('*.png'))
            self.image_paths += sorted(d.glob('*.jpeg'))

        if not self.image_paths:
            raise FileNotFoundError(f'No images found in: {root_dirs}')

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img = Image.open(self.image_paths[idx]).convert('RGB')
        return self.transform(img)


def cycle_loader(loader):
    """Infinite iterator over a DataLoader (for unpaired domains)."""
    return itertools.cycle(loader)


# ----------------------------------------------------------------------
# Model setup
# ----------------------------------------------------------------------

def init_weights(m):
    """Normal weight init for conv/linear layers (CycleGAN recipe)."""
    classname = m.__class__.__name__
    if classname.find('Conv') != -1 or classname.find('Linear') != -1:
        nn.init.normal_(m.weight.data, 0.0, 0.02)
    elif classname.find('BatchNorm') != -1 or classname.find('InstanceNorm') != -1:
        if hasattr(m, 'weight') and m.weight is not None:
            nn.init.normal_(m.weight.data, 1.0, 0.02)
        if hasattr(m, 'bias') and m.bias is not None:
            nn.init.constant_(m.bias.data, 0.0)


def create_all_models(device):
    G_A2B = ResNetG = create_generator(
        arch='resnet', in_channels=CHANNELS, out_channels=CHANNELS,
        base_channels=GEN_BASE_CHANNELS, num_residual_blocks=GEN_RESIDUAL_BLOCKS
    ).to(device)
    G_B2A = create_generator(
        arch='resnet', in_channels=CHANNELS, out_channels=CHANNELS,
        base_channels=GEN_BASE_CHANNELS, num_residual_blocks=GEN_RESIDUAL_BLOCKS
    ).to(device)
    D_A = create_discriminator(in_channels=CHANNELS, base_channels=DISC_BASE_CHANNELS).to(device)
    D_B = create_discriminator(in_channels=CHANNELS, base_channels=DISC_BASE_CHANNELS).to(device)

    for m in [G_A2B, G_B2A, D_A, D_B]:
        m.apply(init_weights)

    return G_A2B, G_B2A, D_A, D_B


# ----------------------------------------------------------------------
# Losses
# ----------------------------------------------------------------------

def gan_loss_fn(pred, target_is_real, loss_type='mse'):
    """
    GAN loss: MSE (LSGAN) or BCEWithLogits.
    pred: discriminator output
    target_is_real: bool
    """
    target = torch.ones_like(pred) if target_is_real else torch.zeros_like(pred)
    if loss_type == 'mse':
        return nn.functional.mse_loss(pred, target)
    return nn.functional.binary_cross_entropy_with_logits(pred, target)


# ----------------------------------------------------------------------
# Visualization
# ----------------------------------------------------------------------

@torch.no_grad()
def save_sample_grid(G_A2B, G_B2A, loader_a, loader_b, epoch, device, num=8):
    """Save a sample translation grid for visual monitoring."""
    import matplotlib.pyplot as plt

    def denorm(t):
        return ((t + 1) / 2).clamp(0, 1).cpu().numpy().transpose(0, 2, 3, 1)

    it_a = iter(loader_a)
    it_b = iter(loader_b)
    try:
        real_A = next(it_a)[:num].to(device)
        real_B = next(it_b)[:num].to(device)
    except StopIteration:
        return None

    fake_B = G_A2B(real_A)
    fake_A = G_B2A(real_B)
    rec_A = G_B2A(fake_B)
    rec_B = G_A2B(fake_A)

    rows = [
        ('A real (healthy)', real_A), ('A->B fake', fake_B), ('A->B->A rec', rec_A),
        ('B real (diseased)', real_B), ('B->A fake', fake_A), ('B->A->B rec', rec_B),
    ]

    fig, axes = plt.subplots(len(rows), num, figsize=(num * 1.5, len(rows) * 1.5))
    for i, (title, tensor) in enumerate(rows):
        imgs = denorm(tensor)
        for j in range(num):
            axes[i, j].imshow(imgs[j])
            axes[i, j].axis('off')
            if j == 0:
                axes[i, j].set_ylabel(title, fontsize=8, rotation=0, ha='right', va='center')

    plt.tight_layout()
    out = SAMPLES_DIR / f'epoch_{epoch:04d}.png'
    plt.savefig(out, dpi=120, bbox_inches='tight')
    plt.close()
    return out


# ----------------------------------------------------------------------
# Checkpointing
# ----------------------------------------------------------------------

def save_checkpoint(G_A2B, G_B2A, D_A, D_B, epoch, path):
    torch.save({
        'epoch': epoch,
        'G_A2B': G_A2B.state_dict(),
        'G_B2A': G_B2A.state_dict(),
        'D_A': D_A.state_dict(),
        'D_B': D_B.state_dict(),
    }, path)


def load_checkpoint(path, device):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    return ckpt


# ----------------------------------------------------------------------
# Training
# ----------------------------------------------------------------------

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_lr_lambda(epoch, total_epochs):
    """Linear LR decay after LR_DECAY_START fraction of training."""
    decay_start = int(total_epochs * LR_DECAY_START)
    if epoch < decay_start:
        return 1.0
    progress = (epoch - decay_start) / max(1, total_epochs - decay_start)
    return max(0.0, 1.0 - progress)


def main():
    parser = argparse.ArgumentParser(description='Train CycleGAN for healthy<->diseased translation')
    parser.add_argument('--epochs', type=int, default=NUM_EPOCHS)
    parser.add_argument('--batch-size', type=int, default=BATCH_SIZE)
    parser.add_argument('--lr', type=float, default=LEARNING_RATE)
    parser.add_argument('--lambda-cycle', type=float, default=LAMBDA_CYCLE)
    parser.add_argument('--lambda-identity', type=float, default=LAMBDA_IDENTITY)
    parser.add_argument('--gan-loss', choices=['mse', 'bce'], default=GAN_LOSS)
    parser.add_argument('--domain-a', type=str, default=str(DOMAIN_A_DIR))
    parser.add_argument('--domain-b', nargs='+', default=None,
                        help='Diseased class dirs (default: scab rust under train/)')
    parser.add_argument('--dataset-root', type=str, default=str(DATASETS_DIR / 'Apple_Augmented'),
                        help='Dataset root containing train/{healthy,scab,rust}')
    parser.add_argument('--resume', type=str, default='', help='Checkpoint to resume from')
    parser.add_argument('--seed', type=int, default=RANDOM_SEED)
    parser.add_argument('--num-workers', type=int, default=0)
    args = parser.parse_args()

    set_seed(args.seed)
    print_config()

    device = DEVICE
    print(f'Using device: {device}')

    # Resolve domain dirs
    if args.domain_b:
        domain_b_dirs = [Path(d) for d in args.domain_b]
    else:
        root = Path(args.dataset_root)
        domain_b_dirs = [root / 'train' / cls for cls in DISEASE_CLASSES]
    domain_a_dir = Path(args.domain_a)

    # Datasets
    print('\nLoading datasets...')
    train_tf = get_transforms(augment=True)
    ds_a = UnpairedDomainDataset(domain_a_dir, train_tf)
    ds_b = UnpairedDomainDataset(domain_b_dirs, train_tf)
    print(f'   Domain A (healthy): {len(ds_a)} images')
    print(f'   Domain B (diseased): {len(ds_b)} images')

    loader_a = DataLoader(ds_a, batch_size=args.batch_size, shuffle=True,
                          num_workers=args.num_workers, drop_last=True)
    loader_b = DataLoader(ds_b, batch_size=args.batch_size, shuffle=True,
                          num_workers=args.num_workers, drop_last=True)

    # Sample loaders for visualization (no augment)
    sample_tf = get_transforms(augment=False)
    sample_a = DataLoader(UnpairedDomainDataset(domain_a_dir, sample_tf),
                          batch_size=NUM_SAMPLE_IMAGES, shuffle=False)
    sample_b = DataLoader(UnpairedDomainDataset(domain_b_dirs, sample_tf),
                          batch_size=NUM_SAMPLE_IMAGES, shuffle=False)

    # Models
    print('\nBuilding models...')
    G_A2B, G_B2A, D_A, D_B = create_all_models(device)
    print_model_params = sum(p.numel() for m in [G_A2B, G_B2A, D_A, D_B] for p in m.parameters())
    print(f'   Total parameters: {print_model_params:,}')

    # Resume
    start_epoch = 0
    if args.resume and Path(args.resume).exists():
        ckpt = load_checkpoint(args.resume, device)
        G_A2B.load_state_dict(ckpt['G_A2B'])
        G_B2A.load_state_dict(ckpt['G_B2A'])
        D_A.load_state_dict(ckpt['D_A'])
        D_B.load_state_dict(ckpt['D_B'])
        start_epoch = ckpt.get('epoch', 0)
        print(f'   Resumed from epoch {start_epoch}')

    # Optimizers (Adam, betas per CycleGAN recipe)
    opt_G = torch.optim.Adam(
        itertools.chain(G_A2B.parameters(), G_B2A.parameters()),
        lr=args.lr, betas=(BETA1, BETA2)
    )
    opt_D = torch.optim.Adam(
        itertools.chain(D_A.parameters(), D_B.parameters()),
        lr=args.lr, betas=(BETA1, BETA2)
    )

    history = {'G_loss': [], 'D_loss': [], 'cycle': [], 'identity': [], 'lr': []}
    print(f'\nStarting training: {args.epochs} epochs, batch={args.batch_size}')
    print('=' * 70)

    it_a = cycle_loader(loader_a)
    it_b = cycle_loader(loader_b)
    steps_per_epoch = min(len(loader_a), len(loader_b))

    for epoch in range(start_epoch, args.epochs):
        # LR decay
        lr_scale = get_lr_lambda(epoch, args.epochs)
        for pg in opt_G.param_groups:
            pg['lr'] = args.lr * lr_scale
        for pg in opt_D.param_groups:
            pg['lr'] = args.lr * lr_scale

        ep_g = ep_d = ep_cyc = ep_id = 0.0
        t0 = time.time()

        pbar = tqdm(range(steps_per_epoch), desc=f'Epoch {epoch + 1}/{args.epochs}',
                    leave=False, ncols=100)
        for _ in pbar:
            real_A = next(it_a).to(device)
            real_B = next(it_b).to(device)

            # ----- Update Discriminators -----
            for p in list(D_A.parameters()) + list(D_B.parameters()):
                p.requires_grad = True
            opt_D.zero_grad()

            with torch.no_grad():
                fake_B = G_A2B(real_A)
                fake_A = G_B2A(real_B)

            # D_A: real B vs fake A
            loss_D_A = gan_loss_fn(D_A(real_B), True, args.gan_loss) + \
                       gan_loss_fn(D_A(fake_A), False, args.gan_loss)
            # D_B: real B vs fake B
            loss_D_B = gan_loss_fn(D_B(real_B), True, args.gan_loss) + \
                       gan_loss_fn(D_B(fake_B), False, args.gan_loss)
            (loss_D_A + loss_D_B).backward()
            opt_D.step()

            # ----- Update Generators -----
            for p in list(D_A.parameters()) + list(D_B.parameters()):
                p.requires_grad = False
            opt_G.zero_grad()

            # Recompute fakes with grad
            fake_B = G_A2B(real_A)
            fake_A = G_B2A(real_B)
            rec_A = G_B2A(fake_B)
            rec_B = G_A2B(fake_A)

            loss_G_A2B = gan_loss_fn(D_B(fake_B), True, args.gan_loss)
            loss_G_B2A = gan_loss_fn(D_A(fake_A), True, args.gan_loss)
            loss_cycle = nn.functional.l1_loss(rec_A, real_A) + \
                         nn.functional.l1_loss(rec_B, real_B)

            loss_identity = torch.tensor(0.0, device=device)
            if args.lambda_identity > 0:
                idt_A = G_A2B(real_B)
                idt_B = G_B2A(real_A)
                loss_identity = nn.functional.l1_loss(idt_A, real_B) + \
                                nn.functional.l1_loss(idt_B, real_A)

            loss_G = loss_G_A2B + loss_G_B2A + \
                     args.lambda_cycle * loss_cycle + \
                     args.lambda_identity * loss_identity
            loss_G.backward()
            opt_G.step()

            ep_g += loss_G.item()
            ep_d += (loss_D_A.item() + loss_D_B.item())
            ep_cyc += loss_cycle.item()
            ep_id += float(loss_identity.item())

            pbar.set_postfix(G=f'{loss_G.item():.3f}', D=f'{(loss_D_A.item()+loss_D_B.item()):.3f}',
                             cyc=f'{loss_cycle.item():.3f}')

        n = steps_per_epoch
        epoch_time = time.time() - t0
        history['G_loss'].append(ep_g / n)
        history['D_loss'].append(ep_d / n)
        history['cycle'].append(ep_cyc / n)
        history['identity'].append(ep_id / n)
        history['lr'].append(args.lr * lr_scale)

        print(f'Epoch {epoch + 1:3d}/{args.epochs} | '
              f'G={ep_g/n:.4f} D={ep_d/n:.4f} cyc={ep_cyc/n:.4f} '
              f'idt={ep_id/n:.4f} lr={args.lr*lr_scale:.2e} | {epoch_time:.0f}s')

        # Checkpoint + samples
        if (epoch + 1) % SAVE_EVERY == 0 or epoch + 1 == args.epochs:
            save_checkpoint(G_A2B, G_B2A, D_A, D_B, epoch + 1, CHECKPOINT_LATEST)
            ep_path = CHECKPOINTS_DIR / f'{CHECKPOINT_PREFIX}_{epoch + 1:04d}.pth'
            save_checkpoint(G_A2B, G_B2A, D_A, D_B, epoch + 1, ep_path)
            print(f'   Checkpoint saved: {ep_path.name}')

        if (epoch + 1) % SAMPLE_EVERY == 0 or epoch + 1 == args.epochs:
            out = save_sample_grid(G_A2B, G_B2A, sample_a, sample_b, epoch + 1, device)
            if out:
                print(f'   Samples saved: {out.name}')

        # Save history every epoch (crash-safe)
        with open(HISTORY_PATH, 'w') as f:
            json.dump(history, f, indent=2)

    print('\n' + '=' * 70)
    print('CYCLEGAN TRAINING COMPLETED')
    print('=' * 70)
    print(f'Checkpoints: {CHECKPOINTS_DIR}/cyclegan_*.pth')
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
