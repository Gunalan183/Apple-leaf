"""
CycleGAN Configuration
Hyperparameters and paths for unpaired image translation training
"""

from pathlib import Path
import torch

# Directories
BASE_DIR = Path(__file__).resolve().parent.parent
DATASETS_DIR = BASE_DIR / "datasets"
CHECKPOINTS_DIR = BASE_DIR / "checkpoints"
REPORTS_DIR = BASE_DIR / "reports" / "cyclegan"
SAMPLES_DIR = REPORTS_DIR / "samples"

# Create directories
CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)
SAMPLES_DIR.mkdir(parents=True, exist_ok=True)

# Domain A: Healthy leaves
# Uses the augmented dataset (originals + Albumentations variants)
DOMAIN_A_DIR = DATASETS_DIR / "Apple_Augmented" / "train" / "healthy"

# Domain B: Diseased leaves (scab + rust combined into one domain)
DISEASE_CLASSES = ['scab', 'rust']
DOMAIN_B_DIRS = [
    DATASETS_DIR / "Apple_Augmented" / "train" / cls for cls in DISEASE_CLASSES
]
DOMAIN_B_DIR = DOMAIN_B_DIRS  # list; dataset flattens all images

# Fallback to original dataset if augmented is missing
if not DOMAIN_A_DIR.exists():
    DOMAIN_A_DIR = DATASETS_DIR / "Apple" / "train" / "healthy"
    DOMAIN_B_DIRS = [
        DATASETS_DIR / "Apple" / "train" / cls for cls in DISEASE_CLASSES
    ]

# Image settings
IMAGE_SIZE = 224
CHANNELS = 3

# Model architecture
GEN_BASE_CHANNELS = 64
GEN_RESIDUAL_BLOCKS = 9
DISC_BASE_CHANNELS = 64

# Training hyperparameters (standard CycleGAN recipe)
BATCH_SIZE = 4
NUM_EPOCHS = 200
LEARNING_RATE = 2e-4
BETA1 = 0.5
BETA2 = 0.999
LR_DECAY_START = 0.5          # fraction of epochs before linear LR decay

# Loss weights
LAMBDA_CYCLE = 10.0           # cycle-consistency loss weight
LAMBDA_IDENTITY = 0.5         # identity loss weight (0 to disable)

# GAN loss type: 'mse' (LSGAN, standard CycleGAN) or 'bce'
GAN_LOSS = 'mse'

# Device
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Checkpointing
CHECKPOINT_LATEST = CHECKPOINTS_DIR / "cyclegan_latest.pth"
CHECKPOINT_PREFIX = "cyclegan_epoch"
SAVE_EVERY = 10               # save checkpoint every N epochs
SAMPLE_EVERY = 10             # save sample grid every N epochs
NUM_SAMPLE_IMAGES = 8         # images per domain in sample grids

# Training history
HISTORY_PATH = REPORTS_DIR / "cyclegan_history.json"

# Random seed
RANDOM_SEED = 42

# Output dataset for generated images
GENERATED_DIR = DATASETS_DIR / "Apple_GAN" / "train"


def print_config():
    """Print configuration summary"""
    print("=" * 70)
    print("GAN-SIM-GAN: CYCLEGAN CONFIGURATION")
    print("=" * 70)
    print(f"\nDevice: {DEVICE}")
    print(f"Image Size: {IMAGE_SIZE}x{IMAGE_SIZE}")
    print(f"\nDomain A (Healthy): {DOMAIN_A_DIR}")
    for d in DOMAIN_B_DIRS:
        print(f"Domain B (Diseased): {d}")
    print(f"\nArchitecture:")
    print(f"  Generator: ResNet, {GEN_RESIDUAL_BLOCKS} residual blocks, base={GEN_BASE_CHANNELS}")
    print(f"  Discriminator: PatchGAN, base={DISC_BASE_CHANNELS}")
    print(f"\nHyperparameters:")
    print(f"  Epochs: {NUM_EPOCHS}")
    print(f"  Batch Size: {BATCH_SIZE}")
    print(f"  Learning Rate: {LEARNING_RATE}")
    print(f"  LR Decay Start: {LR_DECAY_START:.0%} of epochs")
    print(f"  Lambda Cycle: {LAMBDA_CYCLE}")
    print(f"  Lambda Identity: {LAMBDA_IDENTITY}")
    print(f"  GAN Loss: {GAN_LOSS.upper()}")
    print("=" * 70 + "\n")
