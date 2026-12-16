"""
SCIT Configuration
Style-Consistent Image Translation hyperparameters and paths
"""

from pathlib import Path
import torch

# Directories
BASE_DIR = Path(__file__).resolve().parent.parent
DATASETS_DIR = BASE_DIR / "datasets"
CHECKPOINTS_DIR = BASE_DIR / "checkpoints"
REPORTS_DIR = BASE_DIR / "reports" / "scit"
SAMPLES_DIR = REPORTS_DIR / "samples"

# Create directories
CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)
SAMPLES_DIR.mkdir(parents=True, exist_ok=True)

# Training data: aligned (content, target) pairs from simulation module
# Layout: pairs_dir/train/{content,target}/*.jpg + labels.json
PAIRS_DIR = DATASETS_DIR / "Apple_SimPairs"
PAIRS_TRAIN_CONTENT = PAIRS_DIR / "train" / "content"
PAIRS_TRAIN_TARGET = PAIRS_DIR / "train" / "target"
PAIRS_LABELS = PAIRS_DIR / "train" / "labels.json"

# Fallback: use CycleGAN-generated pairs if simulation pairs missing
FALLBACK_PAIRS_DIR = DATASETS_DIR / "Apple_GAN_Pairs"

# Real diseased images for style references / evaluation
DISEASE_DIRS = {
    'scab': DATASETS_DIR / "Apple_Augmented" / "train" / "scab",
    'rust': DATASETS_DIR / "Apple_Augmented" / "train" / "rust",
}
HEALTHY_DIR = DATASETS_DIR / "Apple_Augmented" / "train" / "healthy"
if not HEALTHY_DIR.exists():
    HEALTHY_DIR = DATASETS_DIR / "Apple" / "train" / "healthy"

# Image settings
IMAGE_SIZE = 224
CONTENT_CHANNELS = 4      # RGB + lesion mask channel
STYLE_CHANNELS = 3        # RGB style reference
OUTPUT_CHANNELS = 3

# Model architecture
CONTENT_BASE_CHANNELS = 64
LATENT_CHANNELS = 512
LATENT_SIZE = 14          # 224 / 16
STYLE_DIM = 512

# Training hyperparameters
BATCH_SIZE = 8
NUM_EPOCHS = 100
LEARNING_RATE = 2e-4
WEIGHT_DECAY = 1e-5
BETA1 = 0.5
BETA2 = 0.999

# Loss weights
LAMBDA_L1 = 10.0          # reconstruction loss
LAMBDA_PERCEPTUAL = 1.0   # VGG content/perceptual loss
LAMBDA_STYLE = 5.0        # VGG Gram-matrix style loss
LAMBDA_TV = 0.01          # total variation smoothness
MASK_DROPOUT = 0.3        # probability of zeroing mask channel (mask-free inference)

# Device
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Checkpointing
CHECKPOINT_BEST = CHECKPOINTS_DIR / "scit_best.pth"
CHECKPOINT_LATEST = CHECKPOINTS_DIR / "scit_latest.pth"
SAVE_EVERY = 5
SAMPLE_EVERY = 5
NUM_SAMPLE_IMAGES = 8

# History
HISTORY_PATH = REPORTS_DIR / "scit_history.json"

# Random seed
RANDOM_SEED = 42

# Generated output
GENERATED_DIR = DATASETS_DIR / "Apple_SCIT" / "train"


def print_config():
    """Print configuration summary"""
    print("=" * 70)
    print("GAN-SIM-GAN: SCIT CONFIGURATION")
    print("=" * 70)
    print(f"\nDevice: {DEVICE}")
    print(f"Image Size: {IMAGE_SIZE}x{IMAGE_SIZE}")
    print(f"\nTraining pairs: {PAIRS_TRAIN_CONTENT} <-> {PAIRS_TRAIN_TARGET}")
    print(f"\nArchitecture:")
    print(f"  Content encoder: {CONTENT_CHANNELS}ch -> {LATENT_CHANNELS}x{LATENT_SIZE}x{LATENT_SIZE}")
    print(f"  Style encoder:   3ch -> {STYLE_DIM}-dim vector (VGG-style CNN)")
    print(f"  Decoder:        latent + style -> {OUTPUT_CHANNELS}ch image")
    print(f"\nLosses:")
    print(f"  L1 reconstruction: {LAMBDA_L1}")
    print(f"  Perceptual (VGG):   {LAMBDA_PERCEPTUAL}")
    print(f"  Style (Gram):       {LAMBDA_STYLE}")
    print(f"  Total variation:    {LAMBDA_TV}")
    print(f"\nHyperparameters:")
    print(f"  Epochs: {NUM_EPOCHS} | Batch: {BATCH_SIZE} | LR: {LEARNING_RATE}")
    print("=" * 70 + "\n")
