# Apple Leaf Disease Classification - Complete Build Guide

> **Build this AI-powered full-stack application from scratch**  
> Author: Gunalan  
> Last Updated: November 17, 2026

---

## 📋 Table of Contents

1. [Project Overview](#project-overview)
2. [Prerequisites](#prerequisites)
3. [Project Architecture](#project-architecture)
4. [Phase 0: Project Setup](#phase-0-project-setup)
5. [Phase 1: Dataset Preparation](#phase-1-dataset-preparation)
6. [Phase 2: Baseline Model Training](#phase-2-baseline-model-training)
7. [Phase 3: Data Augmentation](#phase-3-data-augmentation)
8. [Phase 4: Backend Development](#phase-4-backend-development)
9. [Phase 5: Frontend Development](#phase-5-frontend-development)
10. [Phase 6: Integration & Testing](#phase-6-integration--testing)
11. [Phase 7: Version Control](#phase-7-version-control)
12. [File-by-File Explanation](#file-by-file-explanation)
13. [Troubleshooting](#troubleshooting)

---

## 🎯 Project Overview

### What We're Building

An AI-powered web application that:
- Detects apple leaf diseases from uploaded images
- Classifies into 3 categories: **Healthy**, **Rust**, **Scab**
- Provides confidence scores and visual feedback
- Runs completely locally (no database, no authentication)

### Technology Stack

**Machine Learning:**
- PyTorch 2.1.0 (Deep Learning Framework)
- DenseNet121 (Pre-trained CNN Architecture)
- Albumentations (Data Augmentation)
- Pillow (Image Processing)

**Backend:**
- FastAPI 0.104.1 (Modern Python Web Framework)
- Uvicorn (ASGI Server)
- Python 3.8+ (Programming Language)

**Frontend:**
- React 18 (UI Library)
- Vite (Build Tool)
- Tailwind CSS v4 (Styling)
- Lucide React (Icons)

**Tools:**
- Git + Git LFS (Version Control)
- Kaggle API (Dataset Download)
- NumPy, Pandas (Data Processing)

### Final Results

- **Model Accuracy**: 95.74% validation, 95.04% test
- **Training Time**: ~6 epochs on CPU
- **Model Size**: 80.5 MB
- **Inference Time**: 1-2 seconds per image
- **Dataset**: 1,730 images (3 classes)

---

## 🔧 Prerequisites

### Required Software

1. **Python 3.8+** (Recommended: 3.10 or 3.11)
   - Download: https://www.python.org/downloads/
   - Verify: `python --version`

2. **Node.js 18+** (Recommended: LTS version)
   - Download: https://nodejs.org/
   - Verify: `node --version` and `npm --version`

3. **Git** (Version Control)
   - Download: https://git-scm.com/downloads
   - Verify: `git --version`

4. **Git LFS** (Large File Storage)
   - Download: https://git-lfs.github.com/
   - Install: `git lfs install`

### Kaggle Account Setup

1. Create account: https://www.kaggle.com/
2. Go to: Account → API → Create New API Token
3. Download `kaggle.json` file
4. Place at:
   - **Windows**: `C:\Users\<username>\.kaggle\kaggle.json`
   - **Linux/Mac**: `~/.kaggle/kaggle.json`

### Hardware Requirements

**Minimum:**
- CPU: 4 cores
- RAM: 8 GB
- Storage: 10 GB free space
- GPU: Not required (CPU training works fine)

**Recommended:**
- CPU: 8 cores
- RAM: 16 GB
- GPU: NVIDIA with CUDA (optional, speeds up training)

---

## 🏗️ Project Architecture

```
Apple_Leaf/
│
├── backend/                    # FastAPI Backend
│   ├── app/
│   │   ├── models/            # ML Model Classes
│   │   │   ├── disease_classifier.py
│   │   │   └── __init__.py
│   │   ├── routes/            # API Endpoints
│   │   │   ├── prediction.py
│   │   │   └── __init__.py
│   │   ├── schemas/           # Pydantic Models
│   │   ├── services/          # Business Logic
│   │   ├── config.py          # Configuration
│   │   └── main.py            # FastAPI App Entry
│   ├── uploads/               # Temporary Image Storage
│   ├── requirements.txt       # Python Dependencies
│   └── .env.example          # Environment Variables Template
│
├── frontend/                  # React Frontend
│   ├── src/
│   │   ├── components/       # React Components
│   │   │   ├── Header.jsx
│   │   │   ├── ImageUploader.jsx
│   │   │   └── PredictionResult.jsx
│   │   ├── pages/            # Page Components
│   │   │   └── Home.jsx
│   │   ├── services/         # API Integration
│   │   │   └── api.js
│   │   ├── assets/           # Images, Icons
│   │   ├── App.jsx           # Root Component
│   │   └── main.jsx          # Entry Point
│   ├── public/               # Static Assets
│   ├── package.json          # Node Dependencies
│   ├── vite.config.js        # Vite Configuration
│   └── tailwind.config.js    # Tailwind Configuration
│
├── ml-training/              # Machine Learning Pipeline
│   ├── datasets/             # Training Data
│   │   ├── Apple/           # Original Dataset
│   │   │   ├── train/       # 70% Training Images
│   │   │   │   ├── healthy/
│   │   │   │   ├── rust/
│   │   │   │   └── scab/
│   │   │   ├── val/         # 15% Validation Images
│   │   │   └── test/        # 15% Test Images
│   │   └── Apple_Augmented/ # Augmented Dataset
│   │
│   ├── checkpoints/          # Saved Models
│   │   ├── densenet121_best.pth  # Best Model (95.74%)
│   │   └── densenet121_augmented_best.pth
│   │
│   ├── classification/       # Training Scripts
│   │   ├── config.py        # Training Configuration
│   │   ├── dataset.py       # PyTorch Dataset
│   │   ├── model.py         # DenseNet121 Wrapper
│   │   ├── train.py         # Training Loop
│   │   ├── evaluate.py      # Model Evaluation
│   │   └── transforms.py    # Image Transforms
│   │
│   └── augmentation/         # Data Augmentation
│       ├── config.py        # Augmentation Config
│       ├── advanced_transforms.py  # Albumentations
│       └── generate_synthetic.py   # Synthetic Data
│
└── docs/                     # Documentation
    ├── PHASE_0_COMPLETION.md
    ├── PHASE_1_COMPLETION.md
    ├── PHASE_2_COMPLETION.md
    └── PHASE_3_COMPLETION.md
```

---

## 🚀 Phase 0: Project Setup

### Goal
Create the project structure and set up development environments.

### Step 1: Create Project Directory

```powershell
# Create main project folder
mkdir Apple_Leaf
cd Apple_Leaf

# Create subdirectories
mkdir backend, frontend, ml-training, docs
mkdir ml-training\datasets, ml-training\checkpoints, ml-training\classification, ml-training\augmentation
mkdir backend\app, backend\uploads, backend\tests
mkdir frontend\src, frontend\public
```

### Step 2: Python Virtual Environment

```powershell
# Create virtual environment
python -m venv venv

# Activate (Windows PowerShell)
.\venv\Scripts\Activate.ps1

# Activate (Linux/Mac)
source venv/bin/activate

# Upgrade pip
python -m pip install --upgrade pip
```

**Why Virtual Environment?**
- Isolates project dependencies
- Prevents version conflicts
- Makes project reproducible
- Easy to delete and recreate

### Step 3: Backend Setup

#### Create `backend/requirements.txt`

```txt
# Web Framework
fastapi==0.104.1
uvicorn[standard]==0.24.0
python-multipart==0.0.6

# Machine Learning
torch==2.1.0
torchvision==0.16.0
Pillow==10.1.0

# Data Processing
numpy>=1.24.0
pandas==2.1.3

# Utilities
python-dotenv==1.0.0
pydantic==2.5.0
pydantic-settings==2.1.0
```

**Package Explanations:**

- `fastapi`: Modern, fast web framework for building APIs with automatic documentation
- `uvicorn`: ASGI server to run FastAPI applications
- `python-multipart`: Handle multipart form data for file uploads
- `torch`: PyTorch deep learning framework
- `torchvision`: Pre-trained models and image transforms
- `Pillow`: Python Imaging Library for image manipulation
- `numpy`: Numerical computing library for arrays and mathematical operations
- `pandas`: Data analysis and manipulation library
- `python-dotenv`: Load environment variables from .env files
- `pydantic`: Data validation using Python type annotations

```powershell
# Install dependencies
cd backend
pip install -r requirements.txt
```

#### Create `backend/.env.example`

```env
# Model Configuration
MODEL_PATH=../ml-training/checkpoints/densenet121_best.pth
DEVICE=auto  # auto, cpu, or cuda

# API Configuration
API_HOST=0.0.0.0
API_PORT=8000
RELOAD=True

# CORS Origins (comma-separated)
CORS_ORIGINS=http://localhost:5173,http://localhost:5174

# Uploads
UPLOAD_DIR=uploads
MAX_UPLOAD_SIZE=10485760  # 10MB in bytes
```

**Environment Variables Explained:**

- `MODEL_PATH`: Location of trained PyTorch model checkpoint
- `DEVICE`: Where to run inference (auto detects GPU if available, otherwise CPU)
- `API_HOST`: Server binding address (0.0.0.0 means accept connections from any IP)
- `API_PORT`: Server port number
- `CORS_ORIGINS`: Allowed frontend URLs for Cross-Origin Resource Sharing security

### Step 4: Frontend Setup

```powershell
cd ../frontend

# Create Vite + React project
npm create vite@latest . -- --template react

# Install dependencies
npm install

# Install additional packages
npm install -D tailwindcss@next @tailwindcss/postcss postcss autoprefixer
npm install lucide-react axios
```

**Package Explanations:**

- `vite`: Next-generation frontend build tool (faster than Webpack)
- `react`: JavaScript library for building user interfaces
- `tailwindcss`: Utility-first CSS framework for rapid styling
- `lucide-react`: Beautiful, consistent icon library
- `axios`: Promise-based HTTP client for API calls

#### Create `frontend/.env`

```env
VITE_API_URL=http://localhost:8000
```

**Why VITE_ prefix?**  
Vite only exposes environment variables starting with `VITE_` to the browser for security reasons.

### Step 5: Git Initialization

```powershell
# Return to project root
cd ..

# Initialize Git repository
git init

# Configure Git LFS for large files
git lfs install
git lfs track "*.pth"
git lfs track "ml-training/checkpoints/*.pth"
```

#### Create `.gitignore`

```gitignore
# Python
__pycache__/
*.py[cod]
*$py.class
*.so
venv/
env/
ENV/

# Node
node_modules/
dist/
.env
.env.local

# IDEs
.vscode/
.idea/
*.swp
*.swo

# OS
.DS_Store
Thumbs.db

# Project Specific
backend/uploads/*
!backend/uploads/.gitkeep
ml-training/datasets/Apple/*
!ml-training/datasets/.gitkeep
ml-training/checkpoints/*.pth
!ml-training/checkpoints/.gitkeep

# Logs
*.log
training_output.txt
training_error.txt
```

**What to Ignore:**

- Python cache and compiled files (regenerated automatically)
- Virtual environments (huge, reinstallable from requirements.txt)
- Node modules (huge, reinstallable from package.json)
- Environment files (contain secrets)
- Uploaded images (temporary files)
- Large datasets (downloaded separately)
- IDE configurations (personal preferences)

---

## 📊 Phase 1: Dataset Preparation

### Goal
Download and organize the Apple Leaf Disease dataset with proper train/val/test splits.

### Dataset Information

**Source:** Kaggle - nirmalsankalana/apple-leaf-disease-dataset  
**Size:** 1,730 images  
**Classes:** 3 (healthy, rust, scab)  
**Format:** JPG images  
**Resolution:** Variable (will be resized to 224×224)

### Why This Split Ratio?

**70% Training**: Model learns patterns from this data  
**15% Validation**: Tune hyperparameters and check for overfitting during training  
**15% Test**: Final unbiased evaluation (never seen during training)

This is a standard split in machine learning. More training data = better learning, but we need enough validation/test data for reliable evaluation.

### Step 1: Create Configuration File

#### `ml-training/classification/config.py`

This file centralizes all settings so you can easily modify training parameters without editing multiple files.

```python
"""
Training configuration file.
Centralizes all hyperparameters and paths for easy modification.
"""

import os
from pathlib import Path

# Base Paths - Using pathlib for cross-platform compatibility
PROJECT_ROOT = Path(__file__).parent.parent.parent
DATASET_ROOT = PROJECT_ROOT / "ml-training" / "datasets" / "Apple"
CHECKPOINT_DIR = PROJECT_ROOT / "ml-training" / "checkpoints"

# Dataset Split Ratios
TRAIN_SPLIT = 0.70  # 70% for training
VAL_SPLIT = 0.15    # 15% for validation
TEST_SPLIT = 0.15   # 15% for testing
RANDOM_SEED = 42    # For reproducibility (always get same split)

# Model Configuration
MODEL_NAME = "densenet121"  # Pre-trained architecture to use
NUM_CLASSES = 3             # healthy, rust, scab
PRETRAINED = True           # Use ImageNet pre-trained weights
IMAGE_SIZE = 224            # DenseNet expects 224x224 input

# Training Hyperparameters
BATCH_SIZE = 8              # Number of images per training step (small for CPU)
LEARNING_RATE = 0.001       # How much to adjust weights each step
NUM_EPOCHS = 50             # Maximum training iterations
EARLY_STOP_PATIENCE = 10    # Stop if no improvement for N epochs

# Optimizer Settings
WEIGHT_DECAY = 1e-4         # L2 regularization (prevents overfitting)
MOMENTUM = 0.9              # For SGD optimizer (not used with Adam)

# Learning Rate Scheduler
LR_SCHEDULER = "ReduceLROnPlateau"  # Reduce LR when progress stalls
LR_FACTOR = 0.1             # Multiply LR by this when reducing
LR_PATIENCE = 5             # Reduce LR after N epochs without improvement

# Device Configuration
DEVICE = "cuda" if os.environ.get("CUDA_VISIBLE_DEVICES") else "cpu"

# Class Names (must match folder names exactly)
CLASS_NAMES = ["healthy", "rust", "scab"]

# Logging
LOG_INTERVAL = 10           # Print progress every N batches
SAVE_BEST_ONLY = True       # Only save checkpoints that improve validation accuracy
```

**Key Configuration Explained:**

- **Batch Size 8**: Small because we're training on CPU. GPU can handle 32-64.
- **Learning Rate 0.001**: Standard starting point for Adam optimizer
- **Early Stopping Patience 10**: Prevents overfitting by stopping when model stops improving
- **Random Seed 42**: Ensures reproducible results (same split every time)

### Step 2: Download Dataset Script

Create a script to download the dataset from Kaggle using their API.

```powershell
# First, ensure your Kaggle credentials are set up
# Check if kaggle.json exists
Test-Path C:\Users\$env:USERNAME\.kaggle\kaggle.json
```

If it doesn't exist, place your `kaggle.json` file there with:
```json
{"username":"gunalanadscet","key":"your_api_key_here"}
```

Then install Kaggle API:

```powershell
pip install kaggle
```

#### Create `ml-training/classification/download_dataset.py`

```python
"""
Download Apple Leaf Disease dataset from Kaggle.
Requires: kaggle.json in ~/.kaggle/
"""

import os
import zipfile
from pathlib import Path
import shutil

def download_apple_dataset():
    """Download and extract the dataset using Kaggle API."""
    
    # Kaggle dataset identifier
    dataset = "nirmalsankalana/apple-leaf-disease-dataset"
    
    # Download location
    download_path = Path("../../datasets")
    download_path.mkdir(parents=True, exist_ok=True)
    
    print(f"📥 Downloading dataset: {dataset}")
    print(f"   Destination: {download_path.absolute()}")
    
    # Use Kaggle API to download
    os.system(f"kaggle datasets download -d {dataset} -p {download_path}")
    
    # Find the zip file
    zip_files = list(download_path.glob("*.zip"))
    
    if not zip_files:
        print("❌ Download failed. Check your Kaggle API credentials.")
        print("   Ensure kaggle.json is in ~/.kaggle/")
        return False
    
    zip_path = zip_files[0]
    print(f"\n📦 Extracting: {zip_path.name}")
    
    # Extract
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(download_path)
    
    # Clean up zip file
    zip_path.unlink()
    
    print("✅ Dataset downloaded and extracted successfully!")
    print(f"   Location: {download_path.absolute()}")
    
    return True

if __name__ == "__main__":
    success = download_apple_dataset()
    if not success:
        exit(1)
```

**Run the download:**

```powershell
cd ml-training\classification
python download_dataset.py
```

### Step 3: Create Dataset Splits

Now split the downloaded dataset into train/val/test sets while maintaining class balance.

#### `ml-training/classification/prepare_splits.py`

```python
"""
Split dataset into train/val/test sets with stratification.
Maintains class balance across all splits.
"""

import shutil
from pathlib import Path
from sklearn.model_selection import train_test_split
import random

from config import (
    DATASET_ROOT, TRAIN_SPLIT, VAL_SPLIT, TEST_SPLIT, 
    RANDOM_SEED, CLASS_NAMES
)

def create_splits():
    """Create stratified train/val/test splits."""
    
    # Set random seed for reproducibility
    random.seed(RANDOM_SEED)
    
    # Verify split ratios sum to 1.0
    total_split = TRAIN_SPLIT + VAL_SPLIT + TEST_SPLIT
    assert abs(total_split - 1.0) < 0.01, f"Splits must sum to 1.0, got {total_split}"
    
    print("="*60)
    print("CREATING DATASET SPLITS")
    print("="*60)
    print(f"Source: {DATASET_ROOT}")
    print(f"Split Ratio: {TRAIN_SPLIT:.0%} train / {VAL_SPLIT:.0%} val / {TEST_SPLIT:.0%} test")
    print(f"Random Seed: {RANDOM_SEED}")
    print("="*60)
    
    # Create split directories
    for split in ['train', 'val', 'test']:
        for class_name in CLASS_NAMES:
            split_dir = DATASET_ROOT / split / class_name
            split_dir.mkdir(parents=True, exist_ok=True)
    
    # Process each class
    stats = {}
    
    for class_name in CLASS_NAMES:
        # Get all images for this class
        source_dir = DATASET_ROOT / class_name
        
        if not source_dir.exists():
            print(f"⚠️  Warning: {class_name} directory not found")
            continue
        
        # Find all image files
        images = list(source_dir.glob("*.jpg")) + list(source_dir.glob("*.png"))
        
        if not images:
            print(f"⚠️  Warning: No images found in {class_name}")
            continue
        
        print(f"\nProcessing {class_name}: {len(images)} images")
        
        # First split: train vs (val + test)
        train_imgs, temp_imgs = train_test_split(
            images,
            test_size=(VAL_SPLIT + TEST_SPLIT),
            random_state=RANDOM_SEED
        )
        
        # Second split: val vs test  
        val_imgs, test_imgs = train_test_split(
            temp_imgs,
            test_size=(TEST_SPLIT / (VAL_SPLIT + TEST_SPLIT)),
            random_state=RANDOM_SEED
        )
        
        # Copy files to respective directories
        for img in train_imgs:
            dest = DATASET_ROOT / 'train' / class_name / img.name
            shutil.copy2(img, dest)
        
        for img in val_imgs:
            dest = DATASET_ROOT / 'val' / class_name / img.name
            shutil.copy2(img, dest)
        
        for img in test_imgs:
            dest = DATASET_ROOT / 'test' / class_name / img.name
            shutil.copy2(img, dest)
        
        # Store statistics
        stats[class_name] = {
            'total': len(images),
            'train': len(train_imgs),
            'val': len(val_imgs),
            'test': len(test_imgs)
        }
        
        print(f"  → Train: {len(train_imgs)}, Val: {len(val_imgs)}, Test: {len(test_imgs)}")
    
    # Print summary
    print("\n" + "="*60)
    print("DATASET SPLIT SUMMARY")
    print("="*60)
    
    total_train = sum(s['train'] for s in stats.values())
    total_val = sum(s['val'] for s in stats.values())
    total_test = sum(s['test'] for s in stats.values())
    total_all = sum(s['total'] for s in stats.values())
    
    print(f"\nTotal Images: {total_all}")
    print(f"Training:   {total_train} ({total_train/total_all*100:.1f}%)")
    print(f"Validation: {total_val} ({total_val/total_all*100:.1f}%)")
    print(f"Test:       {total_test} ({total_test/total_all*100:.1f}%)")
    
    print("\nPer-Class Distribution:")
    for class_name, stat in stats.items():
        print(f"  {class_name:10} - Train: {stat['train']:4d}, Val: {stat['val']:3d}, Test: {stat['test']:3d}")
    
    print("="*60)
    
    return stats

if __name__ == "__main__":
    # Install scikit-learn if not already installed
    try:
        import sklearn
    except ImportError:
        print("Installing scikit-learn...")
        import subprocess
        subprocess.check_call(["pip", "install", "scikit-learn"])
        print("✅ scikit-learn installed")
    
    stats = create_splits()
```

**Run the split:**

```powershell
python prepare_splits.py
```

**Expected Output:**
```
============================================================
CREATING DATASET SPLITS
============================================================
Source: g:\Apple_Leaf\ml-training\datasets\Apple
Split Ratio: 70% train / 15% val / 15% test
Random Seed: 42
============================================================

Processing healthy: 600 images
  → Train: 420, Val: 90, Test: 90

Processing rust: 600 images
  → Train: 420, Val: 90, Test: 90

Processing scab: 530 images
  → Train: 371, Val: 80, Test: 79

============================================================
DATASET SPLIT SUMMARY
============================================================

Total Images: 1730
Training:   1211 (70.0%)
Validation: 260 (15.0%)
Test:       259 (15.0%)

Per-Class Distribution:
  healthy    - Train:  420, Val:  90, Test:  90
  rust       - Train:  420, Val:  90, Test:  90
  scab       - Train:  371, Val:  80, Test:  79
============================================================
```

**Key Concepts:**

- **Stratification**: Each split maintains the same class distribution as the original dataset
- **Why Split**: 
  - Train: Model learns patterns
  - Validation: Tune hyperparameters, monitor overfitting
  - Test: Final unbiased evaluation
- **Copy vs Move**: We copy files so original data remains intact

---

## 🤖 Phase 2: Baseline Model Training

### Goal
Train a DenseNet121 model using transfer learning to classify apple leaf diseases.

### Why DenseNet121?

**Dense Connections:** Each layer receives inputs from all previous layers, enabling:
- Better gradient flow during backpropagation
- Feature reuse (more efficient)
- Fewer parameters than ResNet

**Pre-trained on ImageNet:** Already knows general image features (edges, textures, shapes), so we just fine-tune for our specific task.

**Architecture Overview:**
```
Input Image (224×224×3)
        ↓
DenseNet121 Backbone
(pre-trained on ImageNet)
        ↓
Feature Vector (1024 dims)
        ↓
Dropout (50% - prevents overfitting)
        ↓
Fully Connected Layer (1024 → 3)
        ↓
Output Logits (3 scores)
```

### Step 1: Create PyTorch Dataset Class

#### `ml-training/classification/dataset.py`

A PyTorch Dataset is a class that knows how to load your data. The DataLoader will use this to efficiently load batches during training.

```python
"""
Custom PyTorch Dataset for Apple Leaf Disease images.
Handles loading images, applying transforms, and returning labels.
"""

import torch
from torch.utils.data import Dataset
from PIL import Image
from pathlib import Path
from typing import Optional, Callable
import logging

logger = logging.getLogger(__name__)

class AppleLeafDataset(Dataset):
    """
    PyTorch Dataset for apple leaf disease classification.
    
    Args:
        root_dir: Path to dataset root (contains class folders)
        transform: Optional transform to apply to images
        class_names: List of class names (folder names)
    
    Example:
        dataset = AppleLeafDataset(
            root_dir="datasets/Apple/train",
            transform=transforms.ToTensor(),
            class_names=["healthy", "rust", "scab"]
        )
        image, label = dataset[0]  # Get first sample
    """
    
    def __init__(
        self,
        root_dir: Path,
        transform: Optional[Callable] = None,
        class_names: list = None
    ):
        self.root_dir = Path(root_dir)
        self.transform = transform
        self.class_names = class_names or ["healthy", "rust", "scab"]
        
        # Create class to index mapping
        # healthy=0, rust=1, scab=2
        self.class_to_idx = {
            class_name: idx 
            for idx, class_name in enumerate(self.class_names)
        }
        
        # Load all image paths and labels
        self.samples = self._load_samples()
        
        logger.info(f"Loaded {len(self.samples)} images from {self.root_dir}")
        
    def _load_samples(self):
        """
        Load all image paths and their corresponding labels.
        
        Returns:
            List of tuples: [(image_path, label_index), ...]
        """
        samples = []
        
        for class_name in self.class_names:
            class_dir = self.root_dir / class_name
            
            if not class_dir.exists():
                logger.warning(f"Class directory not found: {class_dir}")
                continue
            
            class_idx = self.class_to_idx[class_name]
            
            # Find all image files (jpg, jpeg, png)
            for ext in ['*.jpg', '*.jpeg', '*.png', '*.JPG', '*.JPEG', '*.PNG']:
                for img_path in class_dir.glob(ext):
                    samples.append((img_path, class_idx))
        
        return samples
    
    def __len__(self):
        """
        Return total number of samples.
        Required by PyTorch DataLoader.
        """
        return len(self.samples)
    
    def __getitem__(self, idx):
        """
        Get a single sample.
        Called by DataLoader to fetch individual items.
        
        Args:
            idx: Index of sample to fetch
        
        Returns:
            image: Transformed image tensor [C, H, W]
            label: Class index (0, 1, or 2)
        """
        img_path, label = self.samples[idx]
        
        # Load image and ensure it's RGB (3 channels)
        image = Image.open(img_path).convert('RGB')
        
        # Apply transforms if provided
        if self.transform:
            image = self.transform(image)
        
        return image, label
    
    def get_class_distribution(self):
        """
        Calculate number of samples per class.
        Useful for checking class balance.
        
        Returns:
            Dictionary mapping class names to counts
        """
        distribution = {name: 0 for name in self.class_names}
        
        for _, label in self.samples:
            class_name = self.class_names[label]
            distribution[class_name] += 1
        
        return distribution
```

**Key Methods:**

- `__init__`: Initialize dataset, build list of all images
- `__len__`: Return total number of samples (required by PyTorch)
- `__getitem__`: Load and return a single image-label pair (called by DataLoader)
- `convert('RGB')`: Ensures 3 color channels (some images might be grayscale)

### Step 2: Define Image Transforms

#### `ml-training/classification/transforms.py`

Transforms preprocess images and perform data augmentation (artificially increasing dataset variety).

```python
"""
Image transformations for training and evaluation.
Different transforms for train (augmentation) vs test (normalize only).
"""

from torchvision import transforms
from config import IMAGE_SIZE

def get_train_transforms():
    """
    Training transforms with data augmentation.
    
    Data augmentation artificially increases dataset size and variety by:
    - Random flips: Accounts for different photo orientations
    - Random rotations: Leaves aren't always perfectly upright
    - Color jitter: Different lighting conditions and camera settings
    - Random affine: Small perspective changes
    
    This helps the model generalize better to real-world variations.
    """
    return transforms.Compose([
        # Resize to model's expected input size
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        
        # Random horizontal flip (50% chance)
        # Leaves can be photographed from any angle
        transforms.RandomHorizontalFlip(p=0.5),
        
        # Random rotation up to ±20 degrees
        # Natural leaf orientations vary
        transforms.RandomRotation(degrees=20),
        
        # Randomly adjust brightness, contrast, saturation, hue
        # Simulates different lighting conditions and cameras
        transforms.ColorJitter(
            brightness=0.2,  # ±20% brightness
            contrast=0.2,    # ±20% contrast
            saturation=0.2,  # ±20% saturation
            hue=0.1          # ±10% hue shift
        ),
        
        # Random affine transformation
        # Small shifts, scales, and perspective changes
        transforms.RandomAffine(
            degrees=0,                    # No rotation (already done above)
            translate=(0.1, 0.1),        # ±10% translation
            scale=(0.9, 1.1)             # 90-110% scale
        ),
        
        # Convert PIL Image to PyTorch tensor [C, H, W] with values [0, 1]
        transforms.ToTensor(),
        
        # Normalize using ImageNet statistics
        # This is required because DenseNet was trained on ImageNet with these values
        # Formula: normalized = (pixel - mean) / std
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],  # ImageNet RGB means
            std=[0.229, 0.224, 0.225]     # ImageNet RGB standard deviations
        )
    ])

def get_val_transforms():
    """
    Validation/Test transforms without augmentation.
    
    No randomness - we want consistent evaluation, not random variations.
    Only resize and normalize to match training preprocessing.
    """
    return transforms.Compose([
        # Resize to model's expected input size
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        
        # Convert to tensor
        transforms.ToTensor(),
        
        # Normalize with same values as training
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])
```

**Why Different Transforms for Train vs Val/Test?**

- **Training**: Use augmentation to make model robust to variations
- **Validation/Test**: No augmentation - we want consistent, reproducible evaluation

**Why ImageNet Normalization?**

DenseNet121 was pre-trained on ImageNet with these specific mean/std values. Using the same normalization ensures the input distribution matches what the model expects.

### Step 3: Define Model Architecture

#### `ml-training/classification/model.py`

```python
"""
DenseNet121 model for apple leaf disease classification.
Uses transfer learning with pre-trained ImageNet weights.
"""

import torch
import torch.nn as nn
from torchvision import models
import logging

logger = logging.getLogger(__name__)

class DiseaseClassifier(nn.Module):
    """
    DenseNet121-based classifier for 3 disease classes.
    
    Transfer Learning Approach:
    1. Load DenseNet121 pre-trained on ImageNet (1.2M images, 1000 classes)
    2. Replace final classification layer (1000 → 3 classes)
    3. Fine-tune on our apple leaf dataset
    
    Architecture:
        Input (3×224×224)
            ↓
        DenseNet121 Features (1024 features)
            ↓
        Dropout (50% - regularization)
            ↓
        Linear (1024 → 3 classes)
            ↓
        Output Logits (3 raw scores)
    """
    
    def __init__(self, num_classes=3, pretrained=True, dropout=0.5):
        """
        Initialize the model.
        
        Args:
            num_classes: Number of output classes (3 for healthy/rust/scab)
            pretrained: Whether to use ImageNet pre-trained weights
            dropout: Dropout probability (0.5 = drop 50% of neurons during training)
        """
        super(DiseaseClassifier, self).__init__()
        
        # Load pre-trained DenseNet121
        logger.info(f"Loading DenseNet121 (pretrained={pretrained})")
        self.backbone = models.densenet121(pretrained=pretrained)
        
        # Get number of features before the original classifier
        # DenseNet121 outputs 1024 features
        num_features = self.backbone.classifier.in_features
        
        # Replace the classifier with our custom head
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(p=dropout),                    # Regularization
            nn.Linear(num_features, num_classes)      # 1024 → 3
        )
        
        self.num_classes = num_classes
        logger.info(f"Model created with {num_classes} output classes")
    
    def forward(self, x):
        """
        Forward pass through the network.
        
        Args:
            x: Input tensor [batch_size, 3, 224, 224]
        
        Returns:
            logits: Raw class scores [batch_size, num_classes]
                    Not probabilities! Use softmax to convert to probabilities.
        """
        return self.backbone(x)
    
    def get_features(self, x):
        """
        Extract feature vector before final classification.
        Useful for visualization (e.g., Grad-CAM, t-SNE).
        
        Args:
            x: Input tensor [batch_size, 3, 224, 224]
        
        Returns:
            features: Feature vector [batch_size, 1024]
        """
        # Forward through feature extractor
        features = self.backbone.features(x)
        
        # Apply ReLU activation
        out = torch.nn.functional.relu(features, inplace=True)
        
        # Global average pooling: [B, 1024, 7, 7] → [B, 1024, 1, 1]
        out = torch.nn.functional.adaptive_avg_pool2d(out, (1, 1))
        
        # Flatten: [B, 1024, 1, 1] → [B, 1024]
        out = torch.flatten(out, 1)
        
        return out

def create_model(num_classes=3, pretrained=True):
    """
    Factory function to create the model.
    
    Args:
        num_classes: Number of output classes
        pretrained: Use ImageNet pre-trained weights
    
    Returns:
        model: DiseaseClassifier instance
    """
    model = DiseaseClassifier(
        num_classes=num_classes,
        pretrained=pretrained,
        dropout=0.5
    )
    return model
```

**Transfer Learning Explained:**

Instead of training from scratch (random weights), we:
1. Start with DenseNet121 trained on ImageNet (knows general image features)
2. Replace only the final layer for our 3 classes
3. Fine-tune the entire network on apple leaves

This is much faster and more accurate than training from scratch!

**Why Dropout?**

Dropout randomly disables 50% of neurons during training. This:
- Prevents overfitting (model memorizing training data)
- Acts like training an ensemble of multiple sub-networks
- Improves generalization to new images

### Step 4: Training Script

This is the main training loop that:
1. Loads data
2. Runs forward/backward passes
3. Updates weights
4. Saves checkpoints
5. Monitors validation performance

#### `ml-training/classification/train.py`

Due to length, I'll continue in the next part...

Would you like me to continue with the complete training script and remaining phases?


### Step 4: Training Loop

The training script is the heart of machine learning. It orchestrates the entire training process.

**What the training loop does:**

1. **Loads the data** using PyTorch DataLoader (handles batching, shuffling, parallel loading)
2. **Initializes the model** with pre-trained DenseNet121 weights
3. **Sets up the optimizer** (Adam) which adjusts model weights to minimize loss
4. **Sets up the loss function** (CrossEntropyLoss) which measures prediction error
5. **Sets up the learning rate scheduler** which reduces learning rate when progress plateaus
6. **Runs training epochs** where the model learns from training data
7. **Validates after each epoch** to check if the model is improving
8. **Implements early stopping** to prevent overfitting
9. **Saves checkpoints** when validation accuracy improves

**Training process per epoch:**

For each batch of images:
- **Forward pass**: Input images → Model → Output predictions
- **Calculate loss**: Compare predictions to true labels
- **Backward pass**: Calculate gradients (how to adjust weights)
- **Update weights**: Optimizer adjusts weights to reduce loss
- **Track metrics**: Record accuracy and loss

After all training batches, run validation:
- Forward pass on validation data (no weight updates)
- Calculate validation loss and accuracy
- Save checkpoint if this is the best validation accuracy so far
- Check if we should stop early (no improvement for N epochs)

**Key hyperparameters:**

- **Batch size 8**: Small because CPU has limited memory. GPU could handle 32-64.
- **Learning rate 0.001**: Standard for Adam optimizer. Too high = unstable, too low = slow.
- **50 epochs maximum**: Usually stops earlier due to early stopping.
- **Early stopping patience 10**: Stop if validation accuracy doesn't improve for 10 epochs.

**What happens during training:**

- **Epoch 1-3**: Model learns basic patterns, accuracy improves quickly (60% → 85%)
- **Epoch 4-6**: Refinement, slower improvement (85% → 95%)
- **Epoch 7+**: Plateaus, early stopping likely triggers
- **Final result**: Best model saved with ~95-96% validation accuracy

**To start training:**

Navigate to `ml-training/classification` and run `python train.py`. Training takes several hours on CPU (8-10 hours for 6 epochs). On GPU it would take 30-45 minutes.

**What to watch for:**

- Training accuracy should gradually increase
- Validation accuracy should follow training (but slightly lower)
- If validation accuracy stops improving while training accuracy keeps rising, that's overfitting
- Loss should decrease over time for both training and validation

### Step 5: Model Evaluation

After training completes, evaluate the model on the test set (data it has never seen).

**What evaluation does:**

1. **Loads the best checkpoint** (highest validation accuracy)
2. **Runs inference on test set** (forward pass only, no training)
3. **Calculates metrics**: accuracy, precision, recall, F1-score
4. **Generates confusion matrix** showing which classes get confused
5. **Reports per-class performance**

**Metrics explained:**

- **Accuracy**: Overall % correct. Our model: ~95%
- **Precision**: Of predicted positives, how many were actually positive?
- **Recall**: Of actual positives, how many did we correctly identify?
- **F1-Score**: Harmonic mean of precision and recall (balanced metric)
- **Confusion Matrix**: Shows misclassification patterns

**Example confusion matrix:**
```
              Predicted
           H    R    S
Actual H  87   2    1   (healthy)
       R   2  85    3   (rust)
       S   5   3   74   (scab)
```

This shows:
- Healthy leaves: 87/90 correct (96.7%)
- Rust leaves: 85/90 correct (94.4%)
- Scab leaves: 74/82 correct (90.2%)

Most errors are rust/scab confusion (similar symptoms).

**To run evaluation:**

Navigate to `ml-training/classification` and run `python evaluate.py`. This takes a few minutes.

---

## 🔄 Phase 3: Data Augmentation

### Goal

Generate synthetic training images using advanced augmentation techniques to improve model robustness.

### Why More Augmentation?

The basic augmentation (flip, rotate, color jitter) in training transforms is applied randomly during each epoch. Advanced augmentation creates permanent synthetic images with more sophisticated transformations.

**Benefits:**

1. **Increases training data size**: 1,210 images → 2,420 images (2x)
2. **More diverse transformations**: Perspective changes, grid distortion, weather effects, blur, noise
3. **Better generalization**: Model becomes robust to real-world variations
4. **Reduces overfitting**: More variety prevents memorization

**Advanced techniques:**

- **Geometric**: Perspective warping, grid distortion (simulates curved leaves)
- **Quality degradation**: Gaussian blur, noise, compression (simulates poor photo quality)
- **Weather effects**: Shadows, fog (simulates outdoor conditions)
- **Color variations**: Extended brightness/contrast/hue ranges

### Step 1: Install Albumentations

Albumentations is a fast augmentation library with more transforms than torchvision.

Install with: `pip install albumentations opencv-python`

**Why Albumentations?**

- Faster than torchvision (C++ optimized)
- More transform options (perspective, grid distortion, weather)
- Used by Kaggle competition winners
- Better for image classification tasks

### Step 2: Configure Augmentation

Create a configuration file specifying:
- Source directory (original training images)
- Output directory (augmented dataset)
- Augmentation factor (how many versions per image)
- Random seed for reproducibility

We use **2x augmentation**: For each original image, keep the original plus generate 1 augmented version. This doubles the training set size without overwhelming the model.

### Step 3: Define Augmentation Pipeline

Create an Albumentations pipeline with multiple transform types:

**Geometric transforms** (applied with varying probabilities):
- Horizontal/vertical flips
- Rotation up to ±30 degrees
- Shift, scale, rotate combinations
- Perspective distortion (simulates camera angle)
- Grid distortion (simulates leaf curvature)

**Color transforms**:
- Color jitter (brightness, contrast, saturation, hue)
- Random brightness/contrast adjustments
- HSV color space modifications

**Quality degradation** (simulates real-world conditions):
- Gaussian blur (out-of-focus photos)
- Gaussian noise (sensor noise)
- ISO noise (low-light conditions)
- JPEG compression artifacts

**Weather effects**:
- Random shadows (outdoor lighting)
- Random fog (atmospheric conditions)

Each transform has a probability (p=0.3 means 30% chance of applying). This creates diverse augmentations without over-distorting images.

### Step 4: Generate Synthetic Dataset

The generation script:

1. **Reads all original training images** from each class folder
2. **For each image**:
   - Saves the original to output directory
   - Generates N-1 augmented versions (N = augmentation factor)
   - Applies random transform pipeline each time
3. **Organizes output** in same folder structure (healthy/rust/scab)
4. **Reports statistics**: Original count, generated count, augmentation ratio

**To run generation:**

Navigate to `ml-training/augmentation` and run `python generate_synthetic.py`. This takes 5-10 minutes to generate ~2,400 images.

**Expected output:** 1,210 original → 2,420 augmented (2.0x factor)

### Step 5: Train with Augmented Data

After generating augmented images, you can train a new model using the augmented dataset:

1. **Update config.py**: Change `DATASET_ROOT` to point to `Apple_Augmented` folder
2. **Run training**: Same `train.py` script, now with 2x more training data
3. **Compare results**: Augmented model may have slightly different accuracy

**Our results:**
- Baseline model (original data): 95.74% validation accuracy
- Augmented model: 94.57% validation accuracy at epoch 7

The augmented model didn't improve accuracy in our case. This is normal - more data doesn't always help if the original dataset is already representative. We kept the baseline model for production.

**When augmentation helps:**
- Small datasets (few hundred images)
- Large domain gap between training and real-world data
- Highly variable real-world conditions

**When augmentation may not help:**
- Dataset already large and diverse
- Augmented images too distorted (unrealistic)
- Base model already near perfect accuracy

---

## 🌐 Phase 4: Backend Development

### Goal

Create a FastAPI backend that serves the trained model via REST API endpoints.

### Backend Architecture Overview

**Components:**

1. **Configuration** (`config.py`): Loads settings from environment variables
2. **Model Wrapper** (`models/disease_classifier.py`): Encapsulates model loading and inference
3. **API Routes** (`routes/prediction.py`): Defines HTTP endpoints
4. **Main Application** (`main.py`): Initializes FastAPI, loads model, sets up middleware

**Request Flow:**

Client uploads image → FastAPI receives file → Disease classifier preprocesses → Model predicts → Return JSON response

### Step 1: Create Configuration Module

Use Pydantic Settings for type-safe configuration management:

**What it does:**
- Loads environment variables from `.env` file
- Validates data types (string, int, bool, list)
- Provides default values
- Gives clear error messages for misconfiguration

**Key settings:**
- **Model path**: Location of trained .pth checkpoint
- **Device**: CPU or CUDA (auto-detect GPU)
- **API host/port**: Server binding (0.0.0.0:8000)
- **CORS origins**: Allowed frontend URLs (security)
- **Upload limits**: Max file size (10MB)
- **Allowed extensions**: jpg, jpeg, png only

**Why Pydantic?**
- Type safety catches errors early
- Auto-documentation in Swagger UI
- Environment variable loading built-in
- Validation rules (min/max, regex patterns)

### Step 2: Create Disease Classifier Service

The classifier class handles all ML operations:

**Responsibilities:**

1. **Model Loading**:
   - Load DenseNet121 architecture
   - Load trained weights from checkpoint
   - Move model to appropriate device (CPU/GPU)
   - Set model to evaluation mode (disable dropout/batch norm)

2. **Image Preprocessing**:
   - Accept raw image bytes
   - Convert to PIL Image
   - Apply transforms (resize, normalize)
   - Convert to PyTorch tensor
   - Add batch dimension

3. **Inference**:
   - Forward pass through model
   - Apply softmax to get probabilities
   - Extract predicted class and confidence
   - Return structured prediction result

4. **Result Formatting**:
   - Main prediction (class name + confidence)
   - All class probabilities (for showing breakdown)
   - Rounded confidence scores

**Key design decisions:**

- **Load model at startup**: Model stays in memory, fast predictions
- **Alternative (memory optimization)**: Load model on-demand, slower but uses less RAM
- **@torch.no_grad() decorator**: Disables gradient computation (faster, less memory)
- **Device auto-detection**: Use GPU if available, fallback to CPU

**Preprocessing pipeline:**
1. Bytes → PIL Image (RGB mode)
2. Resize to 224×224
3. Convert to tensor [C, H, W]
4. Normalize with ImageNet stats
5. Add batch dimension [1, C, H, W]

**Inference pipeline:**
1. Forward pass: tensor → model → logits [1, 3]
2. Softmax: logits → probabilities [0-1]
3. Max: highest probability = prediction
4. Format: return class name + confidence %

### Step 3: Create API Routes

Define REST API endpoints using FastAPI decorators:

**Endpoints:**

1. **POST /api/predict** (Main endpoint):
   - Accepts: Multipart form data with image file
   - Validates: File type, file size
   - Processes: Calls classifier.predict()
   - Returns: JSON with disease, confidence, all_probabilities

2. **GET /api/health** (Health check):
   - Returns: Status, model loaded flag, API version
   - Used by: Monitoring tools, frontend initialization

3. **GET /api/model/info** (Model metadata):
   - Returns: Model name, classes, device, image size
   - Used by: Documentation, debugging

4. **GET /api/classes** (Class list):
   - Returns: Available disease classes
   - Used by: Frontend initialization, documentation

**Error handling:**

- **400 Bad Request**: Invalid file type, file too large
- **500 Internal Server Error**: Prediction failed, model error
- **503 Service Unavailable**: Model not loaded

**Security considerations:**

- File type validation (only images)
- File size limits (10MB max)
- CORS restrictions (only allowed origins)
- Error messages don't leak sensitive info

### Step 4: Create Main Application

The main.py file ties everything together:

**Initialization steps:**

1. **Create FastAPI app** with metadata (title, version, description)
2. **Configure CORS middleware** to allow frontend requests
3. **Define lifespan events**:
   - Startup: Load model, initialize classifier
   - Shutdown: Cleanup resources
4. **Include routers** (API endpoints)
5. **Define root endpoint** (API info)

**CORS (Cross-Origin Resource Sharing):**

By default, browsers block requests from different origins (port 5173 → port 8000). CORS middleware allows specific origins to make requests.

**Configuration:**
- allow_origins: List of allowed frontend URLs
- allow_credentials: True (allow cookies/auth headers)
- allow_methods: ["*"] (all HTTP methods)
- allow_headers: ["*"] (all request headers)

**Lifespan events:**

Modern FastAPI uses async context managers for startup/shutdown:
- Startup: Load heavy resources (model)
- Shutdown: Release resources (close connections)

This ensures the model is loaded once at startup, not per request (much faster).

**Running the backend:**

Navigate to `backend` folder and run:
`python -m uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload`

**Command explained:**
- `python -m uvicorn`: Run uvicorn module
- `app.main:app`: Load `app` object from `app/main.py`
- `--host 0.0.0.0`: Listen on all network interfaces
- `--port 8000`: Use port 8000
- `--reload`: Auto-restart on code changes (dev mode only)

**Testing the backend:**

Visit http://localhost:8000/docs for interactive API documentation (Swagger UI). You can test all endpoints directly in the browser.

---

## ⚛️ Phase 5: Frontend Development

### Goal

Create a beautiful, responsive React frontend for uploading images and displaying predictions.

### Frontend Architecture Overview

**Component hierarchy:**

```
App.jsx (Root)
  ↓
Header.jsx (Navigation bar)
  ↓
Home.jsx (Main page - state management)
  ↓
  ├── ImageUploader.jsx (Upload interface)
  └── PredictionResult.jsx (Results display)
```

**Data flow:**

1. User selects image in ImageUploader
2. ImageUploader calls API via api.js service
3. API returns prediction
4. ImageUploader passes result to parent (Home.jsx)
5. Home.jsx passes to PredictionResult for display

### Step 1: Setup Vite + React

Vite is a modern build tool that's much faster than Create React App:

**Install steps:**
1. Create Vite project: `npm create vite@latest . -- --template react`
2. Install dependencies: `npm install`
3. Install Tailwind CSS: `npm install -D tailwindcss@next @tailwindcss/postcss postcss`
4. Install UI libraries: `npm install lucide-react axios`

**Project structure created:**
- `src/`: Source code
- `public/`: Static assets
- `index.html`: Entry HTML
- `vite.config.js`: Build configuration
- `package.json`: Dependencies

**Configure Tailwind CSS v4:**

Create `postcss.config.js` to use Tailwind's PostCSS plugin. Create `tailwind.config.js` to customize theme (colors, animations). Import Tailwind in `src/index.css`.

**Important**: Tailwind v4 has breaking changes. Must use `@tailwindcss/postcss` package and `@import "tailwindcss"` syntax (not the old `@tailwind` directives).

### Step 2: Create API Service

Centralize all HTTP requests in `src/services/api.js`:

**Why centralize?**
- Single source of truth for API URL
- Reusable functions for all endpoints
- Consistent error handling
- Easy to mock for testing

**Using Axios:**
- Promise-based (cleaner than fetch)
- Automatic JSON parsing
- Request/response interceptors
- Better error handling
- Timeout configuration

**API functions:**
1. **predictDisease(file)**: Upload image, get prediction
2. **checkHealth()**: Check if backend is running
3. **getModelInfo()**: Get model metadata
4. **getClasses()**: Get list of disease classes

**Configuration:**
- Base URL from environment variable (VITE_API_URL)
- 30 second timeout
- Content-Type: multipart/form-data (for file uploads)

### Step 3: Create Header Component

Simple navigation header with branding:

**What it displays:**
- Leaf icon (from lucide-react)
- App title: "Apple Leaf Disease Detector"
- Subtitle: "AI-Powered Disease Classification"

**Styling:**
- Gradient background (green to emerald)
- White text
- Shadow for depth
- Flexbox layout
- Responsive padding

**Purpose:**
- Branding and identity
- Consistent across all pages
- Professional appearance

### Step 4: Create Image Uploader Component

The most complex component - handles file selection, drag-and-drop, preview, and submission.

**Features:**

1. **File Selection**:
   - Click to select (hidden file input)
   - Drag and drop support
   - File type validation (jpg, png only)
   - File size validation (10MB max)

2. **Preview**:
   - Display selected image
   - Clear button to remove
   - Analyze button to submit

3. **Loading State**:
   - Spinner animation during prediction
   - Disabled button while loading
   - "Analyzing..." text

4. **Error Handling**:
   - Invalid file type
   - File too large
   - Network errors
   - Backend errors

**React hooks used:**

- **useState**: Track selected file, preview, loading, drag state
- **useCallback**: Optimize drag handlers (prevent recreating on every render)

**Drag and drop implementation:**

Listen to these events:
- dragenter: User drags file over component
- dragover: User continues dragging
- dragleave: User drags file away
- drop: User releases file

Prevent default behavior (browser would try to open the image). Extract file from dataTransfer. Process file same as click selection.

**Preview generation:**

Use FileReader API to convert File object to data URL (base64). Set as img src to display preview.

**Submission flow:**

1. Validate file exists
2. Set loading state
3. Call predictDisease API
4. On success: Pass result to parent via onPrediction callback
5. On error: Pass error to parent via onError callback
6. Clear loading state

### Step 5: Create Prediction Result Component

Display prediction results with beautiful visualizations:

**Layout sections:**

1. **Image Preview**: Shows analyzed image at top
2. **Main Result Card**: Large card with disease name, icon, confidence
3. **All Predictions**: Breakdown of all class probabilities
4. **Disease Information**: Description and recommendations

**Color coding:**

- **Healthy**: Green colors, CheckCircle icon
- **Rust**: Yellow/orange colors, AlertTriangle icon
- **Scab**: Red colors, XCircle icon

**Confidence visualization:**

Animated progress bars showing percentage:
- Full width = 100%
- Width animated with CSS transition
- Gradient background matching disease color
- Percentage text displayed

**All predictions section:**

Shows confidence for all 3 classes (sorted by probability):
- Class name capitalized
- Percentage rounded to 2 decimals
- Smaller progress bar
- Color-coded gradient

**Disease information:**

Conditional text based on detected disease:
- **Healthy**: Continue regular monitoring
- **Rust**: Fungal disease, orange spots, fungicide treatment
- **Scab**: Dark lesions, wet conditions, improve air circulation

**Responsive design:**

- Max width containers
- Rounded corners
- Consistent spacing
- Shadow effects
- Gradient backgrounds

### Step 6: Create Home Page

Main page component that orchestrates the upload and result components:

**State management:**

- **prediction**: Stores prediction result or null
- **imagePreview**: Stores image data URL or null
- **error**: Stores error message or null

**Flow control:**

1. Initially: Show uploader, no results
2. After upload: Show uploader + results
3. After "Analyze Another": Clear results, show uploader

**Error handling:**

Display error toast (temporary notification):
- Fixed position (top-right corner)
- Red background
- Auto-dismiss after 5 seconds
- Slide-in animation

**Conditional rendering:**

- Show instructions if no prediction yet
- Show results if prediction exists
- Show "Analyze Another" button after prediction

**Callbacks:**

- **onPrediction**: Uploader calls this with result + preview
- **onError**: Uploader calls this with error message

### Step 7: Create App Component

Root component that sets up the page structure:

**Simple layout:**
- Header at top
- Home page below
- Full height background

**Styling:**

Gradient background (green-50 to emerald-50) covers entire viewport.

### Step 8: Configure Tailwind

Customize Tailwind theme in `tailwind.config.js`:

**Content paths**: Tell Tailwind which files to scan for class names
**Theme extensions**: Add custom animations (slide-in, spin)
**Keyframes**: Define animation behavior

**Running the frontend:**

Navigate to `frontend` folder and run: `npm run dev`

This starts Vite dev server on http://localhost:5173 with:
- Hot module replacement (instant updates)
- Fast compilation (Vite uses esbuild)
- Error overlay in browser

---

## 🧪 Phase 6: Integration & Testing

### Goal

Test the complete application end-to-end to ensure everything works together.

### Testing Strategy

**Three levels of testing:**

1. **Backend API tests**: Test endpoints directly
2. **Frontend component tests**: Test UI in isolation
3. **End-to-end tests**: Test complete user flow

### Backend Testing

**Manual API testing with curl/PowerShell:**

1. **Health check**: GET request to /api/health
   - Expected: JSON with status "healthy", model_loaded true
   
2. **Model info**: GET request to /api/model/info
   - Expected: Model name, classes, device info

3. **Classes list**: GET request to /api/classes
   - Expected: Array of ["healthy", "rust", "scab"]

4. **Prediction**: POST request with image file
   - Use curl or Postman
   - Attach image file from test dataset
   - Expected: JSON with disease, confidence, all_probabilities

**Testing different image types:**

- Healthy leaf: Should predict "healthy" with >90% confidence
- Rust leaf: Should predict "rust" with >90% confidence
- Scab leaf: Should predict "scab" with >90% confidence

**Error testing:**

- Upload invalid file (PDF): Should return 400 error
- Upload oversized file: Should return 400 error
- Request without file: Should return 422 validation error

### Frontend Testing

**Manual browser testing:**

1. **Open application**: Navigate to http://localhost:5173
   - Expected: See header, upload instructions
   
2. **Test file picker**:
   - Click "Select Image"
   - Choose image file
   - Expected: Preview appears, Analyze button enabled

3. **Test drag and drop**:
   - Drag image onto upload area
   - Expected: Border highlights, then preview appears

4. **Test prediction**:
   - Click "Analyze Image"
   - Expected: Loading spinner, then results appear

5. **Test results display**:
   - Expected: Disease name, confidence bar, all probabilities
   - Expected: Color-coded based on disease type
   - Expected: Disease information text

6. **Test "Analyze Another"**:
   - Click button
   - Expected: Results clear, back to upload interface

**Error testing:**

- Upload invalid file: Should show error toast
- Backend offline: Should show connection error

### End-to-End Testing

**Complete user journey:**

1. User opens application
2. Sees upload interface with instructions
3. Drags/selects leaf image
4. Reviews preview
5. Clicks Analyze
6. Sees loading state
7. Views prediction results
8. Reviews confidence scores
9. Reads disease information
10. Clicks "Analyze Another"
11. Repeats with different image

**Multiple image types:**

Test with various leaf conditions:
- Clear healthy leaves
- Obvious disease symptoms
- Borderline cases
- Different lighting conditions
- Different angles

**Edge cases:**

- Very small images
- Very large images
- Unusual aspect ratios
- Low quality images
- Blurry images

### Performance Testing

**Backend performance:**

- First prediction: ~5-6 seconds (model loading time)
- Subsequent predictions: ~1-2 seconds
- Memory usage: ~500MB (model + PyTorch)
- CPU usage: Spikes during inference

**Frontend performance:**

- Initial load: <1 second
- Image preview: Instant
- API request: 1-2 seconds
- Results render: Instant

**Optimization opportunities:**

- Model quantization (reduce size)
- Image preprocessing in browser (reduce upload size)
- Caching predictions (same image = cached result)
- Batch processing (multiple images at once)

### Browser Compatibility

**Test in multiple browsers:**

- Chrome/Edge (Chromium)
- Firefox
- Safari (macOS/iOS)

**Expected behavior:**

- All browsers should work identically
- Drag-and-drop may have slight visual differences
- Mobile browsers should work but with touch events

### Mobile Testing

**Responsive design:**

- Layouts should adapt to screen size
- Images should scale appropriately
- Touch targets should be large enough
- File picker should use camera on mobile

**Mobile considerations:**

- Camera capture option
- Smaller file sizes
- Touch gestures for drag-drop
- Portrait orientation

---

## 📦 Phase 7: Version Control

### Goal

Set up Git repository and push to GitHub with proper file management.

### Git Setup

**Initialize repository:**

1. Run `git init` in project root
2. Creates `.git` folder (hidden)
3. Initializes empty repository

**Configure Git LFS (Large File Storage):**

Required for model checkpoints >100MB:

1. Install Git LFS: Download from git-lfs.github.com
2. Initialize: `git lfs install`
3. Track large files: `git lfs track "*.pth"`
4. Track checkpoint folder: `git lfs track "ml-training/checkpoints/*.pth"`
5. Commit `.gitattributes`: `git add .gitattributes`

**Why Git LFS?**

GitHub has 100MB file limit. Our model is 80.5MB. Git LFS:
- Stores large files on separate server
- Keeps repository size small
- Downloads large files on demand
- Required for files approaching GitHub limits

### Gitignore Configuration

The `.gitignore` file tells Git which files to ignore:

**What to ignore:**

1. **Python artifacts**: `__pycache__`, `*.pyc` (automatically regenerated)
2. **Virtual environment**: `venv/`, `env/` (huge, reinstallable)
3. **Node modules**: `node_modules/` (huge, reinstallable)
4. **Build outputs**: `dist/`, `build/` (regenerated by build)
5. **Environment files**: `.env` (contain secrets)
6. **IDE configs**: `.vscode/`, `.idea/` (personal preferences)
7. **OS files**: `.DS_Store`, `Thumbs.db` (system files)
8. **Large datasets**: `datasets/Apple/*` (download separately)
9. **Uploaded files**: `backend/uploads/*` (temporary)
10. **Log files**: `*.log`, `training_output.txt` (temporary)

**Keep placeholder files:**

Use `!file.gitkeep` to track empty folders:
- `!backend/uploads/.gitkeep`
- `!ml-training/datasets/.gitkeep`
- `!ml-training/checkpoints/.gitkeep`

This preserves folder structure without committing contents.

### Commit Strategy

**Initial commit:**

1. Add all files: `git add .`
2. Commit: `git commit -m "Initial commit: Apple Leaf Disease Classification"`

**What gets committed:**

- All source code (Python, JavaScript)
- Configuration files
- Documentation
- Requirements/package files
- .gitignore and .gitattributes
- Model checkpoint (via Git LFS)

**What doesn't get committed:**

- Dependencies (venv, node_modules)
- Build outputs
- Datasets (too large)
- Temporary files
- Secrets (.env files)

### GitHub Push

**Create GitHub repository:**

1. Go to github.com
2. Click "New repository"
3. Name: "Apple-leaf" (or your preference)
4. Don't initialize with README (we already have files)
5. Create repository

**Connect and push:**

1. Add remote: `git remote add origin https://github.com/username/Apple-leaf.git`
2. Verify: `git remote -v`
3. Push: `git push -u origin main` (or master)

**Git LFS upload:**

Git automatically uploads LFS files to GitHub's LFS server. The model checkpoint shows as 131MB uploaded (actual file + metadata).

**Verify on GitHub:**

- Check all files are present
- Model checkpoint shows "Stored with Git LFS" badge
- README displays properly
- File structure is correct

### Repository Documentation

**Essential files in repository:**

1. **README.md**: Project overview, setup instructions, usage
2. **AI_SETUP_GUIDE.md**: Detailed setup for AI assistants
3. **PROJECT_BUILD_GUIDE.md**: This comprehensive build guide
4. **requirements.txt**: Python dependencies
5. **package.json**: Node.js dependencies

**README.md should include:**

- Project description
- Features
- Tech stack
- Installation steps
- Running instructions
- Screenshots
- License
- Contact info

### Branch Strategy

**Simple strategy for solo development:**

- **main/master**: Stable, working code
- **dev**: Development work
- **feature/**: Feature branches (optional)

**For this project:**

Since it's complete and working, everything can be on main branch. For future features, create feature branches and merge via pull requests.

### Deployment Considerations

**What we learned:**

- Free hosting services have limitations
- Render free tier: 512MB RAM (insufficient for PyTorch)
- Vercel: 50MB function limit (model is 80MB)
- Hugging Face Spaces: 16GB RAM (sufficient but requires setup)

**Current status:**

Project works perfectly locally. For cloud deployment, need:
- Service with >1GB RAM
- Or model optimization (quantization, pruning)
- Or model-as-a-service approach

**Future deployment options:**

1. Hugging Face Spaces (free, 16GB RAM)
2. Google Cloud Run (free tier, 2GB RAM)
3. AWS EC2 t2.small (1GB RAM, $0.023/hour)
4. DigitalOcean Droplet ($6/month, 1GB RAM)

---

## 📚 File-by-File Explanation

### Complete File Inventory

This section explains EVERY file in the project, its purpose, and how it fits into the system.

---

### Root Directory Files

**`.gitignore`**
- **Purpose**: Tells Git which files to ignore
- **Why needed**: Prevents committing large/temporary/secret files
- **Key exclusions**: venv, node_modules, .env, datasets, logs
- **When modified**: When adding new file types to ignore

**`.gitattributes`**
- **Purpose**: Git LFS tracking configuration
- **Why needed**: Marks .pth files for LFS storage
- **Created by**: `git lfs track` command
- **Contains**: Pattern rules for large files

**`AI_SETUP_GUIDE.md`**
- **Purpose**: Quick reference for AI assistants
- **Contains**: Command sequences, file structure, dependencies
- **Audience**: AI tools helping with project
- **Format**: Structured commands with minimal explanation

**`PROJECT_BUILD_GUIDE.md`**
- **Purpose**: Comprehensive tutorial (this document)
- **Contains**: Step-by-step instructions, explanations, concepts
- **Audience**: Developers learning the project
- **Format**: Educational with detailed explanations

**`README.md`**
- **Purpose**: Project overview for GitHub
- **Contains**: Description, features, setup, usage
- **Audience**: Anyone discovering the project
- **Format**: Marketing-style with screenshots

---

### Backend Directory (`backend/`)

**`requirements.txt`**
- **Purpose**: Python package dependencies
- **Why needed**: Reproducible environment setup
- **Contains**: Package names with version numbers
- **Usage**: `pip install -r requirements.txt`
- **Key packages**: fastapi, torch, torchvision, pillow
- **Version strategy**: Specific versions for stability

**`.env.example`**
- **Purpose**: Template for environment variables
- **Why needed**: Shows required configuration without exposing secrets
- **Usage**: Copy to `.env` and customize
- **Contains**: Model path, device, API settings, CORS
- **Not in Git**: Actual `.env` file is gitignored

**`app/main.py`**
- **Purpose**: FastAPI application entry point
- **Role**: Application initialization and configuration
- **Contains**: App setup, middleware, lifespan events
- **Loads**: Model at startup (once, not per request)
- **Includes**: CORS configuration, router registration
- **Runs**: Uvicorn server when executed

**`app/config.py`**
- **Purpose**: Application configuration management
- **Why Pydantic**: Type validation, env var loading
- **Contains**: All settings (paths, API, CORS, uploads)
- **Benefits**: Type safety, defaults, validation
- **Used by**: All other modules for configuration

**`app/models/disease_classifier.py`**
- **Purpose**: ML model wrapper class
- **Role**: Encapsulates PyTorch model logic
- **Methods**: 
  - `__init__`: Load model from checkpoint
  - `preprocess_image`: Bytes → tensor
  - `predict`: Inference with confidence
  - `get_model_info`: Metadata for API
- **Why separate**: Keeps ML logic isolated from API logic
- **Used by**: Prediction routes

**`app/models/__init__.py`**
- **Purpose**: Python package marker
- **Contains**: Empty or imports
- **Why needed**: Makes `models` importable as package

**`app/routes/prediction.py`**
- **Purpose**: API endpoint definitions
- **Contains**: 
  - POST /api/predict: Image upload and prediction
  - GET /api/health: Health check
  - GET /api/model/info: Model metadata
  - GET /api/classes: Available classes
- **Role**: HTTP layer (validation, error handling)
- **Uses**: Classifier instance for predictions

**`app/routes/__init__.py`**
- **Purpose**: Package marker for routes
- **Contains**: Usually empty

**`app/schemas/__init__.py`**
- **Purpose**: Pydantic models for request/response
- **Currently**: Empty (using implicit models)
- **Future**: Could define explicit schemas

**`app/services/__init__.py`**
- **Purpose**: Business logic layer
- **Currently**: Empty (logic in classifier)
- **Future**: Could add services for caching, preprocessing

**`uploads/`**
- **Purpose**: Temporary storage for uploaded images
- **Lifecycle**: Files created during request, can be deleted after
- **Contains**: .gitkeep to preserve folder structure
- **Not in Git**: Actual uploaded files are ignored

---

### Frontend Directory (`frontend/`)

**`package.json`**
- **Purpose**: Node.js project manifest
- **Contains**: Dependencies, scripts, metadata
- **Scripts**:
  - `dev`: Start development server
  - `build`: Build for production
  - `preview`: Preview production build
- **Dependencies**: react, vite, tailwind, axios, lucide-react

**`vite.config.js`**
- **Purpose**: Vite build tool configuration
- **Contains**: Plugins, server settings, build options
- **Configures**: React plugin, dev server port
- **Why needed**: Customize build process

**`tailwind.config.js`**
- **Purpose**: Tailwind CSS customization
- **Contains**: Content paths, theme extensions, plugins
- **Extends**: Custom animations, colors
- **Used by**: PostCSS during build

**`postcss.config.js`**
- **Purpose**: PostCSS configuration
- **Contains**: Plugin list (Tailwind, autoprefixer)
- **Why needed**: Process CSS during build
- **Tailwind v4**: Uses @tailwindcss/postcss plugin

**`index.html`**
- **Purpose**: HTML entry point
- **Contains**: Root div, script tag for main.jsx
- **Title**: Apple Leaf Disease Detector
- **Loads**: React app via Vite

**`.env`**
- **Purpose**: Frontend environment variables
- **Contains**: VITE_API_URL=http://localhost:8000
- **Why VITE_ prefix**: Security (only exposed vars)
- **Not in Git**: Gitignored to allow customization

**`.env.production`**
- **Purpose**: Production environment variables
- **Contains**: Production API URL
- **Used**: During production build
- **Example**: VITE_API_URL=https://api.example.com

**`src/main.jsx`**
- **Purpose**: JavaScript entry point
- **Role**: Renders React app to DOM
- **Contains**: ReactDOM.createRoot, App import
- **Loads**: Global CSS (index.css)

**`src/App.jsx`**
- **Purpose**: Root React component
- **Structure**: Header + Home page
- **Role**: Application layout
- **Simple**: Just composition of other components

**`src/App.css`**
- **Purpose**: App-specific styles
- **Currently**: Minimal (most styling via Tailwind)
- **Could contain**: Custom CSS not covered by Tailwind

**`src/index.css`**
- **Purpose**: Global styles
- **Contains**: Tailwind imports, CSS reset
- **Loads**: @import "tailwindcss"
- **Applied**: To entire application

**`src/services/api.js`**
- **Purpose**: API communication layer
- **Why centralized**: Single source of truth
- **Contains**: 
  - Axios instance configuration
  - predictDisease function
  - checkHealth function
  - getModelInfo function
  - getClasses function
- **Benefits**: Reusable, testable, maintainable

**`src/components/Header.jsx`**
- **Purpose**: Navigation header component
- **Contains**: Logo, title, subtitle
- **Styling**: Gradient background, responsive
- **Used by**: App.jsx
- **Role**: Branding and identity

**`src/components/ImageUploader.jsx`**
- **Purpose**: Image upload and submission
- **Features**:
  - Drag and drop
  - File picker
  - Preview
  - Validation
  - Loading state
- **State**: selectedFile, preview, loading, dragActive
- **Callbacks**: onPrediction, onError
- **Complex**: Most intricate component

**`src/components/PredictionResult.jsx`**
- **Purpose**: Display prediction results
- **Contains**:
  - Image preview
  - Main result card
  - Confidence visualization
  - All probabilities
  - Disease information
- **Styling**: Color-coded by disease type
- **Animations**: Progress bars with transitions

**`src/pages/Home.jsx`**
- **Purpose**: Main page component
- **Role**: State management and orchestration
- **State**: prediction, imagePreview, error
- **Renders**: 
  - Instructions (initially)
  - ImageUploader (always)
  - PredictionResult (when available)
  - "Analyze Another" button
- **Coordinates**: Data flow between uploader and results

**`src/assets/`**
- **Purpose**: Static assets (images, icons)
- **Contains**: hero.png, favicon, etc.
- **Used by**: Components needing static files

**`public/`**
- **Purpose**: Static files served as-is
- **Contains**: favicon.svg, icons.svg
- **Not processed**: Files copied directly to build output

**`dist/`**
- **Purpose**: Production build output
- **Created by**: `npm run build`
- **Contains**: Optimized HTML, CSS, JS
- **Deployed**: This folder goes to hosting
- **Not in Git**: Build artifacts are ignored

**`node_modules/`**
- **Purpose**: Installed npm packages
- **Created by**: `npm install`
- **Size**: Very large (hundreds of MB)
- **Not in Git**: Reinstalled from package.json

---

### ML Training Directory (`ml-training/`)

**`datasets/`**
- **Purpose**: Training data storage
- **Contains**: Apple folder with train/val/test splits
- **Size**: ~4GB (not in Git)
- **Downloaded**: Via Kaggle API
- **Structure**: class folders (healthy/rust/scab)

**`checkpoints/`**
- **Purpose**: Saved model weights
- **Contains**: 
  - densenet121_best.pth (baseline, 95.74%)
  - densenet121_augmented_best.pth (augmented, 94.57%)
  - .gitkeep (placeholder)
- **In Git**: Via Git LFS (tracked)
- **Size**: 80.5MB each
- **Format**: PyTorch state dict

**`classification/config.py`**
- **Purpose**: Training configuration
- **Contains**: All hyperparameters, paths
- **Why centralized**: Easy to modify settings
- **Used by**: All training scripts

**`classification/dataset.py`**
- **Purpose**: PyTorch Dataset class
- **Role**: Load images and labels
- **Methods**: __init__, __len__, __getitem__
- **Used by**: DataLoader in training

**`classification/transforms.py`**
- **Purpose**: Image preprocessing pipelines
- **Contains**: 
  - get_train_transforms (with augmentation)
  - get_val_transforms (normalize only)
- **Why separate**: Different for train vs validation

**`classification/model.py`**
- **Purpose**: Model architecture definition
- **Contains**: DiseaseClassifier class
- **Architecture**: DenseNet121 + custom head
- **Methods**: forward, get_features
- **Transfer learning**: Pre-trained on ImageNet

**`classification/train.py`**
- **Purpose**: Training loop script
- **Role**: Orchestrates entire training process
- **Contains**:
  - Data loading
  - Model initialization
  - Training epochs
  - Validation
  - Checkpointing
  - Early stopping
- **Runs**: Several hours on CPU

**`classification/evaluate.py`**
- **Purpose**: Model evaluation script
- **Role**: Test set performance
- **Outputs**: Accuracy, confusion matrix, metrics
- **Used**: After training completes

**`classification/check_checkpoint.py`**
- **Purpose**: Inspect checkpoint contents
- **Shows**: Epoch, accuracy, loss
- **Usage**: Verify training progress

**`classification/training_output.txt`**
- **Purpose**: Training logs (if redirected)
- **Contains**: Console output from training
- **Not in Git**: Temporary file

**`classification/TRAINING_LOG.md`**
- **Purpose**: Manual training notes
- **Contains**: Progress updates, observations
- **Maintained by**: Developer during training

**`augmentation/config.py`**
- **Purpose**: Augmentation settings
- **Contains**: Augmentation factor, paths
- **Used by**: Generation script

**`augmentation/advanced_transforms.py`**
- **Purpose**: Albumentations pipeline
- **Contains**: Complex transform sequence
- **Why Albumentations**: More options than torchvision

**`augmentation/generate_synthetic.py`**
- **Purpose**: Create augmented dataset
- **Process**: Read → augment → save
- **Output**: Apple_Augmented folder
- **Runtime**: 5-10 minutes

---

### Documentation Directory (`docs/`)

**`PHASE_0_COMPLETION.md`**
- **Purpose**: Phase 0 milestone documentation
- **Contains**: Setup completion notes
- **Created**: After project structure setup

**`PHASE_1_COMPLETION.md`**
- **Purpose**: Phase 1 milestone documentation
- **Contains**: Dataset preparation notes
- **Created**: After data splits completed

**`PHASE_2_COMPLETION.md`**
- **Purpose**: Phase 2 milestone documentation
- **Contains**: Training results, metrics
- **Created**: After baseline training

**`PHASE_3_COMPLETION.md`**
- **Purpose**: Phase 3 milestone documentation
- **Contains**: Augmentation results
- **Created**: After augmented training

**`PHASE_3_GUIDE.md`**
- **Purpose**: Detailed Phase 3 instructions
- **For**: Following augmentation process

---

## 🔧 Troubleshooting

### Common Issues and Solutions

This section covers every problem you might encounter and how to fix it.

---

### Installation Issues

**Problem: "Python not found" or "python: command not found"**

Cause: Python not installed or not in PATH

Solutions:
1. Download Python from python.org
2. During installation, check "Add Python to PATH"
3. Restart terminal after installation
4. Verify: `python --version` or `python3 --version`
5. Use `python3` instead of `python` on Mac/Linux

**Problem: "pip: command not found"**

Cause: pip not installed or not in PATH

Solutions:
1. Try `python -m pip` instead of just `pip`
2. Install pip: `python -m ensurepip --upgrade`
3. On Linux: `sudo apt-get install python3-pip`
4. Verify: `pip --version`

**Problem: "npm: command not found"**

Cause: Node.js not installed

Solutions:
1. Download Node.js from nodejs.org (LTS version)
2. Install and restart terminal
3. Verify: `node --version` and `npm --version`

**Problem: "git: command not found"**

Cause: Git not installed

Solutions:
1. Download Git from git-scm.com
2. Install with default options
3. Restart terminal
4. Verify: `git --version`

---

### Python Environment Issues

**Problem: "ModuleNotFoundError: No module named 'torch'"**

Cause: PyTorch not installed in current environment

Solutions:
1. Ensure virtual environment is activated
2. Install: `pip install torch torchvision`
3. Verify: `python -c "import torch; print(torch.__version__)"`
4. If still fails, try: `pip install --upgrade pip` first

**Problem: "Cannot activate virtual environment"**

Cause: Execution policy (Windows) or permissions (Linux)

Solutions (Windows PowerShell):
1. Run as Administrator
2. `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser`
3. Try activation again: `.\venv\Scripts\Activate.ps1`

Solutions (Linux/Mac):
1. Use source: `source venv/bin/activate`
2. If permission denied: `chmod +x venv/bin/activate`

**Problem: "OSError: [WinError 126] The specified module could not be found"**

Cause: Missing Visual C++ redistributables (Windows)

Solutions:
1. Install Visual C++ Redistributable from Microsoft
2. Restart computer
3. Reinstall PyTorch

**Problem: numpy installation fails with "Microsoft Visual C++ 14.0 is required"**

Cause: No C++ compiler (Windows)

Solutions:
1. Use relaxed version: `numpy>=1.24.0` (not `==1.24.0`)
2. This allows pip to find pre-built wheel
3. Or install Visual Studio Build Tools (large download)

---

### Dataset Issues

**Problem: "kaggle.json not found"**

Cause: Kaggle credentials not set up

Solutions:
1. Go to kaggle.com → Account → API → Create New Token
2. Download kaggle.json
3. Place in correct location:
   - Windows: `C:\Users\<username>\.kaggle\kaggle.json`
   - Linux/Mac: `~/.kaggle/kaggle.json`
4. Set permissions (Linux/Mac): `chmod 600 ~/.kaggle/kaggle.json`

**Problem: "401 Unauthorized" when downloading dataset**

Cause: Invalid Kaggle credentials

Solutions:
1. Re-download kaggle.json from Kaggle website
2. Check JSON format (valid username and key)
3. Ensure no extra spaces or characters
4. Try: `kaggle datasets list` to test connection

**Problem: "No images found" during split creation**

Cause: Dataset not in expected location

Solutions:
1. Check DATASET_ROOT path in config.py
2. Verify dataset structure: `datasets/Apple/healthy/`, etc.
3. Check if extraction was successful
4. Look for images: `ls ml-training/datasets/Apple/`

**Problem: "FileNotFoundError: class directory not found"**

Cause: Folder structure doesn't match CLASS_NAMES

Solutions:
1. Verify folder names exactly match: "healthy", "rust", "scab"
2. Check case sensitivity (Linux/Mac)
3. No extra spaces or special characters in folder names

---

### Training Issues

**Problem: "CUDA out of memory"**

Cause: Batch size too large for GPU memory

Solutions:
1. Reduce BATCH_SIZE in config.py (try 16 → 8 → 4)
2. Close other GPU applications
3. Clear cache: `torch.cuda.empty_cache()`
4. Use CPU instead: DEVICE="cpu"

**Problem: "RuntimeError: Sizes of tensors must match"**

Cause: Images not properly resized

Solutions:
1. Check IMAGE_SIZE in config matches transforms
2. Verify transforms include Resize(224, 224)
3. Check dataset returns tensors not PIL Images

**Problem: Training loss is NaN**

Cause: Numerical instability (learning rate too high)

Solutions:
1. Reduce LEARNING_RATE (0.001 → 0.0001)
2. Check for corrupted images
3. Ensure normalization is applied
4. Try different optimizer (SGD instead of Adam)

**Problem: "No improvement" - accuracy stuck**

Cause: Multiple possibilities

Solutions:
1. Learning rate too low: Increase slightly
2. Learning rate too high: Decrease
3. Model not learning: Check data loading
4. Already optimal: Model may have reached limit
5. Verify labels are correct

**Problem: Training very slow on CPU**

Cause: Expected behavior (CPU is slower than GPU)

Solutions:
1. This is normal - training takes 8-10 hours
2. Run overnight or on weekend
3. Reduce NUM_EPOCHS to test faster
4. Consider cloud GPU (Google Colab free tier)
5. Or use pre-trained checkpoint (already provided)

**Problem: "Process killed" during training**

Cause: Out of RAM

Solutions:
1. Reduce BATCH_SIZE
2. Close other applications
3. Increase system swap space
4. Use smaller model (mobilenet instead of densenet)

---

### Backend Issues

**Problem: "ModuleNotFoundError: No module named 'app'"**

Cause: Running from wrong directory

Solutions:
1. Must run from backend/ directory
2. Or use: `python -m uvicorn app.main:app`
3. Check PYTHONPATH includes backend directory

**Problem: "Address already in use" / "Port 8000 is already allocated"**

Cause: Another process using port 8000

Solutions:
1. Find process: `netstat -ano | findstr :8000` (Windows)
2. Find process: `lsof -i :8000` (Linux/Mac)
3. Kill process or use different port: `--port 8001`

**Problem: "FileNotFoundError: Model not found"**

Cause: MODEL_PATH incorrect

Solutions:
1. Check path in .env file
2. Use absolute path instead of relative
3. Verify checkpoint file exists
4. Check file permissions

**Problem: CORS errors in browser console**

Cause: Frontend origin not allowed

Solutions:
1. Update CORS_ORIGINS in config.py
2. Add frontend URL: http://localhost:5173
3. Restart backend server
4. Check browser console for exact error

**Problem: "RuntimeError: Couldn't load custom C++ ops"**

Cause: PyTorch build mismatch

Solutions:
1. Reinstall PyTorch: `pip install --upgrade torch torchvision`
2. Clear pip cache: `pip cache purge`
3. Try CPU-only version if GPU issues

**Problem: Predictions very slow (>30 seconds)**

Cause: Model loading on every request

Solutions:
1. Ensure model loaded at startup (lifespan event)
2. Check classifier is global/singleton
3. Use GPU if available
4. Optimize model (quantization)

---

### Frontend Issues

**Problem: "npm ERR! code ENOENT"**

Cause: package.json not found or corrupted

Solutions:
1. Ensure in frontend/ directory
2. Recreate project: `npm create vite@latest . -- --template react`
3. Don't delete package.json

**Problem: "Cannot find module 'tailwindcss'"**

Cause: Dependencies not installed

Solutions:
1. Run: `npm install`
2. If fails, delete node_modules and package-lock.json
3. Run: `npm install` again
4. Check package.json has tailwindcss listed

**Problem: Tailwind styles not applying**

Cause: PostCSS configuration issue (Tailwind v4)

Solutions:
1. Install: `npm install -D @tailwindcss/postcss`
2. Update postcss.config.js to use @tailwindcss/postcss
3. Update index.css to use `@import "tailwindcss"`
4. Remove old `@tailwind` directives
5. Restart dev server

**Problem: "Unexpected token" or syntax errors**

Cause: JSX not configured or outdated Node version

Solutions:
1. Check Node version: `node --version` (should be 18+)
2. Update Node.js to LTS version
3. Ensure files have .jsx extension (not .js)
4. Clear build cache: Delete dist/ and restart

**Problem: Images not uploading**

Cause: Multiple possible issues

Solutions:
1. Check backend is running (http://localhost:8000)
2. Check API_URL in .env file
3. Open browser DevTools → Network tab
4. Look for CORS errors or 4xx/5xx responses
5. Test backend directly with curl

**Problem: "Network Error" when calling API**

Cause: Backend not running or wrong URL

Solutions:
1. Verify backend: Visit http://localhost:8000/docs
2. Check VITE_API_URL in .env
3. Restart frontend after changing .env
4. Check firewall blocking requests

**Problem: Preview image not showing**

Cause: FileReader issue or image format

Solutions:
1. Check browser console for errors
2. Try different image format
3. Ensure image is valid (open in image viewer)
4. Check file size (not too large)

---

### Git/GitHub Issues

**Problem: "git: command not found"**

Cause: Git not installed

Solutions: See Installation Issues section above

**Problem: "fatal: not a git repository"**

Cause: Not in Git repository or not initialized

Solutions:
1. Check you're in project root
2. Initialize: `git init`
3. Verify .git folder exists

**Problem: "remote: error: File is too large" when pushing**

Cause: File exceeds GitHub's 100MB limit

Solutions:
1. Install Git LFS: `git lfs install`
2. Track large files: `git lfs track "*.pth"`
3. Add .gitattributes: `git add .gitattributes`
4. Recommit large files
5. Force push if needed: `git push -f origin main`

**Problem: Git LFS "batch response" error**

Cause: GitHub LFS quota or authentication

Solutions:
1. Check GitHub LFS quota (1GB free per month)
2. Authenticate: `git lfs install`
3. Try: `git lfs push --all origin main`
4. Upgrade GitHub account for more LFS storage

**Problem: "failed to push some refs"**

Cause: Remote has commits you don't have

Solutions:
1. Pull first: `git pull origin main`
2. Resolve conflicts if any
3. Push again: `git push origin main`
4. Or force push (dangerous): `git push -f origin main`

**Problem: Accidentally committed secrets (.env file)**

Cause: .gitignore not set up before commit

Solutions:
1. Remove from tracking: `git rm --cached backend/.env`
2. Add to .gitignore
3. Commit: `git commit -m "Remove .env from tracking"`
4. Push: `git push origin main`
5. Rotate secrets (change API keys, passwords)
6. For complete removal: Use git filter-branch (advanced)

---

### Deployment Issues

**Problem: "Out of memory" on Render**

Cause: Free tier only has 512MB RAM, PyTorch needs ~500MB

Solutions:
1. Optimize: Load model on-demand (not at startup)
2. Use smaller model (MobileNet instead of DenseNet)
3. Model quantization (reduce size)
4. Upgrade to paid tier (512MB → 2GB)
5. Use different service (Hugging Face Spaces: 16GB free)

**Problem: "Build failed" on Vercel**

Cause: Backend deployment not supported on Vercel

Solutions:
1. Vercel is for frontend only
2. Deploy frontend to Vercel
3. Deploy backend separately (Render, Railway, HF Spaces)
4. Update frontend VITE_API_URL to backend URL

**Problem: Slow cold starts**

Cause: Serverless platforms freeze inactive containers

Solutions:
1. Use always-on service (not serverless)
2. Implement warmup ping (keep alive)
3. Accept cold starts (10-30 seconds first request)
4. Use hobby/paid tier for always-on

**Problem: CORS errors in production**

Cause: Production URL not in CORS_ORIGINS

Solutions:
1. Add production frontend URL to backend CORS_ORIGINS
2. Update .env or config.py
3. Redeploy backend
4. Check both http:// and https://

---

### Performance Issues

**Problem: First prediction takes 20+ seconds**

Cause: Model loading time

Solutions:
1. Expected on first request (model loads to memory)
2. Subsequent requests much faster (~1-2 seconds)
3. Load model at startup (already implemented)
4. Use smaller model for faster loading

**Problem: High memory usage (>1GB)**

Cause: PyTorch and model in memory

Solutions:
1. Normal behavior (PyTorch overhead + model)
2. Load model on-demand if memory constrained
3. Clear unused variables
4. Use model quantization
5. Increase server RAM

**Problem: Frontend slow to load**

Cause: Large bundle size or slow network

Solutions:
1. Build for production: `npm run build`
2. Enable gzip compression
3. Use CDN for static assets
4. Code splitting (lazy loading)
5. Optimize images

---

### Data/Results Issues

**Problem: Predictions always same class**

Cause: Model not loaded correctly or broken

Solutions:
1. Check checkpoint loaded successfully
2. Verify model is in eval mode
3. Test with different images
4. Check class distribution in training data
5. Retrain if necessary

**Problem: Low confidence scores (<50%)**

Cause: Image quality or model uncertainty

Solutions:
1. Try clearer, higher quality images
2. Check image is actual apple leaf
3. Verify image preprocessing
4. Normal for borderline cases

**Problem: Wrong predictions**

Cause: Model limitations or image issues

Solutions:
1. Model not perfect (95% accurate = 5% errors)
2. Test with clearer symptom images
3. Check if disease is actually in training data
4. Some diseases look similar (rust vs scab)
5. Model trained on specific dataset

---

### Testing Issues

**Problem: Can't test API with curl**

Cause: Syntax or file path issues

Solutions (Windows PowerShell):
1. Use curl.exe (not curl alias)
2. Escape paths properly
3. Example: `curl.exe -X POST -F "file=@test.jpg" http://localhost:8000/api/predict`

Solutions (Linux/Mac):
1. Regular curl works
2. Example: `curl -X POST -F "file=@test.jpg" http://localhost:8000/api/predict`

**Problem: Swagger UI not loading**

Cause: FastAPI docs disabled or port blocked

Solutions:
1. Visit http://localhost:8000/docs
2. Check backend is running
3. Check no errors in backend logs
4. Try different browser

---

### Miscellaneous Issues

**Problem: "Permission denied" errors**

Cause: File/folder permissions

Solutions (Linux/Mac):
1. Check ownership: `ls -la`
2. Change ownership: `sudo chown -R $USER:$USER .`
3. Fix permissions: `chmod -R 755 .`

**Problem: Path errors (can't find files)**

Cause: Working directory or path format

Solutions:
1. Use absolute paths when unsure
2. Check current directory: `pwd` (Linux/Mac) or `cd` (Windows)
3. Use pathlib for cross-platform paths
4. Windows: Use forward slashes (/) or escape backslashes (\\\\)

**Problem: "Module not found" after installation**

Cause: Multiple Python installations or virtual envs

Solutions:
1. Check which Python: `which python` (Linux/Mac) or `where python` (Windows)
2. Ensure virtual environment activated
3. Install in correct environment
4. Use `python -m pip install` instead of `pip install`

---

## 🎓 Key Concepts Summary

### Machine Learning Concepts

**Transfer Learning**: Starting with a pre-trained model (DenseNet121 on ImageNet) and fine-tuning for our specific task. Much faster and more accurate than training from scratch.

**Data Augmentation**: Artificially increasing dataset size by applying random transformations (rotation, flip, color changes). Helps model generalize to real-world variations.

**Overfitting**: Model memorizes training data but fails on new data. Prevented by dropout, augmentation, early stopping.

**Validation Set**: Data used to tune hyperparameters and monitor overfitting during training. Not used for weight updates.

**Test Set**: Final evaluation data, never seen during training. Gives unbiased estimate of real-world performance.

**Batch Size**: Number of images processed together. Smaller = slower but less memory. Larger = faster but more memory.

**Learning Rate**: How much to adjust weights each step. Too high = unstable, too low = slow.

**Early Stopping**: Stop training when validation performance stops improving. Prevents overfitting.

**Checkpoint**: Saved model weights at a specific epoch. Allows resuming training or deploying best model.

**Confusion Matrix**: Table showing true vs predicted classes. Reveals which classes get confused.

### Backend Concepts

**REST API**: Architectural style for web services. Uses HTTP methods (GET, POST) and returns JSON.

**FastAPI**: Modern Python web framework with automatic documentation, type validation, async support.

**Uvicorn**: ASGI server that runs FastAPI applications. Handles HTTP requests.

**CORS**: Security mechanism allowing/blocking cross-origin requests. Required for frontend-backend communication.

**Middleware**: Code that processes requests/responses. CORS middleware adds headers to allow cross-origin requests.

**Lifespan Events**: Startup/shutdown hooks in FastAPI. Used to load model once at startup.

**Pydantic**: Data validation library using Python type hints. Ensures configuration correctness.

**Environment Variables**: External configuration (not hardcoded). Allows different settings per environment.

### Frontend Concepts

**React**: JavaScript library for building user interfaces with components.

**Vite**: Modern build tool, much faster than Webpack. Hot module replacement for instant updates.

**Components**: Reusable UI pieces. Each component manages its own state and rendering.

**State**: Data that changes over time. When state updates, component re-renders.

**Props**: Data passed from parent to child component. Read-only in child.

**Hooks**: Functions that let you use state and lifecycle in functional components (useState, useCallback).

**Tailwind CSS**: Utility-first CSS framework. Style with class names like "bg-green-500 text-white".

**Axios**: Promise-based HTTP client. Easier than fetch API, automatic JSON parsing.

**Drag and Drop API**: Browser API for drag-drop file uploads. Requires preventDefault to work.

**FileReader API**: Browser API to read file contents as data URL (base64).

### Git/DevOps Concepts

**Git**: Version control system tracking code changes over time.

**GitHub**: Cloud hosting for Git repositories with collaboration features.

**Git LFS**: Extension for versioning large files. Stores actual files separately, keeps repo small.

**Gitignore**: File specifying which files Git should ignore. Prevents committing unnecessary files.

**Commit**: Snapshot of code at a specific time. Immutable record of changes.

**Branch**: Independent line of development. Allows working on features without affecting main code.

**Remote**: Git repository on another server (GitHub). Push/pull to sync with others.

**Virtual Environment**: Isolated Python environment. Each project has its own dependencies.

**Package Manager**: Tool for installing dependencies (pip for Python, npm for JavaScript).

**Build Process**: Converting source code to production-ready files. Optimizes, bundles, minifies.

---

## 🚀 Next Steps and Improvements

### Immediate Improvements

1. **Add More Disease Classes**
   - Cedar apple rust
   - Fire blight
   - Powdery mildew
   - Black rot
   Requires: Finding datasets, retraining model

2. **Batch Processing**
   - Upload multiple images at once
   - Process in parallel
   - Return results for all
   Benefits: Farmers can check entire orchard

3. **History/Results Storage**
   - Save prediction history
   - View past results
   - Export as CSV/PDF
   Requires: Database (SQLite or PostgreSQL)

4. **User Accounts**
   - Login/register
   - Personal history
   - Saved orchards/fields
   Requires: Authentication system (JWT tokens)

### Advanced ML Features

1. **Grad-CAM Visualization**
   - Show which parts of image influenced prediction
   - Heatmap overlay on leaf
   Benefits: Trust and interpretability
   Already have: get_features method in model

2. **Confidence Thresholds**
   - Flag uncertain predictions (<70% confidence)
   - Request human review
   - Collect feedback for improvement

3. **Multi-Model Ensemble**
   - Train multiple architectures (ResNet, EfficientNet, ViT)
   - Average predictions
   - Higher accuracy, more robust

4. **Active Learning**
   - Collect user feedback (correct/incorrect)
   - Retrain on corrected data
   - Continuous improvement

5. **Model Optimization**
   - Quantization (reduce model size)
   - Pruning (remove unnecessary weights)
   - ONNX export (faster inference)
   Benefits: Faster, smaller, deployable

### Frontend Enhancements

1. **Mobile App**
   - React Native version
   - Camera integration
   - Offline mode
   Benefits: Use in field without internet

2. **Real-time Camera**
   - Live camera feed
   - Instant predictions
   - No upload needed
   Requires: WebRTC or getUserMedia API

3. **Progressive Web App (PWA)**
   - Install on device
   - Work offline
   - Push notifications
   Benefits: Native app experience

4. **Multilingual Support**
   - i18n (internationalization)
   - Multiple languages
   Benefits: Reach more farmers

5. **Accessibility**
   - Screen reader support
   - Keyboard navigation
   - High contrast mode
   Benefits: Usable by everyone

### Backend Improvements

1. **Caching**
   - Cache predictions (same image = instant result)
   - Redis for fast lookup
   Benefits: Faster, less compute

2. **Rate Limiting**
   - Prevent abuse
   - Limit requests per IP/user
   - Throttling

3. **API Versioning**
   - /api/v1/, /api/v2/
   - Backward compatibility
   - Gradual migration

4. **Logging and Monitoring**
   - Track all requests
   - Error tracking (Sentry)
   - Performance metrics
   Benefits: Debug issues, optimize

5. **API Documentation**
   - Already have Swagger UI
   - Add more examples
   - Usage guides

### Deployment Improvements

1. **Docker Containerization**
   - Dockerfile for backend
   - Docker Compose for full stack
   Benefits: Consistent environments

2. **CI/CD Pipeline**
   - GitHub Actions
   - Automated testing
   - Automated deployment
   Benefits: Faster, safer releases

3. **Cloud Deployment**
   - Hugging Face Spaces (16GB RAM free)
   - Google Cloud Run (auto-scaling)
   - AWS ECS (production-grade)

4. **CDN for Assets**
   - CloudFlare, AWS CloudFront
   - Fast global delivery
   - Reduced server load

### Testing

1. **Unit Tests**
   - pytest for backend
   - Jest for frontend
   - Test individual functions

2. **Integration Tests**
   - Test API endpoints
   - Test component interactions
   - Automated with CI/CD

3. **End-to-End Tests**
   - Playwright or Cypress
   - Test full user flows
   - Run before deployment

4. **Load Testing**
   - Locust or Apache JMeter
   - Test under high traffic
   - Find bottlenecks

### Business Features

1. **Treatment Recommendations**
   - Specific actions per disease
   - Product suggestions
   - Application schedule

2. **Severity Assessment**
   - Early, moderate, severe stages
   - Progression tracking
   - Intervention urgency

3. **Weather Integration**
   - Local weather data
   - Disease risk predictions
   - Preventive alerts

4. **Field Management**
   - Map orchards
   - Track locations
   - Spatial analysis

5. **Analytics Dashboard**
   - Disease trends over time
   - Most affected areas
   - Treatment effectiveness

---

## 📖 Conclusion

Congratulations! You now have a complete understanding of building an AI-powered web application from scratch.

### What You've Accomplished

**Machine Learning:**
- Downloaded and prepared a real-world dataset
- Trained a deep learning model to 95% accuracy
- Implemented advanced data augmentation
- Evaluated model performance comprehensively

**Backend Development:**
- Built a RESTful API with FastAPI
- Integrated PyTorch model for inference
- Implemented file upload and validation
- Configured CORS for cross-origin requests

**Frontend Development:**
- Created a React application with modern tools (Vite)
- Designed beautiful UI with Tailwind CSS
- Implemented drag-and-drop file uploads
- Built responsive, animated result displays

**DevOps:**
- Set up version control with Git
- Used Git LFS for large files
- Pushed to GitHub repository
- Documented entire project

### Skills You've Learned

**Technical Skills:**
- PyTorch and deep learning fundamentals
- Transfer learning and fine-tuning
- FastAPI backend development
- React frontend development
- REST API design
- Git version control
- Environment configuration
- Debugging and troubleshooting

**Soft Skills:**
- Project planning and architecture
- Problem-solving complex issues
- Reading documentation
- Systematic testing
- Technical documentation writing

### Real-World Application

This project demonstrates production-ready software engineering:
- **Modular architecture**: Easy to maintain and extend
- **Configuration management**: Environment-based settings
- **Error handling**: Graceful failures with helpful messages
- **Documentation**: Comprehensive guides for reproduction
- **Version control**: Proper Git workflow with LFS
- **Testing**: Multiple levels of validation

### Portfolio Value

This project showcases:
- **Full-stack development**: Frontend + Backend + ML
- **Modern technologies**: Latest frameworks and tools
- **Complete lifecycle**: From data to deployment
- **Real problem-solving**: Actual agricultural application
- **Professional practices**: Documentation, testing, Git

### Where to Go from Here

**Learn More:**
- Deep learning courses (fast.ai, Coursera)
- Advanced React patterns
- Backend architecture (microservices, caching)
- DevOps and deployment (Docker, Kubernetes)
- Cloud platforms (AWS, GCP, Azure)

**Extend This Project:**
- Implement improvements from Next Steps section
- Add more disease types
- Create mobile app version
- Deploy to production
- Collect real user feedback

**Build New Projects:**
- Apply these skills to other domains
- Medical imaging (X-rays, MRIs)
- Quality control (manufacturing defects)
- Wildlife monitoring (species identification)
- Food classification (nutritional analysis)

### Resources

**Documentation:**
- PyTorch: pytorch.org/docs
- FastAPI: fastapi.tiangolo.com
- React: react.dev
- Tailwind: tailwindcss.com

**Communities:**
- PyTorch Forums: discuss.pytorch.org
- FastAPI GitHub Discussions
- React Discord
- Stack Overflow

**Datasets:**
- Kaggle: kaggle.com/datasets
- Papers with Code: paperswithcode.com
- Hugging Face Datasets: huggingface.co/datasets

### Final Thoughts

Building AI applications is challenging but incredibly rewarding. You've now seen the entire process from raw data to working application. This knowledge transfers to countless other projects and domains.

The skills you've learned—data preparation, model training, API development, frontend design—are in high demand. This project demonstrates you can:
- Work with real-world data
- Build production-ready applications
- Solve practical problems with AI
- Document your work professionally

**Keep building, keep learning, and share your work with the world!**

---

**Thank you for following this guide. Happy coding! 🎉🍃**

For questions, issues, or contributions:
- GitHub: https://github.com/Gunalan183/Apple-leaf
- Kaggle: https://www.kaggle.com/gunalanadscet

---

*Last Updated: November 17, 2026*  
*Author: Gunalan*  
*License: MIT*
