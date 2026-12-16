"""
Evaluation metrics for generated/synthetic leaf images.

Provides:
    - Classification metrics (accuracy, precision, recall, F1) via sklearn
    - FID (Fréchet Inception Distance) using deep features
    - MMD (Maximum Mean Discrepancy) on deep features
    - Classifier-based realism assessment (does the classifier accept
      generated images as the target disease?)
"""

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
try:
    from sklearn.metrics import (
        accuracy_score, precision_score, recall_score, f1_score,
        confusion_matrix, classification_report,
    )
    _HAS_SKLEARN = True
except ImportError:
    _HAS_SKLEARN = False


def _fallback_metrics(y_true, y_pred, n_classes):
    """Minimal sklearn-free metrics: accuracy, macro P/R/F1, confusion matrix."""
    y_true = np.asarray(y_true); y_pred = np.asarray(y_pred)
    cm = np.zeros((n_classes, n_classes), dtype=int)
    for t, p in zip(y_true, y_pred):
        if 0 <= t < n_classes and 0 <= p < n_classes:
            cm[t, p] += 1
    acc = float((y_true == y_pred).mean()) if len(y_true) else 0.0

    prec, rec, f1 = [], [], []
    for c in range(n_classes):
        tp = cm[c, c]
        fp = cm[:, c].sum() - tp
        fn = cm[c, :].sum() - tp
        p = tp / (tp + fp) if (tp + fp) else 0.0
        r = tp / (tp + fn) if (tp + fn) else 0.0
        prec.append(p); rec.append(r)
        f1.append(2 * p * r / (p + r) if (p + r) else 0.0)
    return {
        'accuracy': acc,
        'precision': float(np.mean(prec)),
        'recall': float(np.mean(rec)),
        'f1_score': float(np.mean(f1)),
        'per_class': {'precision': prec, 'recall': rec, 'f1': f1},
        'confusion_matrix': cm,
    }


try:
    from evaluation.config import *
except ImportError:
    pass

from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def get_eval_transform(image_size=224):
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


class ImageFolderDataset(Dataset):
    """Simple image dataset from a flat directory (or class subdirs)."""

    def __init__(self, root, transform=None, max_images=0):
        self.root = Path(root)
        self.transform = transform or get_eval_transform()
        files = sorted(self.root.glob('*.jpg')) + sorted(self.root.glob('*.png'))
        if max_images > 0:
            files = files[:max_images]
        if not files:
            raise FileNotFoundError(f'No images found in {self.root}')
        self.files = files

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        img = Image.open(self.files[idx]).convert('RGB')
        return self.transform(img), self.files[idx].name


# ----------------------------------------------------------------------
# Deep feature extractor for FID / MMD
# ----------------------------------------------------------------------

class InceptionFeatureExtractor(nn.Module):
    """
    Feature extractor for FID/MMD.
    Tries InceptionV3 (FID standard), falls back to ResNet50 features.
    """

    def __init__(self, device='cpu'):
        super().__init__()
        self.device = device
        self.use_inception = False
        try:
            from torchvision import models
            self.net = models.inception_v3(weights=models.Inception_V3_Weights.IMAGENET1K_V1,
                                           transform_input=False, aux_logits=False)
            # Replace fc with identity -> pool features
            self.net.fc = nn.Identity()
            self.net.eval()
            for p in self.net.parameters():
                p.requires_grad = False
            self.feature_dim = 2048
            self.use_inception = True
        except Exception:
            from torchvision import models
            resnet = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
            self.net = nn.Sequential(*list(resnet.children())[:-1])
            self.net.eval()
            for p in self.net.parameters():
                p.requires_grad = False
            self.feature_dim = 2048

        self.to(device)

    @torch.no_grad()
    def forward(self, x):
        feat = self.net(x)
        if self.use_inception:
            # inception returns (B, 2048, 1, 1) after avgpool
            feat = feat.flatten(1)
        else:
            feat = feat.flatten(1)
        return feat


def compute_fid(real_dir, gen_dir, device='cpu', batch_size=32, max_images=1000):
    """
    Compute Fréchet Inception Distance between real and generated images.
    Returns (fid_score, {'mean_real': ..., 'cov_real': ...}) or None on failure.
    """
    try:
        extractor = InceptionFeatureExtractor(device=device)
        transform = get_eval_transform()

        real_ds = ImageFolderDataset(real_dir, transform, max_images)
        gen_ds = ImageFolderDataset(gen_dir, transform, max_images)

        real_loader = DataLoader(real_ds, batch_size=batch_size, shuffle=False, num_workers=0)
        gen_loader = DataLoader(gen_ds, batch_size=batch_size, shuffle=False, num_workers=0)

        real_feats, gen_feats = [], []
        for imgs, _ in real_loader:
            real_feats.append(extractor(imgs.to(device)).cpu().numpy())
        for imgs, _ in gen_loader:
            gen_feats.append(extractor(imgs.to(device)).cpu().numpy())

        real_feats = np.concatenate(real_feats)
        gen_feats = np.concatenate(gen_feats)

        mu1, sigma1 = real_feats.mean(axis=0), np.cov(real_feats, rowvar=False)
        mu2, sigma2 = gen_feats.mean(axis=0), np.cov(gen_feats, rowvar=False)

        # FID = ||mu1-mu2||^2 + Tr(sigma1 + sigma2 - 2*sqrt(sigma1*sigma2))
        diff = mu1 - mu2
        covmean, _ = linalg_sqrtm(sigma1.dot(sigma2))
        fid = diff.dot(diff) + np.trace(sigma1 + sigma2 - 2 * covmean)
        return float(np.real(fid))
    except Exception as e:
        print(f'FID computation failed: {e}')
        return None


def linalg_sqrtm(matrix):
    """Matrix square root via scipy, with eigenvalue fallback."""
    try:
        from scipy.linalg import sqrtm
        return sqrtm(matrix), None
    except Exception:
        # Fallback: eigen decomposition
        eigvals, eigvecs = np.linalg.eigh(matrix)
        eigvals = np.maximum(eigvals, 0)
        return eigvecs.dot(np.diag(np.sqrt(eigvals))).dot(eigvecs.T), None


def compute_mmd(real_dir, gen_dir, device='cpu', batch_size=32, max_images=500):
    """
    Maximum Mean Discrepancy (RBF kernel) between deep features of
    real and generated images. Lower is better (0 = identical).
    """
    try:
        extractor = InceptionFeatureExtractor(device=device)
        transform = get_eval_transform()

        def extract(ds):
            loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
            feats = []
            for imgs, _ in loader:
                feats.append(extractor(imgs.to(device)).cpu().numpy())
            return np.concatenate(feats)

        real_feats = extract(ImageFolderDataset(real_dir, transform, max_images))
        gen_feats = extract(ImageFolderDataset(gen_dir, transform, max_images))

        # Subsample to keep kernel matrix manageable
        max_n = 500
        if len(real_feats) > max_n:
            idx = np.random.choice(len(real_feats), max_n, replace=False)
            real_feats = real_feats[idx]
        if len(gen_feats) > max_n:
            idx = np.random.choice(len(gen_feats), max_n, replace=False)
            gen_feats = gen_feats[idx]

        return float(rbf_mmd2(real_feats, gen_feats))
    except Exception as e:
        print(f'MMD computation failed: {e}')
        return None


def rbf_mmd2(x, y, sigmas=None):
    """Unbiased-ish MMD^2 with multi-bandwidth RBF kernel."""
    if sigmas is None:
        dists = np.linalg.norm(x[: min(100, len(x))] - y[: min(100, len(y))], axis=1)
        med = np.median(dists[dists > 0]) if np.any(dists > 0) else 1.0
        sigmas = [med / 2, med, med * 2]

    mmd2 = 0.0
    for sigma in sigmas:
        kxx = rbf_kernel(x, x, sigma).mean()
        kyy = rbf_kernel(y, y, sigma).mean()
        kxy = rbf_kernel(x, y, sigma).mean()
        mmd2 += kxx + kyy - 2 * kxy
    return mmd2 / len(sigmas)


def rbf_kernel(x, y, sigma):
    """RBF kernel matrix K(x,y) = exp(-||x-y||^2 / (2*sigma^2))."""
    x_norm = (x ** 2).sum(axis=1, keepdims=True)
    y_norm = (y ** 2).sum(axis=1, keepdims=True)
    dist2 = np.maximum(x_norm + y_norm.T - 2 * x.dot(y.T), 0)
    return np.exp(-dist2 / (2 * sigma ** 2))


# ----------------------------------------------------------------------
# Classifier-based realism assessment
# ----------------------------------------------------------------------

def assess_classifier_realism(gen_dir, classifier, class_names, device='cpu',
                              batch_size=32, max_images=0):
    """
    Run the trained disease classifier on generated images.
    Reports predicted-class distribution and mean confidence.
    A good generator produces images classified as the intended disease.
    """
    ds = ImageFolderDataset(gen_dir, get_eval_transform(), max_images)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)

    classifier.eval()
    preds, probs = [], []
    with torch.no_grad():
        for imgs, _ in loader:
            imgs = imgs.to(device)
            out = classifier(imgs)
            p = F.softmax(out, dim=1)
            preds.extend(p.argmax(1).cpu().numpy())
            probs.extend(p.max(1).values.cpu().numpy())

    preds = np.array(preds)
    probs = np.array(probs)

    distribution = {}
    for i, name in enumerate(class_names):
        distribution[name] = {
            'count': int((preds == i).sum()),
            'pct': float((preds == i).mean() * 100),
        }

    return {
        'predicted_distribution': distribution,
        'mean_confidence': float(probs.mean()),
        'median_confidence': float(np.median(probs)),
        'total_images': int(len(preds)),
    }


# ----------------------------------------------------------------------
# Aggregate evaluation
# ----------------------------------------------------------------------

def evaluate_generated(real_dir, gen_dir, device='cpu', batch_size=32,
                       max_images=500, classifier=None, class_names=None):
    """
    Full evaluation of a generated image directory against real data.
    Returns a dict with FID, MMD, and (optional) classifier realism.
    """
    results = {}
    print(f'\nEvaluating generated images: {gen_dir}')
    print(f'   vs real reference: {real_dir}')

    fid = compute_fid(real_dir, gen_dir, device, batch_size, max_images)
    results['fid'] = fid
    print(f'   FID: {fid if fid is not None else "N/A"}')

    mmd = compute_mmd(real_dir, gen_dir, device, batch_size, min(max_images, 500))
    results['mmd'] = mmd
    print(f'   MMD: {mmd if mmd is not None else "N/A"}')

    if classifier is not None and class_names is not None:
        realism = assess_classifier_realism(gen_dir, classifier, class_names, device,
                                            batch_size, max_images)
        results['classifier_realism'] = realism
        print(f'   Classifier mean confidence: {realism["mean_confidence"]:.3f}')
        for name, d in realism['predicted_distribution'].items():
            print(f'      {name}: {d["count"]} ({d["pct"]:.1f}%)')

    return results
