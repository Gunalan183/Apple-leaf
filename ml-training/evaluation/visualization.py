"""
Visualization utilities for generated image evaluation.
Side-by-side comparisons, metric charts, and distribution plots.
"""

import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


def load_sample_images(directory, n=8, seed=42):
    """Load n random images from a directory."""
    d = Path(directory)
    files = sorted(d.glob('*.jpg')) + sorted(d.glob('*.png'))
    if not files:
        return []
    rng = random.Random(seed)
    selected = rng.sample(files, min(n, len(files)))
    return [(p.name, Image.open(p).convert('RGB')) for p in selected]


def plot_comparison_grid(real_dir, gen_dir, save_path, n=8, title=None):
    """
    Side-by-side grid: real images (left) vs generated images (right).
    """
    real = load_sample_images(real_dir, n)
    gen = load_sample_images(gen_dir, n)

    if not real or not gen:
        print('Not enough images for comparison grid')
        return None

    n = min(len(real), len(gen))
    fig, axes = plt.subplots(n, 2, figsize=(8, 4 * n))
    if n == 1:
        axes = axes.reshape(1, -1)

    for i in range(n):
        axes[i, 0].imshow(real[i][1]); axes[i, 0].set_title(f'Real: {real[i][0]}'); axes[i, 0].axis('off')
        axes[i, 1].imshow(gen[i][1]); axes[i, 1].set_title(f'Generated: {gen[i][0]}'); axes[i, 1].axis('off')

    if title:
        fig.suptitle(title, fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    return save_path


def plot_triplet_grid(content_paths, generated_paths, reference_paths=None, save_path=None, n=8):
    """
    Triplet comparison: original content | generated | style reference.
    Useful for SCIT/CycleGAN output inspection.
    """
    n = min(n, len(content_paths), len(generated_paths))
    cols = 3 if reference_paths else 2
    fig, axes = plt.subplots(n, cols, figsize=(4 * cols, 4 * n))
    if n == 1:
        axes = axes.reshape(1, -1)

    titles = ['Content', 'Generated'] + (['Reference'] if reference_paths else [])
    for i in range(n):
        for j, (paths, title) in enumerate([(content_paths, 'Content'),
                                           (generated_paths, 'Generated')] +
                                          ([(reference_paths, 'Reference')] if reference_paths else [])):
            img = Image.open(paths[i]).convert('RGB').resize((224, 224))
            axes[i, j].imshow(img)
            axes[i, j].set_title(titles[j] if i == 0 else '', fontsize=10)
            axes[i, j].axis('off')

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    return fig


def plot_metric_bars(metrics_dict, save_path, title='Generation Quality Metrics'):
    """
    Bar chart comparing metric values (FID, MMD, confidence, etc.).
    Lower is better for FID/MMD; higher for confidence.
    """
    names = list(metrics_dict.keys())
    values = [metrics_dict[k] for k in names]

    fig, ax = plt.subplots(figsize=(8, 5))
    colors = ['#3b82f6' if 'fid' not in n.lower() and 'mmd' not in n.lower() else '#ef4444'
              for n in names]
    ax.bar(names, values, color=colors, alpha=0.8)

    for i, v in enumerate(values):
        ax.text(i, v, f'{v:.3f}', ha='center', va='bottom', fontsize=10)

    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.set_ylabel('Score')
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    return save_path


def plot_class_distribution(classification_results, save_path, title='Predicted Class Distribution'):
    """
    Pie/bar chart of classifier predictions on generated images.
    classification_results: dict from assess_classifier_realism()['predicted_distribution']
    """
    names = list(classification_results.keys())
    counts = [classification_results[n]['count'] for n in names]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    ax1.pie(counts, labels=[n.capitalize() for n in names], autopct='%1.1f%%',
            colors=['#22c55e', '#f59e0b', '#3b82f6'][:len(names)])
    ax1.set_title('Predicted Class Distribution')

    ax2.bar([n.capitalize() for n in names], counts, color='#3b82f6', alpha=0.8)
    ax2.set_title('Counts')
    ax2.set_ylabel('Images')

    fig.suptitle(title, fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    return save_path


def save_evaluation_summary(results, save_path):
    """Save evaluation results dict as formatted text report."""
    lines = ['=' * 60, 'GENERATED IMAGE EVALUATION REPORT', '=' * 60, '']
    for key, value in results.items():
        lines.append(f'{key.upper()}:')
        if isinstance(value, dict):
            for k, v in value.items():
                if isinstance(v, dict):
                    lines.append(f'  {k}:')
                    for kk, vv in v.items():
                        lines.append(f'    {kk}: {vv}')
                else:
                    lines.append(f'  {k}: {v}')
        else:
            lines.append(f'  {value}')
        lines.append('')
    lines.append('=' * 60)

    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    with open(save_path, 'w') as f:
        f.write('\n'.join(lines))
    return save_path
