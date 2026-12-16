"""
Simulation Augmentation Pipeline
Generates synthetic diseased apple leaves from healthy images using
procedural lesion synthesis (segmentation + lesion placement + FFT texture).

Outputs:
- datasets/Apple_Simulated/   ImageFolder-compatible dataset for classifier
                              training (train/{scab,rust,healthy},
                              validation/, test/ copied unchanged)
- datasets/Apple_SimPairs/    Aligned (content, target) image pairs for SCIT
                              training: content = healthy leaf,
                              target = synthetic diseased leaf
- reports/simulation_analysis/simulation_report.json
- reports/simulation_analysis/simulation_samples.png
"""

import argparse
import json
import random
import shutil
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))

try:
    from simulation.config import *
    from simulation.leaf_segmentation import LeafSegmenter
    from simulation.lesion_generator import LesionGenerator
except ImportError:
    from config import *
    from leaf_segmentation import LeafSegmenter
    from lesion_generator import LesionGenerator


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)


def generate_for_image(img_path, segmenter, generator, diseases, per_image, rng):
    """
    Generate synthetic diseased variants of one healthy image.

    Returns:
        list of (disease, PIL.Image) tuples
    """
    image = Image.open(img_path).convert('RGB')
    image_rgb = np.array(image)
    leaf_mask, _ = segmenter.segment(image)

    results = []
    for disease in diseases:
        for i in range(per_image):
            synth = generator.apply(image_rgb, leaf_mask, disease, rng)
            results.append((disease, Image.fromarray(synth)))
    return results


def save_simulated_dataset(results_by_image, output_dir):
    """Save generated diseased images into ImageFolder structure."""
    saved = {d: 0 for d in DISEASE_CLASSES}
    for img_path, variants in results_by_image:
        for disease, pil_img in variants:
            out_dir = Path(output_dir) / 'train' / disease
            out_dir.mkdir(parents=True, exist_ok=True)
            out_name = f"{disease}_sim_{img_path.stem}_{saved[disease]:03d}.jpg"
            pil_img.save(out_dir / out_name, quality=SAVE_QUALITY)
            saved[disease] += 1
    return saved


def save_pairs(results_by_image, pairs_dir):
    """
    Save aligned (content, target) pairs for SCIT training.

    Layout:
        pairs_dir/train/content/{name}.jpg   (healthy original)
        pairs_dir/train/target/{name}.jpg    (synthetic diseased)
        pairs_dir/train/labels.json          (filename -> disease)
    """
    content_dir = Path(pairs_dir) / 'train' / 'content'
    target_dir = Path(pairs_dir) / 'train' / 'target'
    content_dir.mkdir(parents=True, exist_ok=True)
    target_dir.mkdir(parents=True, exist_ok=True)

    labels = {}
    counters = {d: 0 for d in DISEASE_CLASSES}
    src_cache = {}
    for img_path, variants in results_by_image:
        for disease, pil_img in variants:
            idx = counters[disease]
            counters[disease] += 1
            name = PAIR_NAMING_PATTERN.format(
                disease=disease, original=img_path.stem, index=idx
            ) + '.jpg'

            # Content = the healthy source image (re-save as JPEG for consistency)
            if img_path not in src_cache:
                src_cache[img_path] = Image.open(img_path).convert('RGB')
            src_cache[img_path].save(content_dir / name, quality=SAVE_QUALITY)
            pil_img.save(target_dir / name, quality=SAVE_QUALITY)
            labels[name] = disease

    manifest = Path(pairs_dir) / 'train' / 'labels.json'
    with open(manifest, 'w') as f:
        json.dump(labels, f, indent=2)
    return len(labels)


def copy_healthy_and_splits(source_dir, output_dir):
    """Copy healthy class and val/test splits unchanged."""
    # Healthy originals -> simulated train set
    healthy_src = Path(source_dir) / 'train' / 'healthy'
    healthy_dst = Path(output_dir) / 'train' / 'healthy'
    healthy_dst.mkdir(parents=True, exist_ok=True)
    n_healthy = 0
    for p in healthy_src.glob('*.jpg'):
        shutil.copy2(p, healthy_dst / p.name)
        n_healthy += 1

    # Validation + test unchanged
    for split in ['validation', 'test']:
        src_split = Path(source_dir) / split
        dst_split = Path(output_dir) / split
        if not src_split.exists():
            continue
        for cls_dir in src_split.iterdir():
            if not cls_dir.is_dir():
                continue
            dst_cls = dst_split / cls_dir.name
            dst_cls.mkdir(parents=True, exist_ok=True)
            for p in cls_dir.glob('*.jpg'):
                shutil.copy2(p, dst_cls / p.name)
    return n_healthy


def save_sample_grid(results_by_image, path, max_rows=6):
    """Save a visual grid of original vs synthesized samples."""
    import matplotlib.pyplot as plt

    entries = []
    for img_path, variants in results_by_image[:max_rows]:
        entries.append((img_path.stem, Image.open(img_path).convert('RGB'), variants))
    if not entries:
        return

    n_diseases = len(DISEASE_CLASSES)
    fig, axes = plt.subplots(len(entries), 1 + n_diseases,
                             figsize=(4 * (1 + n_diseases), 4 * len(entries)))
    if len(entries) == 1:
        axes = axes.reshape(1, -1)

    titles = ['Original'] + [d.capitalize() for d in DISEASE_CLASSES]
    for i, (stem, orig, variants) in enumerate(entries):
        axes[i, 0].imshow(orig)
        axes[i, 0].set_title(stem if i == 0 else '', fontsize=8)
        axes[i, 0].axis('off')
        # variants are ordered disease-major: disease0 x per_image, disease1 x per_image
        for j, disease in enumerate(DISEASE_CLASSES):
            dvars = [v for d, v in variants if d == disease]
            im = dvars[0] if dvars else orig
            axes[i, 1 + j].imshow(im)
            axes[i, 1 + j].set_title(titles[1 + j] if i == 0 else '', fontsize=8)
            axes[i, 1 + j].axis('off')

    plt.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=120, bbox_inches='tight')
    plt.close()


def main():
    parser = argparse.ArgumentParser(description='Generate simulated diseased leaf dataset')
    parser.add_argument('--per-image', type=int, default=DEFAULT_SAMPLES_PER_IMAGE,
                        help='Diseased variants per healthy image per disease')
    parser.add_argument('--diseases', nargs='+', default=DISEASE_CLASSES,
                        choices=DISEASE_CLASSES, help='Disease classes to synthesize')
    parser.add_argument('--output', type=str, default=str(SIMULATED_DATASET),
                        help='Output dataset directory')
    parser.add_argument('--pairs-dir', type=str, default=str(PAIRS_DATASET),
                        help='Output SCIT pairs directory')
    parser.add_argument('--no-pairs', action='store_true', help='Skip SCIT pair generation')
    parser.add_argument('--no-copy-splits', action='store_true',
                        help='Skip copying healthy class and val/test splits')
    parser.add_argument('--max-images', type=int, default=0,
                        help='Limit number of source images (0 = all, for testing)')
    parser.add_argument('--seed', type=int, default=RANDOM_SEED)
    args = parser.parse_args()

    print('=' * 70)
    print('GAN-SIM-GAN: SIMULATION-BASED DATA AUGMENTATION')
    print('=' * 70)
    set_seed(args.seed)

    source_dir = SOURCE_DIR
    if not source_dir.exists():
        print(f' ERROR: Source directory not found: {source_dir}')
        print('   Run PHASE 1 dataset preparation first.')
        return

    images = sorted(source_dir.glob('*.jpg'))
    if args.max_images > 0:
        images = images[:args.max_images]
    print(f'\n Source: {source_dir}')
    print(f' Healthy images: {len(images)}')
    print(f' Diseases: {args.diseases}')
    print(f' Variants per image per disease: {args.per_image}')
    print(f' Expected synthetic images: {len(images) * args.per_image * len(args.diseases)}')

    segmenter = LeafSegmenter()
    generator = LesionGenerator()
    rng = np.random.default_rng(args.seed)

    # Generate
    print('\n Generating synthetic diseased leaves...')
    results_by_image = []
    start = time.time()

    for p in tqdm(images, desc='Synthesis'):
        try:
            variants = generate_for_image(p, segmenter, generator, args.diseases, args.per_image, rng)
            results_by_image.append((p, variants))
        except Exception as e:
            print(f'\n Failed on {p.name}: {e}')

    elapsed = time.time() - start
    total_generated = sum(len(v) for _, v in results_by_image)
    print(f'\n Generated {total_generated} images in {elapsed / 60:.1f} minutes')

    # Save simulated dataset
    output_dir = Path(args.output)
    print(f'\n Saving to {output_dir}...')
    saved = save_simulated_dataset(results_by_image, output_dir)
    for d, n in saved.items():
        print(f'   {d.capitalize()}: {n} synthetic images')

    # Save SCIT pairs
    if not args.no_pairs:
        pairs_dir = Path(args.pairs_dir)
        n_pairs = save_pairs(results_by_image, pairs_dir)
        print(f'\n Saved {n_pairs} aligned pairs to {pairs_dir}/train/')
        print('   content/ = healthy originals, target/ = synthetic diseased')

    # Copy healthy + val/test
    if not args.no_copy_splits and args.max_images == 0:
        n_healthy = copy_healthy_and_splits(source_dir.parent.parent, output_dir)
        print(f'\n Copied {n_healthy} healthy images + validation/test splits')

    # Report
    report = {
        'source_dir': str(source_dir),
        'output_dir': str(output_dir),
        'pairs_dir': str(args.pairs_dir),
        'diseases': args.diseases,
        'per_image': args.per_image,
        'source_images': len(images),
        'total_generated': total_generated,
        'by_disease': saved,
        'elapsed_seconds': elapsed,
        'seed': args.seed
    }
    report_path = REPORTS_DIR / 'simulation_report.json'
    with open(report_path, 'w') as f:
        json.dump(report, f, indent=2)
    print(f'\n Report saved: {report_path}')

    # Sample grid
    grid_path = REPORTS_DIR / 'simulation_samples.png'
    save_sample_grid(results_by_image, grid_path)
    print(f' Sample grid saved: {grid_path}')

    print('\n' + '=' * 70)
    print(' SIMULATION AUGMENTATION COMPLETED')
    print('=' * 70)
    print(f'\n Next steps:')
    print(f'   1. Train classifier on {output_dir}')
    print(f'   2. Train SCIT on {args.pairs_dir}')
    print(f'   3. Train CycleGAN on real healthy vs diseased data')
    print('=' * 70 + '\n')


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print('\n\n Interrupted by user')
    except Exception as e:
        print(f'\n\n Failed with error: {e}')
        import traceback
        traceback.print_exc()
