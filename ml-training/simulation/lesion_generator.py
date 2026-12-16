"""
Lesion Generator
Synthesizes disease lesions on segmented apple leaves.

Technique (per GAN-Sim-GAN research approach):
- Skeleton/distance-transform guided lesion placement
- FFT-filtered noise for realistic lesion texture
- Two-tone pustule rendering for rust, irregular blobs for scab
- Gaussian-smoothed alpha blending onto the leaf
"""

import sys
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).parent.parent))

try:
    from simulation.config import DISEASE_PARAMS, LESION_SYNTHESIS
except ImportError:
    from config import DISEASE_PARAMS, LESION_SYNTHESIS


class LesionGenerator:
    """
    Generates synthetic disease lesions and composites them onto leaf images.
    """

    def __init__(self, disease_params=None, synth_params=None):
        self.params = disease_params or DISEASE_PARAMS
        self.synth = synth_params or LESION_SYNTHESIS

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def apply(self, image_rgb, leaf_mask, disease, rng=None):
        """
        Synthesize a diseased version of an image.

        Args:
            image_rgb: numpy array (H, W, 3) uint8 RGB
            leaf_mask: numpy array (H, W) uint8, 255 = leaf
            disease: 'scab' or 'rust'
            rng: numpy Generator (created from default seed if None)

        Returns:
            numpy array (H, W, 3) uint8 RGB with lesions applied
        """
        if rng is None:
            rng = np.random.default_rng()

        lesion_mask = self.generate_mask(leaf_mask, disease, rng)
        if lesion_mask.max() == 0:
            return image_rgb.copy()

        texture = self._synthesize_texture(lesion_mask.shape[:2], disease, rng)
        return self._blend(image_rgb, lesion_mask, texture, disease)

    def generate_mask(self, leaf_mask, disease, rng):
        """
        Generate a binary lesion mask restricted to the leaf region.

        Args:
            leaf_mask: uint8 (H, W), 255 = leaf
            disease: disease class name
            rng: numpy Generator

        Returns:
            uint8 (H, W), 255 = lesion
        """
        cfg = self.params[disease]
        leaf = (leaf_mask > 0).astype(np.uint8) * 255
        h, w = leaf.shape

        # Distance transform: keeps lesions away from leaf edges
        dist = cv2.distanceTransform(leaf, cv2.DIST_L2, 5)

        if cfg.get('clustered'):
            mask = self._rust_pustules(leaf, dist, cfg, rng)
        else:
            mask = self._scab_lesions(leaf, dist, cfg, rng)

        # Restrict strictly to leaf interior
        mask = cv2.bitwise_and(mask, leaf)

        # Coverage control: retry with fewer lesions if too much coverage
        leaf_area = max(cv2.countNonZero(leaf), 1)
        cov_lo, cov_hi = cfg['coverage']
        for _ in range(3):
            cov = cv2.countNonZero(mask) / leaf_area
            if cov_lo <= cov <= cov_hi * 1.5:
                break
            mask = self._reduce_mask(mask, leaf, cov_hi * leaf_area, rng)

        return mask

    # ------------------------------------------------------------------
    # Lesion mask generation
    # ------------------------------------------------------------------

    def _valid_points(self, dist, min_dist, rng, max_points=4000):
        """Sample random points inside leaf at least min_dist from edge."""
        ys, xs = np.where(dist > min_dist)
        if len(ys) == 0:
            ys, xs = np.where(dist > 0)
        if len(ys) == 0:
            return np.empty((0, 2), dtype=np.int32)
        idx = rng.choice(len(ys), size=min(max_points, len(ys)), replace=False)
        return np.stack([xs[idx], ys[idx]], axis=1)

    def _scab_lesions(self, leaf, dist, cfg, rng):
        """Irregular dark scab lesions via random-walk cluster growth."""
        h, w = leaf.shape
        mask = np.zeros((h, w), dtype=np.uint8)
        n_lo, n_hi = cfg['num_lesions']
        r_lo, r_hi = cfg['lesion_radius']
        min_dist = r_lo

        points = self._valid_points(dist, min_dist, rng)
        if len(points) == 0:
            return mask

        n_lesions = int(rng.integers(n_lo, n_hi + 1))
        centers = points[rng.choice(len(points), size=min(n_lesions, len(points)), replace=False)]

        irr = cfg['irregularity']
        for cx, cy in centers:
            radius = int(rng.integers(r_lo, r_hi + 1))
            # Random walk blob: scatter points around center with jitter
            n_steps = int(radius * rng.uniform(2.5, 4.0))
            angles = rng.uniform(0, 2 * np.pi, n_steps)
            dists = radius * rng.uniform(0.0, 1.0, n_steps) ** (1.0 / (1.0 + irr))
            px = cx + dists * np.cos(angles)
            py = cy + dists * np.sin(angles)
            step_r = max(1, int(radius * rng.uniform(0.15, 0.3)))
            for x, y in zip(px.astype(int), py.astype(int)):
                if 0 <= x < w and 0 <= y < h:
                    cv2.circle(mask, (x, y), step_r, 255, -1)

        # Soften edges slightly for organic look
        mask = cv2.GaussianBlur(mask, (5, 5), 0)
        return (mask > 100).astype(np.uint8) * 255

    def _rust_pustules(self, leaf, dist, cfg, rng):
        """Clusters of small orange-rust pustules."""
        h, w = leaf.shape
        mask = np.zeros((h, w), dtype=np.uint8)
        n_lo, n_hi = cfg['num_lesions']
        r_lo, r_hi = cfg['lesion_radius']
        min_dist = r_hi + 1

        points = self._valid_points(dist, min_dist, rng)
        if len(points) == 0:
            return mask

        n_pustules = int(rng.integers(n_lo, n_hi + 1))
        # Form clusters: pick fewer centers, scatter pustules around them
        n_clusters = max(2, n_pustules // 6)
        cluster_centers = points[rng.choice(len(points), size=min(n_clusters, len(points)), replace=False)]

        spread = int(rng.integers(15, 40))
        pustules_per_cluster = max(3, n_pustules // n_clusters)

        for cx, cy in cluster_centers:
            for _ in range(pustules_per_cluster):
                angle = rng.uniform(0, 2 * np.pi)
                rad = rng.uniform(0, spread)
                px = int(cx + rad * np.cos(angle))
                py = int(cy + rad * np.sin(angle))
                r = int(rng.integers(r_lo, r_hi + 1))
                if 0 <= px < w and 0 <= py < h and dist[py, px] > r:
                    cv2.circle(mask, (px, py), r, 255, -1)

        return mask

    def _reduce_mask(self, mask, leaf, max_area, rng):
        """Erode lesion mask until coverage is under max_area."""
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        out = mask.copy()
        while cv2.countNonZero(out) > max_area:
            out = cv2.erode(out, kernel, iterations=1)
            if cv2.countNonZero(out) == 0:
                return np.zeros_like(mask)
        # Randomly drop some components for variety
        n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(out, connectivity=8)
        if n_labels > 2:
            keep = rng.random(n_labels - 1) > 0.15
            drop = np.where(~keep)[0] + 1
            out[np.isin(labels, drop)] = 0
        return out

    # ------------------------------------------------------------------
    # Texture synthesis (FFT-filtered noise)
    # ------------------------------------------------------------------

    def _fft_noise(self, shape, rng):
        """Generate band-limited noise texture via FFT filtering."""
        h, w = shape
        fh, fw = self.synth['fft_size']
        noise = rng.standard_normal((fh, fw)).astype(np.float32)

        F = np.fft.fft2(noise)
        fy = np.fft.fftfreq(fh)[:, None]
        fx = np.fft.fftfreq(fw)[None, :]
        freq = np.sqrt(fx ** 2 + fy ** 2)

        lo = self.synth['fft_low_cutoff']
        hi = self.synth['fft_high_cutoff']
        filt = ((freq >= lo) & (freq <= hi)).astype(np.float32)
        filt = ndimage.gaussian_filter(filt, sigma=0.05)

        tex = np.real(np.fft.ifft2(F * filt))
        tex = cv2.resize(tex, (w, h), interpolation=cv2.INTER_CUBIC)
        tmin, tmax = tex.min(), tex.max()
        if tmax - tmin > 1e-6:
            tex = (tex - tmin) / (tmax - tmin)
        return tex.astype(np.float32)

    def _synthesize_texture(self, shape, disease, rng):
        """Build an RGB lesion texture image tinted per disease."""
        cfg = self.params[disease]
        h, w = shape

        # Two noise fields -> two-tone color variation
        n1 = self._fft_noise(shape, rng)
        n2 = self._fft_noise(shape, rng)

        c1 = np.array(cfg['color'], dtype=np.float32) / 255.0
        c2 = np.array(cfg['color_alt'], dtype=np.float32) / 255.0

        # Mix colors by noise; add contrast
        mix = np.clip(n2 * 1.5 - 0.25, 0, 1)[..., None]
        base = c1 * (1 - mix) + c2 * mix

        contrast = self.synth['texture_contrast']
        variation = (n1 - 0.5) * contrast
        tex = np.clip(base + variation[..., None], 0, 1)
        return (tex * 255).astype(np.uint8)

    # ------------------------------------------------------------------
    # Compositing
    # ------------------------------------------------------------------

    def _blend(self, image_rgb, lesion_mask, texture, disease):
        """Composite lesion texture onto the image with feathered edges."""
        sigma = self.synth['edge_feather_sigma']
        k = int(sigma * 6) | 1
        soft = cv2.GaussianBlur(lesion_mask.astype(np.float32) / 255.0, (k, k), sigma)

        alpha = np.clip(soft * self.synth['blend_alpha'], 0, 1)[..., None]

        # Slight darkening of leaf tissue under lesions
        darkened = image_rgb.astype(np.float32) * self.synth['darken_factor']
        out = image_rgb.astype(np.float32) * (1 - alpha) + darkened * alpha * 0.4 + \
              texture.astype(np.float32) * alpha * 0.6

        # Ensure result stays in valid leaf-looking range
        return np.clip(out, 0, 255).astype(np.uint8)


def synthesize_diseased(image_rgb, leaf_mask, disease, rng=None):
    """Convenience one-shot function."""
    gen = LesionGenerator()
    return gen.apply(image_rgb, leaf_mask, disease, rng)


if __name__ == '__main__':
    # Self-test: synthesize lesions on sample healthy images
    import matplotlib.pyplot as plt
    from PIL import Image
    from simulation.leaf_segmentation import LeafSegmenter
    from simulation.config import SOURCE_DIR

    seg = LeafSegmenter()
    gen = LesionGenerator()
    rng = np.random.default_rng(42)

    samples = sorted(SOURCE_DIR.glob('*.jpg'))[:2]
    diseases = ['scab', 'rust']

    rows = []
    for p in samples:
        img = np.array(Image.open(p).convert('RGB'))
        mask, _ = seg.segment(img)
        row = [img]
        for d in diseases:
            row.append(gen.apply(img, mask, d, rng))
        rows.append(row)

    fig, axes = plt.subplots(len(rows), 1 + len(diseases), figsize=(5 * (1 + len(diseases)), 5 * len(rows)))
    if len(rows) == 1:
        axes = axes.reshape(1, -1)
    titles = ['Original'] + [d.capitalize() for d in diseases]
    for i, row in enumerate(rows):
        for j, im in enumerate(row):
            axes[i, j].imshow(im)
            axes[i, j].set_title(titles[j] if i == 0 else '')
            axes[i, j].axis('off')

    plt.tight_layout()
    out = Path(__file__).parent.parent / 'reports' / 'simulation_analysis' / 'lesion_test.png'
    plt.savefig(out, dpi=150, bbox_inches='tight')
    print(f'Saved lesion test: {out}')
