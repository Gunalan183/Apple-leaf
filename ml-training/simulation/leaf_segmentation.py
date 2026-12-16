"""
Leaf Segmentation
Isolates the leaf region from the image background using HSV color
thresholding, morphological cleanup, and largest-contour selection.
"""

import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent.parent))

try:
    from simulation.config import SEGMENTATION, IMAGE_SIZE
except ImportError:
    from config import SEGMENTATION, IMAGE_SIZE


class LeafSegmenter:
    """
    Segments apple leaf pixels from background.

    Primary method: HSV green threshold + morphology + largest contour.
    Fallback: centered ellipse covering most of the frame.
    """

    def __init__(self, config=None):
        self.cfg = config or SEGMENTATION
        self.lower = np.array(self.cfg['hsv_lower'], dtype=np.uint8)
        self.upper = np.array(self.cfg['hsv_upper'], dtype=np.uint8)
        k = self.cfg['morph_kernel_size']
        self.kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))

    def segment(self, image):
        """
        Segment leaf from an image.

        Args:
            image: PIL Image or numpy array (H, W, 3) RGB uint8

        Returns:
            tuple: (mask, bbox)
                mask: uint8 array (H, W), 255 = leaf, 0 = background
                bbox: (x, y, w, h) bounding box of leaf region, or None
        """
        if isinstance(image, Image.Image):
            image = np.array(image.convert('RGB'))
        image = np.asarray(image)
        if image.ndim == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)

        mask = self._segment_hsv(image)
        bbox = self._largest_contour_bbox(mask)

        # Reject tiny segmentations -> fallback ellipse
        if bbox is not None:
            area_ratio = cv2.countNonZero(mask) / (mask.shape[0] * mask.shape[1])
            if area_ratio < self.cfg['min_leaf_area_ratio']:
                mask, bbox = self._fallback_mask(image.shape[:2])
        else:
            mask, bbox = self._fallback_mask(image.shape[:2])

        # Optional GrabCut refinement
        if self.cfg.get('use_grabcut_refine') and bbox is not None:
            mask = self._refine_grabcut(image, mask, bbox)

        return mask, bbox

    def _segment_hsv(self, image_rgb):
        """HSV green thresholding pipeline."""
        hsv = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2HSV)
        mask = cv2.inRange(hsv, self.lower, self.upper)

        # Clean up: open (remove specks) then close (fill gaps)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.kernel, iterations=2)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.kernel, iterations=3)

        return mask

    def _largest_contour_bbox(self, mask):
        """Keep only the largest connected component; return its bbox."""
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None

        largest = max(contours, key=cv2.contourArea)
        clean = np.zeros_like(mask)
        cv2.drawContours(clean, [largest], -1, 255, thickness=cv2.FILLED)

        # Fill holes inside the leaf
        contours_fill, _ = cv2.findContours(clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours_fill:
            filled = np.zeros_like(mask)
            cv2.drawContours(filled, contours_fill, -1, 255, thickness=cv2.FILLED)
            # Fill interior holes via flood fill from border
            flood = filled.copy()
            h, w = flood.shape
            ff_mask = np.zeros((h + 2, w + 2), np.uint8)
            cv2.floodFill(flood, ff_mask, (0, 0), 128)
            holes = np.where(flood == 0, 255, 0).astype(np.uint8)
            clean = cv2.bitwise_or(clean, holes)

        # Write back into original mask array
        mask[:] = clean
        x, y, w, h = cv2.boundingRect(largest)
        return (x, y, w, h)

    def _fallback_mask(self, shape):
        """Centered ellipse fallback when color segmentation fails."""
        h, w = shape
        mask = np.zeros((h, w), dtype=np.uint8)
        center = (w // 2, h // 2)
        axes = (int(w * 0.42), int(h * 0.40))
        cv2.ellipse(mask, center, axes, 0, 0, 360, 255, -1)
        mask = cv2.GaussianBlur(mask, (self.cfg['morph_kernel_size'] * 2 + 1,) * 2, 0)
        mask = (mask > 127).astype(np.uint8) * 255
        x, y = center[0] - axes[0], center[1] - axes[1]
        return mask, (x, y, axes[0] * 2, axes[1] * 2)

    def _refine_grabcut(self, image_rgb, mask, bbox):
        """Optional GrabCut refinement around the detected leaf."""
        x, y, w, h = bbox
        pad = 10
        x0, y0 = max(0, x - pad), max(0, y - pad)
        x1, y1 = min(image_rgb.shape[1], x + w + pad), min(image_rgb.shape[0], y + h + pad)
        roi = image_rgb[y0:y1, x0:x1]

        bgd = np.zeros((1, 65), np.float64)
        fgd = np.zeros((1, 65), np.float64)
        try:
            cv2.grabCut(roi, mask[y0:y1, x0:x1].copy(), None, bgd, fgd, 3, cv2.GC_INIT_WITH_MASK)
            refined = np.where((mask[y0:y1, x0:x1] == cv2.GC_FGD) | (mask[y0:y1, x0:x1] == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
            out = np.zeros_like(mask)
            out[y0:y1, x0:x1] = refined
            return out
        except cv2.error:
            return mask


def segment_batch(images, segmenter=None):
    """
    Convenience: segment a list of PIL images.

    Args:
        images: iterable of PIL Images or arrays
        segmenter: LeafSegmenter instance (created if None)

    Returns:
        list of (mask, bbox) tuples
    """
    seg = segmenter or LeafSegmenter()
    return [seg.segment(img) for img in images]


if __name__ == '__main__':
    # Self-test on a sample healthy image
    import matplotlib.pyplot as plt

    try:
        from simulation.config import SOURCE_DIR as SRC
    except ImportError:
        from config import SOURCE_DIR as SRC

    samples = sorted(SRC.glob('*.jpg'))[:3]
    if not samples:
        print('No sample images found')
        sys.exit(0)

    seg = LeafSegmenter()
    fig, axes = plt.subplots(len(samples), 3, figsize=(12, 4 * len(samples)))
    if len(samples) == 1:
        axes = axes.reshape(1, -1)

    for i, p in enumerate(samples):
        img = Image.open(p).convert('RGB')
        mask, bbox = seg.segment(img)
        overlay = np.array(img).copy()
        overlay[mask == 0] = (overlay[mask == 0] * 0.3).astype(np.uint8)

        axes[i, 0].imshow(img); axes[i, 0].set_title(p.name); axes[i, 0].axis('off')
        axes[i, 1].imshow(mask, cmap='gray'); axes[i, 1].set_title('Leaf mask'); axes[i, 1].axis('off')
        axes[i, 2].imshow(overlay); axes[i, 2].set_title(f'Overlay bbox={bbox}'); axes[i, 2].axis('off')

    plt.tight_layout()
    out = Path(__file__).parent.parent / 'reports' / 'simulation_analysis' / 'segmentation_test.png'
    plt.savefig(out, dpi=150, bbox_inches='tight')
    print(f'Saved segmentation test: {out}')
