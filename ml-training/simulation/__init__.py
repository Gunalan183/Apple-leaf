"""
GAN-Sim-GAN Simulation Module
PHASE 3/4: Physics-based disease synthesis on healthy apple leaves

Generates synthetic diseased leaf images by:
1. Segmenting the leaf region from the background
2. Placing disease lesions using skeleton/distance-transform guidance
3. Synthesizing lesion texture with FFT-filtered noise
4. Blending lesions with Gaussian-smoothed alpha masks
"""

from .config import *
from .leaf_segmentation import LeafSegmenter
from .lesion_generator import LesionGenerator

__all__ = [
    'LeafSegmenter',
    'LesionGenerator',
]
