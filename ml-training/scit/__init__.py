"""
GAN-Sim-GAN SCIT Module
PHASE 4: Style-Consistent Image Translation

Mask-guided encoder-decoder that translates healthy apple leaves into
diseased variants while preserving leaf structure (content) and applying
disease appearance (style). Uses VGG19 perceptual and Gram-matrix style
losses for training.
"""

from .config import *
from .encoder import ContentEncoder, StyleEncoder
from .decoder import SCITDecoder, SCITModel

__all__ = [
    'ContentEncoder',
    'StyleEncoder',
    'SCITDecoder',
    'SCITModel',
]
