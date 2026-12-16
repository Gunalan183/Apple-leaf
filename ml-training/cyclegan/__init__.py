"""
GAN-Sim-GAN CycleGAN Module
PHASE 4: Unpaired image-to-image translation (healthy <-> diseased leaves)

Trains a CycleGAN to translate between healthy and diseased apple leaf
domains, generating realistic synthetic training samples.
"""

from .config import *
from .generators import ResNetGenerator
from .discriminators import PatchDiscriminator

__all__ = [
    'ResNetGenerator',
    'PatchDiscriminator',
]
