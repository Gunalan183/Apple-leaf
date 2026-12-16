"""
Simulation Configuration
Controls procedural disease synthesis parameters
"""

from pathlib import Path

# Directories
BASE_DIR = Path(__file__).resolve().parent.parent
ORIGINAL_DATASET = BASE_DIR / "datasets" / "Apple"
ORIGINAL_AUGMENTED = BASE_DIR / "datasets" / "Apple_Augmented"
SIMULATED_DATASET = BASE_DIR / "datasets" / "Apple_Simulated"
PAIRS_DATASET = BASE_DIR / "datasets" / "Apple_SimPairs"
REPORTS_DIR = BASE_DIR / "reports" / "simulation_analysis"

# Create directories
SIMULATED_DATASET.mkdir(parents=True, exist_ok=True)
PAIRS_DATASET.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

# Source data: healthy leaves used as synthesis base
SOURCE_SPLIT = "train"
SOURCE_CLASS = "healthy"
SOURCE_DIR = ORIGINAL_DATASET / SOURCE_SPLIT / SOURCE_CLASS

# Disease classes to synthesize (healthy stays real)
DISEASE_CLASSES = ['scab', 'rust']

# Output structure
OUTPUT_TRAIN_DIR = SIMULATED_DATASET / "train"
PAIRS_TRAIN_DIR = PAIRS_DATASET / "train"

# Per-disease lesion appearance parameters
# Colors are RGB tuples in [0, 255]
DISEASE_PARAMS = {
    'scab': {
        # Apple scab: dark olive-green to black velvety lesions, fewer but larger
        'color': (74, 93, 35),          # dark olive green
        'color_alt': (60, 60, 45),      # dark brown-black
        'num_lesions': (3, 8),          # lesion count range
        'lesion_radius': (12, 45),      # lesion radius range (px at 224 scale)
        'irregularity': 0.6,            # edge irregularity (0=round, 1=very irregular)
        'coverage': (0.02, 0.15),       # fraction of leaf area covered
        'clustered': False,
        'description': 'Dark olive-green to black scabby lesions'
    },
    'rust': {
        # Apple rust: bright orange-rust colored pustules, many small spots
        'color': (199, 91, 18),         # orange-rust
        'color_alt': (224, 123, 57),    # lighter orange
        'num_lesions': (15, 40),        # many small pustules
        'lesion_radius': (2, 8),        # small pustule radius
        'irregularity': 0.3,
        'coverage': (0.05, 0.30),
        'clustered': True,              # pustules cluster in groups
        'description': 'Bright orange-rust colored pustules'
    },
}

# Leaf Segmentation Parameters
SEGMENTATION = {
    'hsv_lower': (30, 20, 20),         # green hue range (OpenCV HSV)
    'hsv_upper': (90, 255, 255),
    'morph_kernel_size': 5,
    'min_leaf_area_ratio': 0.05,       # min leaf area as fraction of image
    'use_grabcut_refine': False,       # GrabCut is slow; HSV+contour is usually enough
    'fallback_ellipse': True,          # center ellipse if segmentation fails
}

# Lesion Synthesis Parameters
LESION_SYNTHESIS = {
    'fft_size': (64, 64),              # FFT noise patch size
    'fft_low_cutoff': 0.05,            # low-frequency cutoff fraction
    'fft_high_cutoff': 0.6,            # high-frequency cutoff fraction
    'texture_contrast': 0.4,           # texture variation strength
    'edge_feather_sigma': 3.0,         # Gaussian blur sigma for mask edges
    'blend_alpha': 0.85,               # max blend strength of lesion onto leaf
    'darken_factor': 0.9,              # slight darkening under lesions
}

# Generation Settings
DEFAULT_SAMPLES_PER_IMAGE = 2         # diseased variants per healthy image per disease
SAVE_QUALITY = 95
IMAGE_SIZE = 224                      # working resolution for synthesis
NAMING_PATTERN = '{disease}_sim_{original}_{index:03d}.jpg'
PAIR_NAMING_PATTERN = '{disease}_sim_{original}_{index:03d}'

# Random Seed
RANDOM_SEED = 42

# Validation: copy val/test unchanged for fair evaluation
COPY_VAL_TEST = True
