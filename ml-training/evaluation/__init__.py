"""
Evaluation module for GAN-Sim-GAN generated/synthetic images.

Metrics: FID, MMD, classifier realism assessment.
Visualization: comparison grids, metric charts, distribution plots.
"""

try:
    from .metrics import (
        compute_fid, compute_mmd, assess_classifier_realism,
        evaluate_generated, ImageFolderDataset, get_eval_transform,
    )
    from .visualization import (
        plot_comparison_grid, plot_triplet_grid, plot_metric_bars,
        plot_class_distribution, save_evaluation_summary,
    )
except ImportError:
    from metrics import (
        compute_fid, compute_mmd, assess_classifier_realism,
        evaluate_generated, ImageFolderDataset, get_eval_transform,
    )
    from visualization import (
        plot_comparison_grid, plot_triplet_grid, plot_metric_bars,
        plot_class_distribution, save_evaluation_summary,
    )

__all__ = [
    'compute_fid', 'compute_mmd', 'assess_classifier_realism', 'evaluate_generated',
    'ImageFolderDataset', 'get_eval_transform',
    'plot_comparison_grid', 'plot_triplet_grid', 'plot_metric_bars',
    'plot_class_distribution', 'save_evaluation_summary',
]
