"""Evaluation package for RetinaInsight."""
from src.evaluation.compare_models import collect_model_benchmarks, run_comparison
from src.evaluation.evaluate import evaluate_model
from src.evaluation.metrics import compute_comprehensive_metrics
from src.evaluation.visualizer import (
    plot_confusion_matrix,
    plot_model_comparison,
    plot_training_history,
)

__all__ = [
    "collect_model_benchmarks",
    "compute_comprehensive_metrics",
    "evaluate_model",
    "plot_confusion_matrix",
    "plot_model_comparison",
    "plot_training_history",
    "run_comparison",
]
