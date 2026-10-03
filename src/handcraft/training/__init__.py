"""Optional ML: dataset collection, training and rule-vs-model comparison."""

from .ml import Dataset, FEATURE_NAMES, MODELS, benchmark, merge, save_artifacts, scores

__all__ = ["Dataset", "FEATURE_NAMES", "MODELS", "benchmark", "merge", "save_artifacts", "scores"]
