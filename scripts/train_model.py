"""Standalone training CLI script for the AGRI-PULSE AI Naive Bayes classifier."""

from __future__ import annotations

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.generate_sample_data import main as generate_sample_data
from src.config import DEFAULT_DATASET_PATH
from src.model_training import train_and_evaluate_model


def main() -> None:
    """Generate sample dataset if absent, train GaussianNB, and display test metrics."""
    if not DEFAULT_DATASET_PATH.exists():
        print("Sample dataset not found. Generating synthetic demonstration dataset...")
        generate_sample_data()

    results = train_and_evaluate_model(save_artifacts=True)
    metrics = results["metrics"]
    print("=" * 64)
    print("AGRI-PULSE AI — Gaussian Naive Bayes Training Complete")
    print("=" * 64)
    print(f"Dataset Source    : {results['dataset_source']}")
    print(f"Total Samples     : {results['total_samples']}")
    print(f"Train / Test Split: {results['train_samples']} / {results['test_samples']}")
    print(f"Crop Classes      : {results['num_classes']}")
    print(f"Accuracy          : {metrics['accuracy'] * 100:.2f}%")
    print(f"Precision (Wtd)   : {metrics['precision_weighted'] * 100:.2f}%")
    print(f"Recall (Wtd)      : {metrics['recall_weighted'] * 100:.2f}%")
    print(f"F1-Score (Wtd)    : {metrics['f1_weighted'] * 100:.2f}%")
    print(f"Model Saved To    : {results['model_path']}")
    print(f"Metadata Saved To : {results['metadata_path']}")
    print("=" * 64)


if __name__ == "__main__":
    main()
