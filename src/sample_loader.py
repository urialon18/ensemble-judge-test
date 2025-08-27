#!/usr/bin/env python3
"""
Loader for persistent sample dataset
"""

import json
from typing import Dict, List


def load_sample_dataset(filepath: str = "data/judge_samples_50.json") -> List[Dict]:
    """
    Load the persistent 30-sample dataset

    Args:
        filepath: Path to the JSON sample file

    Returns:
        List of sample dictionaries
    """
    with open(filepath, "r") as f:
        samples = json.load(f)

    print(f"Loaded {len(samples)} samples from {filepath}")
    return samples


if __name__ == "__main__":
    # Test the loader
    samples = load_sample_dataset()
    print(f"First sample keys: {list(samples[0].keys())}")
    print("Ground truth distribution:")

    gt_counts = {}
    for sample in samples:
        gt = sample["ground_truth"]
        gt_counts[gt] = gt_counts.get(gt, 0) + 1

    for label, count in gt_counts.items():
        print(f"  {label}: {count}")
