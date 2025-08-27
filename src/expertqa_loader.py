#!/usr/bin/env python3
"""
Sample loader for ExpertQA fact-checking dataset
"""

import json
from typing import Dict, List


def load_expertqa_dataset(
    filepath: str = "data/expertqa_samples_50.json",
) -> List[Dict]:
    """
    Load the ExpertQA fact-checking dataset

    Args:
        filepath: Path to the JSON sample file

    Returns:
        List of sample dictionaries with document, claim, and ground_truth
    """
    try:
        with open(filepath, "r") as f:
            samples = json.load(f)

        print(f"Loaded {len(samples)} samples from {filepath}")
        return samples

    except FileNotFoundError:
        print(
            f"Sample file {filepath} not found. Please run create_expertqa_samples.py first."
        )
        return []
    except json.JSONDecodeError as e:
        print(f"Error parsing JSON from {filepath}: {e}")
        return []


if __name__ == "__main__":
    # Test loading
    samples = load_expertqa_dataset()
    if samples:
        print(f"Sample format: {samples[0]}")
