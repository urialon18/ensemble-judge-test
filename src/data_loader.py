#!/usr/bin/env python3
"""
Data loader for JudgeBench dataset
"""

import random
from typing import Dict, List

import pandas as pd
from datasets import load_dataset


class JudgeBenchLoader:
    def __init__(self, split: str = "claude", sample_size: int = 30, seed: int = 42):
        """
        Load and sample from JudgeBench dataset

        Args:
            split: Which split to use ('claude' or 'gpt')
            sample_size: Number of samples to extract
            seed: Random seed for reproducibility
        """
        self.split = split
        self.sample_size = sample_size
        self.seed = seed
        random.seed(seed)

    def load_samples(self) -> List[Dict]:
        """Load and return sample data"""
        print(
            f"Loading {self.sample_size} samples from JudgeBench '{self.split}' split..."
        )

        # Load dataset
        dataset = load_dataset("ScalerLab/JudgeBench")
        data = dataset[self.split]

        # Sample random indices
        total_samples = len(data)
        if self.sample_size > total_samples:
            print(
                f"Warning: Requested {self.sample_size} samples, but only {total_samples} available"
            )
            sample_indices = list(range(total_samples))
        else:
            sample_indices = random.sample(range(total_samples), self.sample_size)

        # Extract samples
        samples = []
        for idx in sample_indices:
            sample = data[idx]
            samples.append(
                {
                    "pair_id": sample["pair_id"],
                    "source": sample["source"],
                    "question": sample["question"],
                    "response_A": sample["response_A"],
                    "response_B": sample["response_B"],
                    "ground_truth": sample["label"],  # A>B, B>A, or A=B
                }
            )

        print(f"Loaded {len(samples)} samples")
        return samples

    def save_to_csv(self, samples: List[Dict], filepath: str):
        """Save samples to CSV file"""
        df = pd.DataFrame(samples)
        df.to_csv(filepath, index=False)
        print(f"Saved {len(samples)} samples to {filepath}")


if __name__ == "__main__":
    # Test the loader
    loader = JudgeBenchLoader(sample_size=5)  # Small test
    samples = loader.load_samples()

    print("\nFirst sample:")
    for key, value in samples[0].items():
        print(f"  {key}: {str(value)[:100]}{'...' if len(str(value)) > 100 else ''}")
