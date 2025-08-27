#!/usr/bin/env python3
"""
Judge evaluation system
"""

import os
import sys
from dataclasses import dataclass
from typing import Dict, List, Optional

from judges.base import BaseJudge

sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from expertqa_loader import load_expertqa_dataset
from sample_loader import load_sample_dataset


@dataclass
class EvaluationResult:
    """Results from evaluating a judge"""

    judge_name: str
    judge_type: str
    model: str
    accuracy: float
    total_cost: float
    total_latency: float
    total_samples: int
    correct_samples: int
    results: List[Dict]


class JudgeEvaluator:
    """Evaluates judge performance on sample dataset"""

    def __init__(self, max_samples: Optional[int] = None, dataset_type: str = "judge"):
        """
        Initialize evaluator

        Args:
            max_samples: Maximum number of samples to evaluate (None for all)
            dataset_type: Type of dataset ("judge" for comparison, "fact" for fact-checking)
        """
        self.max_samples = max_samples
        self.dataset_type = dataset_type

    def load_samples(self) -> List[Dict]:
        """Load samples for evaluation"""
        if self.dataset_type == "fact":
            all_samples = load_expertqa_dataset()
        else:
            all_samples = load_sample_dataset()

        if self.max_samples is not None:
            return all_samples[: self.max_samples]
        return all_samples

    async def evaluate_judge(self, judge: BaseJudge) -> EvaluationResult:
        """
        Evaluate a single judge on the dataset

        Args:
            judge: Judge instance to evaluate

        Returns:
            EvaluationResult with performance metrics
        """
        samples = self.load_samples()

        # Measure actual wall-clock time for this judge
        import time

        start_time = time.time()
        results = await judge.evaluate_samples(samples)
        end_time = time.time()
        actual_latency = end_time - start_time

        # Calculate metrics
        correct_samples = sum(1 for r in results if r["correct"])
        total_samples = len(results)
        accuracy = correct_samples / total_samples if total_samples > 0 else 0.0
        total_cost = sum(r["cost"] for r in results)

        return EvaluationResult(
            judge_name=judge.__class__.__name__,
            judge_type=judge.__class__.__name__.lower().replace("judge", ""),
            model=judge.model,
            accuracy=accuracy,
            total_cost=total_cost,
            total_latency=actual_latency,
            total_samples=total_samples,
            correct_samples=correct_samples,
            results=results,
        )

    async def compare_judges(self, judges: List[BaseJudge]) -> List[EvaluationResult]:
        """
        Evaluate multiple judges for comparison

        Args:
            judges: List of judge instances to compare

        Returns:
            List of EvaluationResults
        """
        results = []
        for judge in judges:
            result = await self.evaluate_judge(judge)
            results.append(result)
        return results
