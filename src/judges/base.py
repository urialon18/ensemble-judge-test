#!/usr/bin/env python3
"""
Base judge class with common functionality
"""

import asyncio
from abc import ABC, abstractmethod
from typing import Dict, List


class BaseJudge(ABC):
    """Abstract base class for all judge types"""

    def __init__(self, model: str = "openrouter/openai/gpt-4o-mini"):
        self.model = model

    @abstractmethod
    async def evaluate_sample(self, sample: Dict) -> Dict:
        """
        Evaluate a single sample - each judge implements this

        Args:
            sample: Dict with 'question', 'response_A', 'response_B', 'ground_truth', etc.

        Returns:
            Dict with standardized result format
        """
        pass

    async def evaluate_samples(self, samples: List[Dict]) -> List[Dict]:
        """
        Evaluate multiple samples concurrently

        Args:
            samples: List of sample dictionaries

        Returns:
            List of result dictionaries
        """
        tasks = [self.evaluate_sample(sample) for sample in samples]
        return await asyncio.gather(*tasks)

    def extract_judgment(self, response: str) -> str:
        """
        Extract judgment from LLM response (handles both comparison and fact-checking)

        Args:
            response: Raw LLM response text

        Returns:
            "A>B", "B>A", "true", "false", or "No decision"
        """
        response_lower = response.lower()
        if "a>b" in response_lower:
            return "A>B"
        elif "b>a" in response_lower:
            return "B>A"
        elif "true" in response_lower and "false" not in response_lower:
            return "true"
        elif "false" in response_lower and "true" not in response_lower:
            return "false"
        else:
            return "No decision"  # Default fallback

    def create_standard_result(
        self,
        sample: Dict,
        predicted: str,
        cost: float,
        latency: float,
        tokens: Dict,
        details: Dict = None,
    ) -> Dict:
        """
        Create standardized result format

        Args:
            sample: Original sample dict
            predicted: Predicted judgment
            cost: Total cost
            latency: Total latency
            tokens: Token usage dict
            details: Judge-specific additional data

        Returns:
            Standardized result dictionary
        """
        return {
            "pair_id": sample["pair_id"],
            "predicted": predicted,
            "ground_truth": sample["ground_truth"],
            "correct": predicted == sample["ground_truth"],
            "cost": cost,
            "latency": latency,
            "tokens": tokens,
            "judge_type": self.__class__.__name__.lower().replace("judge", ""),
            "model": self.model,
            "details": details or {},
        }
