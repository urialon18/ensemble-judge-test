#!/usr/bin/env python3
"""
Ensemble LLM judge implementation
"""

import asyncio
import os
import sys
from typing import Dict, List

from .base import BaseJudge

sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from llm_client import LLMClient, create_judge_prompt


class EnsembleJudge(BaseJudge):
    """Multi-model ensemble judge with majority vote"""

    def __init__(
        self, model: str = "openrouter/openai/gpt-4o-mini", num_judges: int = 5
    ):
        super().__init__(model)
        self.num_judges = num_judges
        # Create multiple clients for concurrent calls
        self.clients = [LLMClient(model) for _ in range(num_judges)]

    async def evaluate_sample(self, sample: Dict) -> Dict:
        """
        Evaluate a single sample with ensemble of judges

        Returns:
            Dict with standardized result format
        """
        # Create judge prompt
        prompt = create_judge_prompt(
            sample["question"], sample["response_A"], sample["response_B"]
        )

        # Get structured responses from all judges concurrently with higher temperature and no caching for diversity
        tasks = [
            client.generate_structured_judge_response(
                prompt, temperature=0.7, disable_cache=True
            )
            for client in self.clients
        ]
        results = await asyncio.gather(*tasks)

        # Extract judgments from each judge
        individual_judgments = []
        individual_responses = []
        total_cost = 0
        total_tokens = {"input": 0, "output": 0, "total": 0}
        max_latency = 0

        for result in results:
            judge_response = result["response"]  # JudgeResponse object
            judgment = judge_response.judgment
            individual_judgments.append(judgment)
            individual_responses.append(str(judge_response))
            total_cost += result["cost"]
            max_latency = max(max_latency, result["latency"])

            # Aggregate token counts
            for key in total_tokens:
                total_tokens[key] += result["tokens"][key]

        # Majority vote
        majority_judgment = self._majority_vote(individual_judgments)

        # Create standardized result
        details = {
            "individual_votes": individual_judgments,
            "vote_counts": self._count_votes(individual_judgments),
            "individual_responses": individual_responses,
            "num_judges": self.num_judges,
        }

        return self.create_standard_result(
            sample=sample,
            predicted=majority_judgment,
            cost=total_cost,
            latency=max_latency,  # Max latency since they run concurrently
            tokens=total_tokens,
            details=details,
        )

    def _majority_vote(self, judgments: List[str]) -> str:
        """
        Determine majority vote from individual judgments
        """
        vote_counts = self._count_votes(judgments)

        # Find the judgment with most votes
        max_votes = max(vote_counts.values())
        majority_candidates = [
            judgment for judgment, count in vote_counts.items() if count == max_votes
        ]

        # If there's a clear majority, return it
        if len(majority_candidates) == 1:
            return majority_candidates[0]

        # Handle ties (shouldn't happen with odd number of judges, but just in case)
        if "A>B" in majority_candidates and "B>A" in majority_candidates:
            return "A>B"  # Default to A>B in case of tie

        return majority_candidates[0]  # Return first candidate

    def _count_votes(self, judgments: List[str]) -> Dict[str, int]:
        """Count votes for each judgment"""
        counts = {}
        for judgment in judgments:
            counts[judgment] = counts.get(judgment, 0) + 1
        return counts
