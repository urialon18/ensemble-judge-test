#!/usr/bin/env python3
"""
Ensemble fact-checker with majority vote
"""

import asyncio
import os
import sys
from collections import Counter
from typing import Dict

# Add src to path for imports
sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from judges.base import BaseJudge
from llm_client import LLMClient, create_fact_check_prompt


class FactEnsembleJudge(BaseJudge):
    """Ensemble of fact-checkers with majority vote"""

    def __init__(
        self, model: str = "openrouter/openai/gpt-4o-mini", num_judges: int = 5
    ):
        super().__init__(model)
        self.num_judges = num_judges
        self.clients = [LLMClient(model) for _ in range(num_judges)]

    async def evaluate_sample(self, sample: Dict) -> Dict:
        """
        Evaluate a single fact-checking sample using ensemble of judges

        Args:
            sample: Dictionary with 'document', 'claim', and 'ground_truth'

        Returns:
            Dictionary with evaluation results including vote details
        """
        # Create fact-checking prompt
        prompt = create_fact_check_prompt(sample["document"], sample["claim"])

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
        vote_counts = Counter(individual_judgments)
        predicted = vote_counts.most_common(1)[0][0]

        # Create details with vote information
        details = {
            "individual_judgments": individual_judgments,
            "individual_responses": individual_responses,
            "vote_counts": dict(vote_counts),
            "num_judges": self.num_judges,
        }

        return self.create_standard_result(
            sample=sample,
            predicted=predicted,
            cost=total_cost,
            latency=max_latency,
            tokens=total_tokens,
            details=details,
        )
