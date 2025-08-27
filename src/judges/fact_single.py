#!/usr/bin/env python3
"""
Single fact-checker judge
"""

import os
import sys
from typing import Dict

# Add src to path for imports
sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from judges.base import BaseJudge
from llm_client import LLMClient, create_fact_check_prompt


class FactSingleJudge(BaseJudge):
    """Single LLM fact-checker"""

    def __init__(self, model: str = "openrouter/openai/gpt-4o-mini"):
        super().__init__(model)
        self.client = LLMClient(model)

    async def evaluate_sample(self, sample: Dict) -> Dict:
        """
        Evaluate a single fact-checking sample

        Args:
            sample: Dictionary with 'document', 'claim', and 'ground_truth'

        Returns:
            Dictionary with evaluation results
        """
        # Create fact-checking prompt
        prompt = create_fact_check_prompt(sample["document"], sample["claim"])

        # Get structured LLM response
        result = await self.client.generate_structured_judge_response(prompt)

        # Extract from structured response
        judge_response = result["response"]  # JudgeResponse object
        predicted = judge_response.judgment

        # Create standardized result
        details = {
            "reasoning": judge_response.reasoning,
            "raw_response": str(judge_response),
        }

        return self.create_standard_result(
            sample=sample,
            predicted=predicted,
            cost=result["cost"],
            latency=result["latency"],
            tokens=result["tokens"],
            details=details,
        )
