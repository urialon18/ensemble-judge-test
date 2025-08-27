#!/usr/bin/env python3
"""
Single LLM judge implementation
"""

import os
import sys
from typing import Dict

from .base import BaseJudge

sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from llm_client import LLMClient, create_judge_prompt


class SingleJudge(BaseJudge):
    """Single LLM judge framework"""

    def __init__(self, model: str = "openrouter/openai/gpt-4o-mini"):
        super().__init__(model)
        self.client = LLMClient(model)

    async def evaluate_sample(self, sample: Dict) -> Dict:
        """
        Evaluate a single sample with one judge

        Returns:
            Dict with standardized result format
        """
        # Create judge prompt
        prompt = create_judge_prompt(
            sample["question"], sample["response_A"], sample["response_B"]
        )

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
