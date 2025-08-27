#!/usr/bin/env python3
"""
Fact-checking Judge+Critic pairs with majority vote
"""

import asyncio
import os
import sys
from collections import Counter
from typing import Dict, List

# Add src to path for imports
sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from judges.base import BaseJudge
from llm_client import LLMClient, create_fact_check_prompt


def create_fact_critic_prompt(
    document: str, claim: str, judge_decision: str, judge_reasoning: str
) -> str:
    """
    Create a critic prompt for evaluating a fact-checker's decision
    """
    return f"""You are an expert critic evaluating another fact-checker's decision.

Document: {document}

Claim: {claim}

The fact-checker decided: {judge_decision}
Fact-checker's reasoning: {judge_reasoning}

As a critic, carefully evaluate this decision. Provide your detailed reasoning explaining whether you agree or disagree with the fact-checker's assessment and why. In your judgment field, provide either the same decision if you agree (e.g., "{judge_decision}") or your alternative judgment if you disagree (e.g., "{"false" if judge_decision == "true" else "true"}").

Respond in JSON format with "reasoning" and "judgment" fields."""


class FactCriticJudge(BaseJudge):
    """Fact-checking Judge+Critic pairs with majority vote"""

    def __init__(
        self, model: str = "openrouter/openai/gpt-4o-mini", num_pairs: int = 3
    ):
        super().__init__(model)
        self.num_pairs = num_pairs

    async def evaluate_sample(self, sample: Dict) -> Dict:
        """
        Evaluate a single fact-checking sample using judge+critic pairs

        Args:
            sample: Dictionary with 'document', 'claim', and 'ground_truth'

        Returns:
            Dictionary with evaluation results including pair details
        """
        # Create judge prompt
        judge_prompt = create_fact_check_prompt(sample["document"], sample["claim"])

        # Evaluate all judge+critic pairs concurrently
        tasks = [
            self._evaluate_judge_critic_pair(sample, judge_prompt, i)
            for i in range(self.num_pairs)
        ]
        pair_results = await asyncio.gather(*tasks)

        # Extract final decisions from each pair
        pair_decisions = [result["final_decision"] for result in pair_results]

        # Majority vote across pairs
        vote_counts = Counter(pair_decisions)
        predicted = vote_counts.most_common(1)[0][0]

        # Aggregate costs and metrics
        total_cost = sum(result["total_cost"] for result in pair_results)
        max_latency = max(result["max_latency"] for result in pair_results)
        total_tokens = {"input": 0, "output": 0, "total": 0}

        for result in pair_results:
            for key in total_tokens:
                total_tokens[key] += result["total_tokens"][key]

        # Create details with pair information
        details = {
            "pair_details": pair_results,
            "pair_decisions": pair_decisions,
            "vote_counts": dict(vote_counts),
            "num_pairs": self.num_pairs,
        }

        return self.create_standard_result(
            sample=sample,
            predicted=predicted,
            cost=total_cost,
            latency=max_latency,
            tokens=total_tokens,
            details=details,
        )

    async def _evaluate_judge_critic_pair(
        self, sample: Dict, judge_prompt: str, pair_id: int
    ) -> Dict:
        """
        Evaluate a single judge+critic pair

        Returns:
            Dict with pair evaluation details
        """
        judge_client = LLMClient(self.model)
        critic_client = LLMClient(self.model)

        # Step 1: Judge makes initial decision with structured output
        judge_result = await judge_client.generate_structured_response(
            judge_prompt, temperature=0.7, disable_cache=True
        )

        # Extract structured judge response
        judge_response = judge_result["response"]  # JudgeResponse object
        judge_decision = judge_response.judgment
        judge_reasoning = judge_response.reasoning

        # Step 2: Critic evaluates the judge's decision with structured output
        critic_prompt = create_fact_critic_prompt(
            sample["document"],
            sample["claim"],
            judge_decision,
            judge_reasoning,
        )

        critic_result = await critic_client.generate_structured_response(
            critic_prompt, temperature=0.7, disable_cache=True
        )

        # Extract structured critic response
        critic_response = critic_result["response"]  # JudgeResponse object
        critic_decision = critic_response.judgment
        critic_reasoning = critic_response.reasoning

        # Step 3: Determine final decision for this pair
        # If critic agrees with judge (same decision), use judge's decision
        # If critic disagrees (opposite decision), use critic's decision
        if critic_decision == judge_decision:
            final_decision = judge_decision
            agreement = True
        else:
            final_decision = critic_decision  # Critic overrides judge
            agreement = False

        # Calculate pair metrics
        total_cost = judge_result["cost"] + critic_result["cost"]
        max_latency = max(judge_result["latency"], critic_result["latency"])
        total_tokens = {
            "input": judge_result["tokens"]["input"] + critic_result["tokens"]["input"],
            "output": judge_result["tokens"]["output"]
            + critic_result["tokens"]["output"],
            "total": judge_result["tokens"]["total"] + critic_result["tokens"]["total"],
        }

        return {
            "pair_id": pair_id,
            "judge_decision": judge_decision,
            "judge_reasoning": judge_reasoning,
            "judge_response": str(judge_result["response"]),
            "critic_decision": critic_decision,
            "critic_reasoning": critic_reasoning,
            "critic_response": str(critic_result["response"]),
            "final_decision": final_decision,
            "agreement": agreement,
            "total_cost": total_cost,
            "max_latency": max_latency,
            "total_tokens": total_tokens,
        }

    def _majority_vote(self, decisions: List[str]) -> str:
        """
        Determine majority vote from pair decisions
        """
        vote_counts = Counter(decisions)
        return vote_counts.most_common(1)[0][0]
