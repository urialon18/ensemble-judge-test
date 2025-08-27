#!/usr/bin/env python3
"""
Judge+Critic LLM implementation
"""

import asyncio
import os
import sys
from typing import Dict, List

from .base import BaseJudge

sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from llm_client import LLMClient, create_judge_prompt


def create_critic_prompt(
    question: str,
    response_a: str,
    response_b: str,
    judge_decision: str,
    judge_reasoning: str,
) -> str:
    """
    Create a critic prompt for evaluating a judge's decision
    """
    return f"""You are an expert critic evaluating another judge's decision on comparing two responses.

Question: {question}

Response A: {response_a}

Response B: {response_b}

The judge decided: {judge_decision}
Judge's reasoning: {judge_reasoning}

As a critic, carefully evaluate this decision. Provide your detailed reasoning explaining whether you agree or disagree with the judge's assessment and why. In your judgment field, provide either the same decision if you agree (e.g., "{judge_decision}") or your alternative judgment if you disagree (e.g., "{"B>A" if judge_decision == "A>B" else "A>B"}").

Respond in JSON format with "reasoning" and "judgment" fields."""


class CriticJudge(BaseJudge):
    """Judge+Critic pairs with majority vote"""

    def __init__(
        self, model: str = "openrouter/openai/gpt-4o-mini", num_pairs: int = 3
    ):
        super().__init__(model)
        self.num_pairs = num_pairs
        # Create clients for judge and critic roles
        self.judge_clients = [LLMClient(model) for _ in range(num_pairs)]
        self.critic_clients = [LLMClient(model) for _ in range(num_pairs)]

    async def evaluate_sample(self, sample: Dict) -> Dict:
        """
        Evaluate a single sample with judge+critic pairs

        Returns:
            Dict with standardized result format
        """
        # Create judge prompt
        judge_prompt = create_judge_prompt(
            sample["question"], sample["response_A"], sample["response_B"]
        )

        # Run all judge+critic pairs concurrently
        pair_tasks = [
            self._evaluate_judge_critic_pair(
                sample, judge_prompt, self.judge_clients[i], self.critic_clients[i], i
            )
            for i in range(self.num_pairs)
        ]

        pair_results = await asyncio.gather(*pair_tasks)

        # Extract final decisions from each pair
        pair_decisions = []
        pair_details = []
        total_cost = 0
        total_tokens = {"input": 0, "output": 0, "total": 0}
        max_latency = 0

        for pair_result in pair_results:
            pair_decisions.append(pair_result["final_decision"])
            pair_details.append(pair_result)
            total_cost += pair_result["total_cost"]
            max_latency = max(max_latency, pair_result["max_latency"])

            # Aggregate token counts
            for key in total_tokens:
                total_tokens[key] += pair_result["total_tokens"][key]

        # Majority vote across pairs
        majority_decision = self._majority_vote(pair_decisions)

        # Create standardized result
        details = {
            "pair_decisions": pair_decisions,
            "pair_details": pair_details,
            "vote_counts": self._count_votes(pair_decisions),
            "num_pairs": self.num_pairs,
        }

        return self.create_standard_result(
            sample=sample,
            predicted=majority_decision,
            cost=total_cost,
            latency=max_latency,
            tokens=total_tokens,
            details=details,
        )

    async def _evaluate_judge_critic_pair(
        self,
        sample: Dict,
        judge_prompt: str,
        judge_client: LLMClient,
        critic_client: LLMClient,
        pair_id: int,
    ) -> Dict:
        """
        Evaluate a single judge+critic pair

        Returns:
            Dict with pair evaluation details
        """
        # Step 1: Judge makes initial decision with structured output
        judge_result = await judge_client.generate_structured_judge_response(
            judge_prompt, temperature=0.7, disable_cache=True
        )

        # Extract structured judge response
        judge_response = judge_result["response"]  # JudgeResponse object
        judge_decision = judge_response.judgment
        judge_reasoning = judge_response.reasoning

        # Step 2: Critic evaluates the judge's decision
        critic_prompt = create_critic_prompt(
            sample["question"],
            sample["response_A"],
            sample["response_B"],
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
        vote_counts = self._count_votes(decisions)

        # Find the decision with most votes
        max_votes = max(vote_counts.values())
        majority_candidates = [
            decision for decision, count in vote_counts.items() if count == max_votes
        ]

        # If there's a clear majority, return it
        if len(majority_candidates) == 1:
            return majority_candidates[0]

        # Handle ties (shouldn't happen with odd number of pairs, but just in case)
        if "A>B" in majority_candidates and "B>A" in majority_candidates:
            return "A>B"  # Default to A>B in case of tie

        return majority_candidates[0]  # Return first candidate

    def _count_votes(self, decisions: List[str]) -> Dict[str, int]:
        """Count votes for each decision"""
        counts = {}
        for decision in decisions:
            counts[decision] = counts.get(decision, 0) + 1
        return counts
