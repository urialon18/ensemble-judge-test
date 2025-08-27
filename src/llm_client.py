#!/usr/bin/env python3
"""
LLM client using LiteLLM with OpenRouter
"""

import asyncio
import os
import time
from typing import Dict, List

import litellm
from litellm import acompletion
from pydantic import BaseModel


class JudgeResponse(BaseModel):
    """Structured response from a judge"""

    reasoning: str
    judgment: str


class LLMClient:
    def __init__(self, model: str = "openrouter/openai/gpt-4o-mini"):
        """
        Initialize LLM client

        Args:
            model: Model name in LiteLLM format (e.g., "openrouter/openai/gpt-4o-mini")
        """
        self.model = model

        # Set up OpenRouter API key
        api_key = os.getenv("OPENROUTER_API_KEY")
        if not api_key:
            raise ValueError("OPENROUTER_API_KEY environment variable not set")

        # Configure LiteLLM for OpenRouter
        litellm.api_key = api_key

        # Set custom pricing for OpenRouter models that aren't in LiteLLM's map
        self._configure_custom_pricing()

    def _configure_custom_pricing(self):
        """Configure custom pricing for OpenRouter models in LiteLLM"""
        import litellm

        # OpenRouter pricing per token (not per 1M tokens)
        openrouter_pricing = {
            "openrouter/openai/gpt-4o-mini": {
                "input_cost_per_token": 0.15 / 1_000_000,
                "output_cost_per_token": 0.60 / 1_000_000,
            },
            "openrouter/openai/gpt-4o": {
                "input_cost_per_token": 2.50 / 1_000_000,
                "output_cost_per_token": 10.00 / 1_000_000,
            },
            "openrouter/anthropic/claude-3-haiku": {
                "input_cost_per_token": 0.25 / 1_000_000,
                "output_cost_per_token": 1.25 / 1_000_000,
            },
        }

        # Add custom pricing to LiteLLM's model cost map
        for model, pricing in openrouter_pricing.items():
            if not hasattr(litellm, "model_cost"):
                litellm.model_cost = {}
            litellm.model_cost[model] = pricing

    def _estimate_cost(self, input_tokens: int, output_tokens: int) -> float:
        """
        Estimate cost based on model pricing
        Using rough estimates for gpt-4o-mini via OpenRouter
        """
        # Approximate pricing for gpt-4o-mini (per 1M tokens)
        # These are rough estimates - actual OpenRouter pricing may vary
        input_cost_per_1m = 0.15  # $0.15 per 1M input tokens
        output_cost_per_1m = 0.60  # $0.60 per 1M output tokens

        input_cost = (input_tokens / 1_000_000) * input_cost_per_1m
        output_cost = (output_tokens / 1_000_000) * output_cost_per_1m

        return input_cost + output_cost

    async def generate_response(
        self,
        prompt: str,
        max_tokens: int = 1000,
        temperature: float = 0.1,
        disable_cache: bool = False,
    ) -> Dict:
        """
        Generate a single response with cost and latency tracking

        Returns:
            Dict with 'response', 'cost', 'latency', 'tokens' keys
        """
        start_time = time.time()

        try:
            # Build completion parameters
            completion_params = {
                "model": self.model,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": max_tokens,
                "temperature": temperature,
            }

            # Disable caching if requested (for ensemble diversity)
            if disable_cache:
                completion_params["cache"] = {"no-cache": True}

            response = await acompletion(**completion_params)

            end_time = time.time()
            latency = end_time - start_time

            # Extract response data
            content = response.choices[0].message.content

            # Get cost and token info from response
            usage = response.usage
            input_tokens = usage.prompt_tokens if usage else 0
            output_tokens = usage.completion_tokens if usage else 0
            total_tokens = usage.total_tokens if usage else 0

            # Use LiteLLM's completion_cost function with our custom pricing
            try:
                cost = litellm.completion_cost(completion_response=response)
            except Exception as e:
                print(f"LiteLLM cost calculation failed: {e}")
                cost = self._estimate_cost(input_tokens, output_tokens)

            return {
                "response": content,
                "cost": cost,
                "latency": latency,
                "tokens": {
                    "input": input_tokens,
                    "output": output_tokens,
                    "total": total_tokens,
                },
            }

        except Exception as e:
            return {
                "response": f"Error: {str(e)}",
                "cost": 0.0,
                "latency": time.time() - start_time,
                "tokens": {"input": 0, "output": 0, "total": 0},
            }

    async def generate_batch(
        self, prompts: List[str], max_tokens: int = 1000, temperature: float = 0.1
    ) -> List[Dict]:
        """
        Generate responses for multiple prompts concurrently
        """
        tasks = [
            self.generate_response(prompt, max_tokens, temperature)
            for prompt in prompts
        ]

        return await asyncio.gather(*tasks)

    async def generate_structured_judge_response(
        self,
        prompt: str,
        max_tokens: int = 1000,
        temperature: float = 0.1,
        disable_cache: bool = False,
    ) -> Dict:
        """
        Generate a structured judge response using JSON mode

        Returns:
            Dict with 'response' (JudgeResponse), 'cost', 'latency', 'tokens' keys
        """
        start_time = time.time()

        try:
            # Build completion parameters with JSON schema
            completion_params = {
                "model": self.model,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": max_tokens,
                "temperature": temperature,
                "response_format": JudgeResponse,
            }

            # Disable caching if requested (for ensemble diversity)
            if disable_cache:
                completion_params["cache"] = {"no-cache": True}

            response = await acompletion(**completion_params)

            end_time = time.time()
            latency = end_time - start_time

            # Extract structured response data
            # Try to get parsed content first, fallback to manual parsing
            try:
                structured_content = response.choices[0].message.parsed
            except (AttributeError, TypeError):
                # Fallback: parse JSON manually from content
                import json

                content = response.choices[0].message.content
                try:
                    json_data = json.loads(content)
                    structured_content = JudgeResponse(
                        reasoning=json_data.get("reasoning", ""),
                        judgment=json_data.get("judgment", "No decision"),
                    )
                except json.JSONDecodeError:
                    # Final fallback: extract from unstructured text
                    if "A>B" in content:
                        judgment = "A>B"
                    elif "B>A" in content:
                        judgment = "B>A"
                    else:
                        judgment = "No decision"

                    structured_content = JudgeResponse(
                        reasoning=content, judgment=judgment
                    )

            # Get cost and token info from response
            usage = response.usage
            input_tokens = usage.prompt_tokens if usage else 0
            output_tokens = usage.completion_tokens if usage else 0
            total_tokens = usage.total_tokens if usage else 0

            # Use LiteLLM's completion_cost function with our custom pricing
            try:
                cost = litellm.completion_cost(completion_response=response)
            except Exception as e:
                print(f"LiteLLM cost calculation failed: {e}")
                cost = self._estimate_cost(input_tokens, output_tokens)

            return {
                "response": structured_content,  # JudgeResponse object
                "cost": cost,
                "latency": latency,
                "tokens": {
                    "input": input_tokens,
                    "output": output_tokens,
                    "total": total_tokens,
                },
            }

        except Exception as e:
            print(f"Structured response error: {e}")  # Debug
            return {
                "response": JudgeResponse(
                    reasoning=f"Error: {str(e)}", judgment="No decision"
                ),
                "cost": 0.0,
                "latency": time.time() - start_time,
                "tokens": {"input": 0, "output": 0, "total": 0},
            }

    async def generate_structured_response(
        self,
        prompt: str,
        max_tokens: int = 1000,
        temperature: float = 0.1,
        disable_cache: bool = False,
    ) -> Dict:
        """
        Generate a structured response using JSON mode with JudgeResponse format

        Returns:
            Dict with 'response' (JudgeResponse), 'cost', 'latency', 'tokens' keys
        """
        return await self.generate_structured_judge_response(
            prompt, max_tokens, temperature, disable_cache
        )


def create_judge_prompt(question: str, response_a: str, response_b: str) -> str:
    """
    Create a standardized judge prompt for comparing two responses (for JSON mode)
    """
    return f"""You are an expert judge evaluating two responses to a question. 

Question: {question}

Response A: {response_a}

Response B: {response_b}

Please evaluate which response is better. Provide a detailed reasoning explaining your analysis of both responses, comparing their accuracy, completeness, clarity, and relevance to the question. Then provide your judgment as either "A>B" if Response A is better, or "B>A" if Response B is better.

Respond in JSON format with "reasoning" and "judgment" fields."""


def create_fact_check_prompt(document: str, claim: str) -> str:
    """
    Create a fact-checking prompt for evaluating claims against documents (for JSON mode)
    """
    return f"""You are an expert fact-checker evaluating whether a claim is substantiated by a given document.

Document: {document}

Claim: {claim}

Please determine if the claim is supported by the information in the document. Provide detailed reasoning explaining your analysis of how the document relates to the claim, considering accuracy, completeness, and logical consistency. Then provide your judgment as either "true" if the claim is substantiated by the document, or "false" if it is not substantiated.

Respond in JSON format with "reasoning" and "judgment" fields."""


if __name__ == "__main__":
    # Simple test

    async def test_client():
        client = LLMClient()

        test_prompt = "What is 2+2? Answer briefly."
        result = await client.generate_response(test_prompt)

        print(f"Response: {result['response']}")
        print(f"Cost: ${result['cost']:.6f}")
        print(f"Latency: {result['latency']:.2f}s")
        print(f"Tokens: {result['tokens']}")

    # Run test
    asyncio.run(test_client())
