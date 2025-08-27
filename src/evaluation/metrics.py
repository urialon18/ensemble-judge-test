#!/usr/bin/env python3
"""
Result analysis and metrics
"""

from typing import List

from .evaluator import EvaluationResult


class ResultAnalyzer:
    """Analyzes and reports evaluation results"""

    @staticmethod
    def print_single_result(result: EvaluationResult):
        """Print results for a single judge"""
        print(f"\n=== {result.judge_name} ===")
        print(f"Judge Type: {result.judge_type}")
        print(f"Model: {result.model}")
        print(
            f"Accuracy: {result.correct_samples}/{result.total_samples} ({result.accuracy * 100:.1f}%)"
        )
        print(f"Total Cost: ${result.total_cost:.6f}")
        print(f"Total Latency: {result.total_latency:.2f}s")

        # Special handling for ensemble results
        if result.judge_type == "ensemble":
            ResultAnalyzer._analyze_ensemble_diversity(result)
        elif result.judge_type == "critic":
            ResultAnalyzer._analyze_critic_details(result)

    @staticmethod
    def print_comparison(results: List[EvaluationResult]):
        """Print comparison between multiple judges"""
        print("\n" + "=" * 60)
        print("JUDGE COMPARISON")
        print("=" * 60)

        # Print individual results
        for result in results:
            ResultAnalyzer.print_single_result(result)

        # Print comparison table
        if len(results) > 1:
            print("\n=== Comparison Summary ===")

            print(
                f"{'Judge':<15} {'Accuracy':<10} {'Total Cost':<12} {'Total Latency':<15}"
            )
            print("-" * 58)

            for result in results:
                print(
                    f"{result.judge_type:<15} {result.accuracy * 100:>6.1f}%    ${result.total_cost:>8.6f}      {result.total_latency:>8.2f}s"
                )

    @staticmethod
    def _analyze_ensemble_diversity(result: EvaluationResult):
        """Analyze vote diversity for ensemble results"""
        if not result.results:
            return

        # Count diversity patterns
        diversity_counts = {"1": 0, "2": 0, "3": 0, "4": 0, "5": 0}
        disagreement_samples = []

        for i, sample_result in enumerate(result.results):
            details = sample_result.get("details", {})
            individual_votes = details.get("individual_votes", [])

            if individual_votes:
                unique_votes = len(set(individual_votes))
                diversity_counts[str(unique_votes)] += 1

                if unique_votes > 1:
                    disagreement_samples.append((i, sample_result))

        print("\nVote Diversity Analysis:")
        total_samples = len(result.results)
        for diversity, count in diversity_counts.items():
            if count > 0:
                print(
                    f"  {diversity} unique votes: {count} samples ({count / total_samples * 100:.1f}%)"
                )

        print(f"Samples with disagreement: {len(disagreement_samples)}")

        # Show a few disagreement cases
        if disagreement_samples:
            print("\nSample disagreement cases:")
            for i, (sample_idx, sample_result) in enumerate(disagreement_samples[:3]):
                details = sample_result.get("details", {})
                print(f"  Sample {sample_idx + 1}: {details.get('vote_counts', {})}")

    @staticmethod
    def _analyze_critic_details(result: EvaluationResult):
        """Analyze judge+critic pair details"""
        if not result.results:
            return

        # Count agreement/disagreement between judges and critics
        total_pairs = 0
        agreements = 0
        critic_overrides = 0

        for sample_result in result.results:
            details = sample_result.get("details", {})
            pair_details = details.get("pair_details", [])

            for pair in pair_details:
                total_pairs += 1
                if pair.get("agreement", False):
                    agreements += 1
                else:
                    critic_overrides += 1

        if total_pairs > 0:
            agreement_rate = agreements / total_pairs * 100
            override_rate = critic_overrides / total_pairs * 100

            print("\nJudge+Critic Analysis:")
            print(f"  Total pairs evaluated: {total_pairs}")
            print(f"  Judge-Critic agreement: {agreements} ({agreement_rate:.1f}%)")
            print(
                f"  Critic overrides judge: {critic_overrides} ({override_rate:.1f}%)"
            )

            # Show vote diversity
            pair_decisions = []
            for sample_result in result.results:
                details = sample_result.get("details", {})
                pair_decisions.extend(details.get("pair_decisions", []))

            if pair_decisions:
                vote_counts = {}
                for decision in pair_decisions:
                    vote_counts[decision] = vote_counts.get(decision, 0) + 1

                print(f"  Final pair decisions: {vote_counts}")

                # Show some example disagreements
                disagreement_examples = []
                for sample_result in result.results:
                    details = sample_result.get("details", {})
                    pair_details = details.get("pair_details", [])

                    for pair in pair_details:
                        if not pair.get("agreement", True):  # Disagreement case
                            disagreement_examples.append(pair)
                            if len(disagreement_examples) >= 2:  # Limit examples
                                break
                    if len(disagreement_examples) >= 2:
                        break

                if disagreement_examples:
                    print("\nExample critic overrides:")
                    for i, pair in enumerate(disagreement_examples[:2]):
                        print(
                            f"  Pair {pair.get('pair_id', i)}: Judge said {pair.get('judge_decision', 'N/A')}, Critic overrode to {pair.get('critic_decision', 'N/A')}"
                        )

    @staticmethod
    def save_results_csv(results: List[EvaluationResult], filepath: str):
        """Save detailed results to CSV"""
        import pandas as pd

        # Flatten all sample results
        all_rows = []
        for eval_result in results:
            for sample_result in eval_result.results:
                row = {
                    "judge_name": eval_result.judge_name,
                    "judge_type": eval_result.judge_type,
                    "model": eval_result.model,
                    "pair_id": sample_result["pair_id"],
                    "predicted": sample_result["predicted"],
                    "ground_truth": sample_result["ground_truth"],
                    "correct": sample_result["correct"],
                    "cost": sample_result["cost"],
                    "latency": sample_result["latency"],
                    "total_tokens": sample_result["tokens"]["total"],
                }

                # Add ensemble-specific fields
                details = sample_result.get("details", {})
                if eval_result.judge_type == "ensemble":
                    row["individual_votes"] = str(details.get("individual_votes", []))
                    row["vote_counts"] = str(details.get("vote_counts", {}))

                all_rows.append(row)

        df = pd.DataFrame(all_rows)
        df.to_csv(filepath, index=False)
        print(f"Detailed results saved to {filepath}")
