#!/usr/bin/env python3
"""
Main CLI for ensemble judge evaluation
"""

import argparse
import asyncio
import logging
import os
import sys
import warnings

# Suppress LiteLLM logging noise completely
os.environ["LITELLM_LOG"] = "CRITICAL"
logging.getLogger("litellm").disabled = True
logging.getLogger("litellm.litellm_core_utils").disabled = True
warnings.filterwarnings("ignore", category=RuntimeWarning, module="asyncio")


# Add src to path for imports
sys.path.append(os.path.join(os.path.dirname(__file__), "src"))

from evaluation import JudgeEvaluator, ResultAnalyzer
from judges import CriticJudge, EnsembleJudge, SingleJudge
from judges.fact_critic import FactCriticJudge
from judges.fact_ensemble import FactEnsembleJudge
from judges.fact_single import FactSingleJudge


async def run_single_judge(args):
    """Run single judge evaluation"""
    print(f"Evaluating SingleJudge on {args.max_samples or 'all'} samples...")

    evaluator = JudgeEvaluator(max_samples=args.max_samples)
    judge = SingleJudge(model=args.model)

    result = await evaluator.evaluate_judge(judge)
    ResultAnalyzer.print_single_result(result)

    if args.output:
        ResultAnalyzer.save_results_csv([result], args.output)


async def run_ensemble_judge(args):
    """Run ensemble judge evaluation"""
    print(
        f"Evaluating EnsembleJudge ({args.num_judges} judges) on {args.max_samples or 'all'} samples..."
    )

    evaluator = JudgeEvaluator(max_samples=args.max_samples)
    judge = EnsembleJudge(model=args.model, num_judges=args.num_judges)

    result = await evaluator.evaluate_judge(judge)
    ResultAnalyzer.print_single_result(result)

    if args.output:
        ResultAnalyzer.save_results_csv([result], args.output)


async def run_critic_judge(args):
    """Run critic judge evaluation"""
    print(
        f"Evaluating CriticJudge ({args.num_pairs} judge+critic pairs) on {args.max_samples or 'all'} samples..."
    )

    evaluator = JudgeEvaluator(max_samples=args.max_samples)
    judge = CriticJudge(model=args.model, num_pairs=args.num_pairs)

    result = await evaluator.evaluate_judge(judge)
    ResultAnalyzer.print_single_result(result)

    if args.output:
        ResultAnalyzer.save_results_csv([result], args.output)


async def run_comparison(args):
    """Run comparison between multiple judges"""
    print(f"Comparing judges on {args.max_samples or 'all'} samples...")

    evaluator = JudgeEvaluator(max_samples=args.max_samples)
    judges = []

    # Add requested judges with specific models
    if "single" in args.judges or "all" in args.judges:
        judges.append(SingleJudge(model=args.single_model))
        print(f"Single Judge: {args.single_model}")

    if "ensemble" in args.judges or "all" in args.judges:
        judges.append(
            EnsembleJudge(model=args.ensemble_model, num_judges=args.num_judges)
        )
        print(f"Ensemble Judge: {args.ensemble_model} ({args.num_judges} judges)")

    if "critic" in args.judges or "all" in args.judges:
        judges.append(CriticJudge(model=args.critic_model, num_pairs=args.num_pairs))
        print(f"Critic Judge: {args.critic_model} ({args.num_pairs} pairs)")

    print()  # Empty line for readability

    # Evaluate all judges
    results = await evaluator.compare_judges(judges)
    ResultAnalyzer.print_comparison(results)

    if args.output:
        ResultAnalyzer.save_results_csv(results, args.output)


async def run_fact_comparison(args):
    """Run comparison between fact-checking judges"""
    print(f"Comparing fact-checking judges on {args.max_samples or 'all'} samples...")

    evaluator = JudgeEvaluator(max_samples=args.max_samples, dataset_type="fact")
    judges = []

    # Add requested fact-checking judges
    if "single" in args.judges or "all" in args.judges:
        judges.append(FactSingleJudge(model=args.single_model))
        print(f"Single Fact-Checker: {args.single_model}")

    if "ensemble" in args.judges or "all" in args.judges:
        judges.append(
            FactEnsembleJudge(model=args.ensemble_model, num_judges=args.num_judges)
        )
        print(
            f"Ensemble Fact-Checker: {args.ensemble_model} ({args.num_judges} judges)"
        )

    if "critic" in args.judges or "all" in args.judges:
        judges.append(
            FactCriticJudge(model=args.critic_model, num_pairs=args.num_pairs)
        )
        print(f"Critic Fact-Checker: {args.critic_model} ({args.num_pairs} pairs)")

    print()  # Empty line for readability

    # Evaluate all judges
    results = await evaluator.compare_judges(judges)
    ResultAnalyzer.print_comparison(results)

    if args.output:
        ResultAnalyzer.save_results_csv(results, args.output)


def main():
    parser = argparse.ArgumentParser(description="Evaluate LLM judge frameworks")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # Common arguments
    def add_common_args(subparser):
        subparser.add_argument(
            "--model",
            default="openrouter/openai/gpt-4o-mini",
            help="Model to use (default: gpt-4o-mini)",
        )
        subparser.add_argument(
            "--max-samples",
            type=int,
            default=None,
            help="Maximum number of samples to evaluate (default: all 30)",
        )
        subparser.add_argument(
            "--output", type=str, default=None, help="CSV file to save detailed results"
        )

    # Single judge command
    single_parser = subparsers.add_parser("single", help="Evaluate single judge")
    add_common_args(single_parser)

    # Ensemble judge command
    ensemble_parser = subparsers.add_parser("ensemble", help="Evaluate ensemble judge")
    add_common_args(ensemble_parser)
    ensemble_parser.add_argument(
        "--num-judges",
        type=int,
        default=5,
        help="Number of judges in ensemble (default: 5)",
    )

    # Critic judge command
    critic_parser = subparsers.add_parser("critic", help="Evaluate judge+critic pairs")
    add_common_args(critic_parser)
    critic_parser.add_argument(
        "--num-pairs",
        type=int,
        default=3,
        help="Number of judge+critic pairs (default: 3)",
    )

    # Comparison command
    compare_parser = subparsers.add_parser("compare", help="Compare multiple judges")
    add_common_args(compare_parser)
    compare_parser.add_argument(
        "--judges",
        nargs="+",
        choices=["single", "ensemble", "critic", "all"],
        default=["all"],
        help="Which judges to compare (default: all)",
    )
    compare_parser.add_argument(
        "--single-model",
        default="openrouter/openai/gpt-4o",
        help="Model for single judge (default: gpt-4o)",
    )
    compare_parser.add_argument(
        "--ensemble-model",
        default="openrouter/openai/gpt-4o-mini",
        help="Model for ensemble judges (default: gpt-4o-mini)",
    )
    compare_parser.add_argument(
        "--critic-model",
        default="openrouter/openai/gpt-4o-mini",
        help="Model for critic judges (default: gpt-4o-mini)",
    )
    compare_parser.add_argument(
        "--num-judges",
        type=int,
        default=5,
        help="Number of judges in ensemble (default: 5)",
    )
    compare_parser.add_argument(
        "--num-pairs",
        type=int,
        default=3,
        help="Number of judge+critic pairs (default: 3)",
    )

    # Fact-checking comparison command
    fact_compare_parser = subparsers.add_parser(
        "fact-compare", help="Compare fact-checking judges"
    )
    add_common_args(fact_compare_parser)
    fact_compare_parser.add_argument(
        "--judges",
        nargs="+",
        choices=["single", "ensemble", "critic", "all"],
        default=["all"],
        help="Which fact-checking judges to compare (default: all)",
    )
    fact_compare_parser.add_argument(
        "--single-model",
        default="openrouter/openai/gpt-4o-mini",
        help="Model for single fact-checker (default: gpt-4o-mini)",
    )
    fact_compare_parser.add_argument(
        "--ensemble-model",
        default="openrouter/openai/gpt-4o-mini",
        help="Model for ensemble fact-checkers (default: gpt-4o-mini)",
    )
    fact_compare_parser.add_argument(
        "--critic-model",
        default="openrouter/openai/gpt-4o-mini",
        help="Model for critic fact-checkers (default: gpt-4o-mini)",
    )
    fact_compare_parser.add_argument(
        "--num-judges",
        type=int,
        default=5,
        help="Number of judges in ensemble (default: 5)",
    )
    fact_compare_parser.add_argument(
        "--num-pairs",
        type=int,
        default=3,
        help="Number of judge+critic pairs (default: 3)",
    )

    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        return

    # Run the appropriate command
    if args.command == "single":
        asyncio.run(run_single_judge(args))
    elif args.command == "ensemble":
        asyncio.run(run_ensemble_judge(args))
    elif args.command == "critic":
        asyncio.run(run_critic_judge(args))
    elif args.command == "compare":
        asyncio.run(run_comparison(args))
    elif args.command == "fact-compare":
        asyncio.run(run_fact_comparison(args))


if __name__ == "__main__":
    main()
