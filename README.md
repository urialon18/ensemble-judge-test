# Ensemble Judge Test

A comprehensive framework for evaluating and comparing different LLM judge approaches including single judges, ensemble methods, and critic-based systems.

## 🎯 Overview

This project implements and benchmarks three distinct LLM judge architectures:

- **Single Judge**: Direct evaluation using a single LLM
- **Ensemble Judge**: Multiple judges with majority voting for robust decisions
- **Critic Judge**: Judge + critic pairs for enhanced accuracy through self-reflection

The framework supports both general text comparison and specialized fact-checking tasks.

## ✨ Features

- **Multiple Judge Types**: Compare single, ensemble, and critic approaches
- **Dual Task Support**: General comparison and fact-checking evaluation
- **Comprehensive Metrics**: Accuracy, cost, latency, and detailed analysis
- **Flexible Models**: Works with any LiteLLM-supported model via OpenRouter
- **Concurrent Evaluation**: Optimized async processing for fast benchmarks
- **CSV Export**: Detailed results export for further analysis

## 🚀 Quick Start

### Prerequisites

- Python 3.11+
- OpenRouter API key

### Installation

```bash
# Clone the repository
git clone <your-repo-url>
cd ensemble-judge-test

# Install dependencies
uv sync

# Set your API key
export OPENROUTER_API_KEY="your-api-key-here"
```

### Basic Usage

```bash
# Compare all judge types
uv run main.py compare

# Evaluate single judge only
uv run main.py single --model openrouter/openai/gpt-4o

# Test ensemble with 3 judges
uv run main.py ensemble --num-judges 3

# Compare fact-checking judges
uv run main.py fact-compare

# Limit to 10 samples and save results
uv run main.py compare --max-samples 10 --output results.csv
```

## 📊 Judge Types

### Single Judge
Direct evaluation using one LLM instance.
- **Pros**: Fast, cost-effective
- **Cons**: Single point of failure, no diversity

### Ensemble Judge  
Multiple judges vote on each decision (majority rule).
- **Pros**: Robust against individual judge errors
- **Cons**: Higher cost, slower evaluation

### Critic Judge
Judge makes initial decision, critic reviews and potentially overrides.
- **Pros**: Self-correction, maintains efficiency
- **Cons**: More complex, potential for critic errors

## 🔧 Command Reference

### General Commands

```bash
# Single judge evaluation
uv run main.py single [--model MODEL] [--max-samples N] [--output FILE]

# Ensemble evaluation  
uv run main.py ensemble [--num-judges N] [--model MODEL] [--max-samples N]

# Critic evaluation
uv run main.py critic [--num-pairs N] [--model MODEL] [--max-samples N]

# Compare all approaches
uv run main.py compare [--judges single ensemble critic] [--max-samples N]
```

### Fact-Checking Commands

```bash
# Compare fact-checking judges
uv run main.py fact-compare [--judges single ensemble critic]
```

### Common Options

- `--model`: LLM model to use (default: `openrouter/openai/gpt-4o-mini`)
- `--max-samples`: Limit evaluation samples (default: all available)
- `--output`: Save detailed results to CSV file
- `--num-judges`: Number of judges in ensemble (default: 5)
- `--num-pairs`: Number of judge+critic pairs (default: 3)

## 📁 Project Structure

```
ensemble-judge-test/
├── src/
│   ├── judges/           # Judge implementations
│   │   ├── base.py      # Base judge interface
│   │   ├── single.py    # Single judge
│   │   ├── ensemble.py  # Ensemble judge
│   │   ├── critic.py    # Critic judge
│   │   └── fact_*.py    # Fact-checking variants
│   ├── evaluation/      # Evaluation framework
│   │   ├── evaluator.py # Core evaluation logic
│   │   └── metrics.py   # Result analysis
│   ├── llm_client.py    # LLM interface
│   └── *_loader.py      # Dataset loaders
├── data/                # Sample datasets
├── results/             # Output directory
└── main.py             # CLI entry point
```

## 🧪 Datasets

The framework includes sample datasets for testing:

- **Judge Samples**: 30-50 comparison tasks for general evaluation
- **ExpertQA Samples**: 50 fact-checking tasks from expert knowledge

## 📈 Example Output

```
=== Comparison Summary ===
Judge           Accuracy    Total Cost    Total Latency
----------------------------------------------------------
single            86.7%    $0.002456           2.34s
ensemble          90.0%    $0.012280          11.67s  
critic            88.3%    $0.004912           4.89s
```

## 🛠️ Development

### Adding New Judge Types

1. Inherit from `BaseJudge` in `src/judges/base.py`
2. Implement `evaluate_sample()` method
3. Add CLI integration in `main.py`

### Custom Datasets

1. Create loader in `src/` following existing patterns
2. Update `JudgeEvaluator` to support your dataset type

## 📄 License

MIT License - see [LICENSE](LICENSE) for details.

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

---

**Note**: This project requires an OpenRouter API key for LLM access. Costs are typically very low (< $0.01 per evaluation run).