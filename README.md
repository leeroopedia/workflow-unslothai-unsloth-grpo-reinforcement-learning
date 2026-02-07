# GRPO Reinforcement Learning with Unsloth

> Train reasoning capabilities in large language models using Group Relative Policy Optimization (GRPO) with custom reward functions and Unsloth's memory-efficient RL pipeline.

## Overview

### What is this?

This workflow trains language models to produce structured, step-by-step reasoning and correct answers using reinforcement learning. Instead of relying solely on supervised examples, the model generates multiple candidate responses, scores them against reward functions, and learns to favor higher-quality outputs over time.

### Why use this?

Standard fine-tuning teaches a model to imitate examples, but it cannot teach the model to *reason*. GRPO enables models to discover effective reasoning strategies through trial and error, guided by reward signals. Unsloth's implementation uses 80% less VRAM and supports 7x longer context windows compared to standard GRPO, making RL training accessible on consumer GPUs.

Without this workflow, training reasoning models requires expensive infrastructure and careful engineering of memory-efficient batching, which Unsloth handles automatically.

### When to use this?

Use this workflow when you have:

- A dataset with **verifiable ground-truth answers** (math, code, factual QA)
- A goal of training **structured reasoning** (chain-of-thought with explicit answer extraction)
- Limited GPU memory but need to run RL training

**Example use cases:**

- Training a math reasoning model on GSM8K or MATH datasets
- Building a DeepSeek-R1-style reasoning model from an instruction-tuned base
- Adding chain-of-thought capabilities to a domain-specific model
- Improving answer accuracy through reward-guided optimization

---

## Quick Start

### Prerequisites

- Python 3.10+
- NVIDIA GPU with at least 16 GB VRAM (24 GB+ recommended)
- CUDA 12.1+

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-unslothai-unsloth-grpo-reinforcement-learning.git
cd workflow-unslothai-unsloth-grpo-reinforcement-learning
pip install -r requirements.txt
```

### Basic Usage

```bash
# Run the full training pipeline with default config
python scripts/train.py --config config/default.yaml

# Run with an experiment override
python scripts/train.py --config config/default.yaml --experiment config/experiments/gsm8k_llama3.yaml

# Skip SFT warmup and evaluation for faster iteration
python scripts/train.py --config config/default.yaml --skip-sft --skip-eval --max-steps 100
```

---

## Project Structure

```
workflow-unslothai-unsloth-grpo-reinforcement-learning/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   ├── default.yaml                 # Default hyperparameters
│   └── experiments/
│       └── gsm8k_llama3.yaml        # GSM8K + Llama-3.2-3B experiment
├── src/
│   ├── __init__.py
│   ├── data/
│   │   ├── __init__.py
│   │   └── dataset.py               # Dataset loading and formatting
│   ├── models/
│   │   ├── __init__.py
│   │   └── model.py                 # Model loading and LoRA injection
│   ├── training/
│   │   ├── __init__.py
│   │   ├── sft_warmup.py            # Optional SFT warmup stage
│   │   └── grpo_trainer.py          # GRPO training loop
│   ├── rewards/
│   │   ├── __init__.py
│   │   └── functions.py             # Reward functions for GRPO
│   ├── evaluation/
│   │   ├── __init__.py
│   │   └── evaluator.py             # AIME benchmark evaluation
│   └── utils/
│       ├── __init__.py
│       ├── config.py                # YAML config loading/merging
│       └── helpers.py               # Answer extraction and comparison
└── scripts/
    ├── train.py                     # Main training entry point
    ├── evaluate.py                  # Standalone evaluation
    └── export.py                    # Model export and Hub upload
```

**Why this structure?** This is an ML training workflow, so the code is organized by responsibility: data loading, model setup, training loops, reward definitions, and evaluation. The `config/` directory separates hyperparameters from code, and `scripts/` provides clear entry points. Reward functions are isolated in their own module to make it easy to add custom domain-specific rewards.

---

## Configuration

All hyperparameters live in YAML files under `config/`. The default config (`config/default.yaml`) documents every parameter. Experiment configs override specific values.

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `model.name` | HuggingFace model ID | `meta-llama/Llama-3.2-3B-Instruct` |
| `model.max_seq_length` | Maximum context length | `2048` |
| `model.fast_inference` | Enable vLLM for generation | `true` |
| `lora.rank` | LoRA rank (higher = more expressive) | `64` |
| `grpo.num_generations` | Rollouts per prompt | `8` |
| `grpo.learning_rate` | GRPO learning rate | `5e-6` |
| `grpo.max_steps` | Total training steps | `1000` |
| `grpo.loss_type` | RL loss variant | `grpo` |
| `sft_warmup.enabled` | Run SFT before GRPO | `false` |

---

## Detailed Usage

### Step-by-Step Guide

The training pipeline follows seven stages:

1. **Base Model Loading** - Load a quantized model with vLLM inference engine
2. **LoRA Adapter Injection** - Apply parameter-efficient adapters for training
3. **SFT Warmup** (optional) - Supervised fine-tuning on curated reasoning data
4. **Dataset Preparation** - Format GSM8K prompts with system instructions
5. **GRPO Training** - RL training with multiple reward functions
6. **Evaluation** - Pass@K evaluation on AIME math problems
7. **Model Saving** - Merge LoRA adapters and save the final model

### Reward Functions

The workflow includes four reward functions that score model outputs:

| Function | What it checks | Score range |
|----------|---------------|-------------|
| `match_format_exactly` | Correct `<reasoning>` and `<answer>` tags | 0.0 to 3.0 |
| `match_format_approximately` | Partial tag presence | -4.0 to 2.0 |
| `check_answer_correctness` | Numerical match with ground truth | -1.5 to 3.0 |
| `check_numbers` | Correct number in answer tags | -0.5 to 1.5 |

### Custom Reward Functions

Add your own reward functions by following this signature:

```python
def my_reward(completions: list[str], answer: list[str] = None, **kwargs) -> list[float]:
    """Return a score for each completion."""
    scores = []
    for completion in completions:
        # Your scoring logic here
        scores.append(1.0 if meets_criteria(completion) else 0.0)
    return scores
```

Pass custom functions via the `reward_funcs` parameter in `run_grpo_training()`.

### Advanced Options

```bash
# Evaluate a saved model
python scripts/evaluate.py --model-path final_merged_model --n-sampling 16

# Export model to HuggingFace Hub
python scripts/export.py --model-path final_merged_model --push-to-hub user/my-model

# Export as LoRA only (smaller)
python scripts/export.py --model-path final_merged_model --save-method lora
```

### Environment Variables

| Variable | Description |
|----------|-------------|
| `HF_TOKEN` | HuggingFace token for gated models and Hub uploads |
| `CUDA_VISIBLE_DEVICES` | GPU selection (e.g., `0,1`) |

---

## References

- [Unsloth Repository](https://github.com/unslothai/unsloth) - Core optimization library
- [Unsloth RL Guide](https://unsloth.ai/docs/get-started/reinforcement-learning-rl-guide) - Official RL documentation
- [GRPO Paper (DeepSeekMath)](https://arxiv.org/abs/2402.03300) - Group Relative Policy Optimization
- [TRL Library](https://github.com/huggingface/trl) - Transformer Reinforcement Learning
- [Memory-Efficient GRPO](https://unsloth.ai/docs/new/grpo-long-context) - Unsloth's batching optimizations

---

## License

This project is provided under the Apache 2.0 License. See the Unsloth repository for its specific licensing terms.
