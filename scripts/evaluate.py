#!/usr/bin/env python3
"""
Evaluate a trained model on AIME math reasoning benchmarks.

Loads a saved model and runs Pass@K evaluation on AIME 2024 and 2025 problems.

Usage:
    python scripts/evaluate.py --model-path final_merged_model
    python scripts/evaluate.py --model-path meta-llama/Llama-3.2-3B-Instruct --n-sampling 16
    python scripts/evaluate.py --help
"""

import argparse
import json
import logging
import sys
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from src.models.model import load_model
from src.evaluation.evaluator import evaluate_model

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate a model on AIME reasoning benchmarks",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--model-path",
        type=str,
        required=True,
        help="HuggingFace model ID or local path to saved model.",
    )
    parser.add_argument(
        "--model-type",
        type=str,
        default="evaluated",
        help="Label for this evaluation run.",
    )
    parser.add_argument(
        "--max-seq-length",
        type=int,
        default=2048,
        help="Maximum sequence length.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.3,
        help="Sampling temperature.",
    )
    parser.add_argument(
        "--n-sampling",
        type=int,
        default=8,
        help="Number of samples per problem (K in Pass@K).",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=32768,
        help="Maximum generation tokens.",
    )
    parser.add_argument(
        "--top-p",
        type=float,
        default=0.95,
        help="Top-p nucleus sampling threshold.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Random seed.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="evaluation_results",
        help="Directory to save evaluation results.",
    )
    parser.add_argument(
        "--load-in-4bit",
        action="store_true",
        default=True,
        help="Load model in 4-bit quantization.",
    )
    args = parser.parse_args()

    logger.info("Loading model from: %s", args.model_path)
    model, tokenizer = load_model(
        model_name=args.model_path,
        max_seq_length=args.max_seq_length,
        load_in_4bit=args.load_in_4bit,
        fast_inference=True,
        gpu_memory_utilization=0.8,
    )

    from unsloth.chat_templates import get_chat_template
    tokenizer = get_chat_template(tokenizer, chat_template="chatml")

    logger.info("Starting evaluation")
    results = evaluate_model(
        model=model,
        tokenizer=tokenizer,
        model_type=args.model_type,
        temperature=args.temperature,
        n_sampling=args.n_sampling,
        max_tokens=args.max_tokens,
        top_p=args.top_p,
        seed=args.seed,
        output_dir=args.output_dir,
    )

    print("\n" + "=" * 60)
    print("EVALUATION RESULTS")
    print("=" * 60)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
