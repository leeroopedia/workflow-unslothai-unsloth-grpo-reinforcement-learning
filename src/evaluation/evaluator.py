"""
Model evaluation on reasoning benchmarks.

Evaluates trained models on math reasoning tasks (AIME, GSM8K) using
Pass@K sampling to measure reasoning quality. Supports comparison across
multiple training stages (base, SFT, GRPO).
"""

import json
import logging
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


def extract_aime_answer(response: str) -> Optional[int]:
    """Extract a numerical answer from an AIME-format response.

    AIME answers are integers between 0 and 999. Tries multiple extraction
    patterns in order of specificity.

    Args:
        response: Full model response text.

    Returns:
        Extracted integer answer, or None if extraction fails.
    """
    patterns = [
        r"[Tt]he\s+answer\s+is\s+(\d+)",
        r"[Tt]herefore,?\s+the\s+answer\s+is\s+(\d+)",
        r"\\boxed\{(\d+)\}",
        r"\$\\boxed\{(\d+)\}\$",
        r"[Aa]nswer:\s*(\d+)",
    ]

    for pattern in patterns:
        match = re.search(pattern, response)
        if match:
            val = int(match.group(1))
            if 0 <= val <= 999:
                return val

    # Fallback: last 1-3 digit number in valid AIME range
    numbers = re.findall(r"\b(\d{1,3})\b", response)
    for num_str in reversed(numbers):
        val = int(num_str)
        if 0 <= val <= 999:
            return val

    return None


def evaluate_model(
    model: Any,
    tokenizer: Any,
    model_type: str = "base",
    temperature: float = 0.3,
    n_sampling: int = 8,
    max_tokens: int = 32768,
    top_p: float = 0.95,
    seed: int = 0,
    output_dir: str = "evaluation_results",
) -> Dict[str, Any]:
    """Evaluate a model on AIME math reasoning problems.

    Generates multiple responses per problem using vLLM fast_generate and
    measures Pass@K accuracy (at least one correct answer in K samples).

    Args:
        model: Model with fast_generate method (vLLM engine).
        tokenizer: HuggingFace tokenizer with chat template.
        model_type: Label for this evaluation run (e.g., "base", "sft", "grpo").
        temperature: Sampling temperature.
        n_sampling: Number of samples per problem (K in Pass@K).
        max_tokens: Maximum generation length.
        top_p: Top-p nucleus sampling threshold.
        seed: Random seed for reproducibility.
        output_dir: Directory to save evaluation results.

    Returns:
        Dictionary with accuracy, Pass@K, per-dataset breakdowns, and
        token usage statistics.
    """
    try:
        from vllm import SamplingParams
    except ImportError:
        logger.error("vllm is required for evaluation. Install with: pip install vllm")
        return {"error": "vllm not installed"}

    try:
        from datasets import load_dataset
    except ImportError:
        logger.error("datasets is required for evaluation.")
        return {"error": "datasets not installed"}

    # Load AIME problems
    aime_problems = _load_aime_problems()
    if not aime_problems:
        logger.warning("No AIME problems loaded. Skipping evaluation.")
        return {"error": "no problems loaded"}

    sampling_params = SamplingParams(
        temperature=temperature,
        n=n_sampling,
        max_tokens=max_tokens,
        top_p=top_p,
        seed=seed,
    )

    results = {
        "model_type": model_type,
        "total_problems": len(aime_problems),
        "correct_answers": 0,
        "accuracy": 0.0,
        "source_stats": {},
        "temperature": temperature,
        "n_sampling": n_sampling,
    }

    correct = 0
    for problem in aime_problems:
        prompt_text = tokenizer.apply_chat_template(
            problem["prompt"],
            tokenize=False,
            add_generation_prompt=True,
        )

        outputs = model.fast_generate(
            [prompt_text],
            sampling_params=sampling_params,
        )

        # Check if any of the K samples got the right answer
        any_correct = False
        for output in outputs[0].outputs:
            extracted = extract_aime_answer(output.text)
            if extracted is not None and str(extracted) == str(problem["answer"]):
                any_correct = True
                break

        if any_correct:
            correct += 1

        # Track per-source statistics
        source = problem.get("source_dataset", "unknown")
        if source not in results["source_stats"]:
            results["source_stats"][source] = {"total": 0, "correct": 0}
        results["source_stats"][source]["total"] += 1
        if any_correct:
            results["source_stats"][source]["correct"] += 1

    results["correct_answers"] = correct
    results["accuracy"] = correct / len(aime_problems) if aime_problems else 0.0

    # Save results
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    results_file = output_path / f"aime_results_{model_type}.json"
    with open(results_file, "w") as f:
        json.dump(results, f, indent=2)

    logger.info(
        "Evaluation [%s]: %d/%d correct (%.1f%%)",
        model_type,
        correct,
        len(aime_problems),
        results["accuracy"] * 100,
    )

    return results


def _load_aime_problems() -> List[Dict[str, Any]]:
    """Load AIME evaluation problems from HuggingFace or local cache.

    Returns:
        List of problem dictionaries with 'prompt', 'answer', and 'source_dataset'.
    """
    import urllib.request
    import tempfile

    datasets_urls = {
        "test2024": "https://raw.githubusercontent.com/GAIR-NLP/AIME-Preview/main/eval/data/aime/test2024.jsonl",
        "test2025-I": "https://raw.githubusercontent.com/GAIR-NLP/AIME-Preview/main/eval/data/aime/test2025-I.jsonl",
        "test2025-II": "https://raw.githubusercontent.com/GAIR-NLP/AIME-Preview/main/eval/data/aime/test2025-II.jsonl",
    }

    system_prompt = (
        "You are a math expert. Solve the problem step by step. "
        "Put your final integer answer (0-999) at the end."
    )

    problems = []
    for source_name, url in datasets_urls.items():
        try:
            with urllib.request.urlopen(url, timeout=30) as response:
                for line in response.read().decode("utf-8").strip().split("\n"):
                    if not line.strip():
                        continue
                    item = json.loads(line)
                    problems.append({
                        "prompt": [
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": f"Problem: {item['problem']}"},
                        ],
                        "answer": str(item.get("answer", "")),
                        "source_dataset": source_name,
                    })
        except Exception as e:
            logger.warning("Failed to load %s: %s", source_name, e)

    logger.info("Loaded %d AIME problems", len(problems))
    return problems
