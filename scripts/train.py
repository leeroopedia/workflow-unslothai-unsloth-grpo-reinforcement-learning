#!/usr/bin/env python3
"""
GRPO Reinforcement Learning Training Script

End-to-end training pipeline that loads a model, optionally performs SFT warmup,
trains with GRPO using custom reward functions, evaluates on AIME, and saves
the merged model.

Usage:
    python scripts/train.py --config config/default.yaml
    python scripts/train.py --config config/default.yaml --experiment config/experiments/gsm8k_llama3.yaml
    python scripts/train.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from src.utils.config import load_config_with_overrides
from src.data.dataset import (
    load_grpo_dataset,
    prepare_gsm8k_dataset,
    prepare_limo_dataset,
    get_max_prompt_length,
)
from src.models.model import load_model, apply_lora
from src.training.sft_warmup import run_sft_warmup
from src.training.grpo_trainer import run_grpo_training
from src.rewards.functions import (
    match_format_exactly,
    match_format_approximately,
    check_answer_correctness,
    check_numbers,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="GRPO Reinforcement Learning Training",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config/default.yaml",
        help="Path to the base configuration YAML file.",
    )
    parser.add_argument(
        "--experiment",
        type=str,
        default=None,
        help="Path to an experiment override YAML file (merged on top of base config).",
    )
    parser.add_argument(
        "--skip-sft",
        action="store_true",
        help="Skip the SFT warmup stage even if enabled in config.",
    )
    parser.add_argument(
        "--skip-eval",
        action="store_true",
        help="Skip the evaluation stage.",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="Override max_steps in GRPO config.",
    )
    args = parser.parse_args()

    # Load configuration
    config = load_config_with_overrides(args.config, args.experiment)

    if args.max_steps is not None:
        config.setdefault("grpo", {})["max_steps"] = args.max_steps

    model_cfg = config.get("model", {})
    lora_cfg = config.get("lora", {})
    dataset_cfg = config.get("dataset", {})
    saving_cfg = config.get("saving", {})

    # Step 1: Load model
    logger.info("=" * 60)
    logger.info("Step 1: Loading base model")
    logger.info("=" * 60)

    model, tokenizer = load_model(
        model_name=model_cfg.get("name", "meta-llama/Llama-3.2-3B-Instruct"),
        max_seq_length=model_cfg.get("max_seq_length", 2048),
        load_in_4bit=model_cfg.get("load_in_4bit", True),
        dtype=model_cfg.get("dtype"),
        fast_inference=model_cfg.get("fast_inference", True),
        gpu_memory_utilization=model_cfg.get("gpu_memory_utilization", 0.5),
        max_lora_rank=model_cfg.get("max_lora_rank", 64),
    )

    # Apply chat template
    from unsloth.chat_templates import get_chat_template
    tokenizer = get_chat_template(tokenizer, chat_template="chatml")

    # Step 2: Apply LoRA
    logger.info("=" * 60)
    logger.info("Step 2: Applying LoRA adapters")
    logger.info("=" * 60)

    model = apply_lora(
        model,
        rank=lora_cfg.get("rank", 64),
        alpha=lora_cfg.get("alpha", 64),
        dropout=lora_cfg.get("dropout", 0.0),
        target_modules=lora_cfg.get("target_modules"),
        gradient_checkpointing=lora_cfg.get("gradient_checkpointing", "unsloth"),
        random_state=lora_cfg.get("random_state", 3407),
        max_seq_length=model_cfg.get("max_seq_length", 2048),
    )

    # Step 3: Optional SFT warmup
    sft_cfg = config.get("sft_warmup", {})
    if sft_cfg.get("enabled", False) and not args.skip_sft:
        logger.info("=" * 60)
        logger.info("Step 3: Running SFT warmup")
        logger.info("=" * 60)

        sft_dataset = load_grpo_dataset(
            dataset_name=sft_cfg.get("dataset_name", "GAIR/LIMO"),
            split=sft_cfg.get("split", "train"),
        )
        sft_dataset = prepare_limo_dataset(
            sft_dataset,
            tokenizer,
            system_prompt=dataset_cfg.get("system_prompt"),
        )
        model = run_sft_warmup(model, tokenizer, sft_dataset, config)
    else:
        logger.info("Skipping SFT warmup stage")

    # Step 4: Prepare GRPO dataset
    logger.info("=" * 60)
    logger.info("Step 4: Preparing GRPO dataset")
    logger.info("=" * 60)

    grpo_dataset = load_grpo_dataset(
        dataset_name=dataset_cfg.get("name", "openai/gsm8k"),
        split=dataset_cfg.get("split", "train"),
        subset=dataset_cfg.get("subset"),
    )
    grpo_dataset = prepare_gsm8k_dataset(
        grpo_dataset,
        system_prompt=dataset_cfg.get("system_prompt"),
    )

    max_prompt_length = get_max_prompt_length(grpo_dataset, tokenizer)

    # Step 5: GRPO training
    logger.info("=" * 60)
    logger.info("Step 5: Running GRPO training")
    logger.info("=" * 60)

    reward_funcs = [
        match_format_exactly,
        match_format_approximately,
        check_answer_correctness,
        check_numbers,
    ]

    model = run_grpo_training(
        model=model,
        tokenizer=tokenizer,
        train_dataset=grpo_dataset,
        config=config,
        reward_funcs=reward_funcs,
        max_prompt_length=max_prompt_length,
    )

    # Step 6: Evaluation
    if not args.skip_eval:
        eval_cfg = config.get("evaluation", {})
        if eval_cfg.get("enabled", True):
            logger.info("=" * 60)
            logger.info("Step 6: Evaluating model")
            logger.info("=" * 60)

            from src.evaluation.evaluator import evaluate_model
            results = evaluate_model(
                model=model,
                tokenizer=tokenizer,
                model_type="grpo",
                temperature=eval_cfg.get("temperature", 0.3),
                n_sampling=eval_cfg.get("n_sampling", 8),
                max_tokens=eval_cfg.get("max_tokens", 32768),
                top_p=eval_cfg.get("top_p", 0.95),
                seed=eval_cfg.get("seed", 0),
            )
            logger.info("Evaluation results: %s", results)

    # Step 7: Save model
    logger.info("=" * 60)
    logger.info("Step 7: Saving merged model")
    logger.info("=" * 60)

    save_dir = saving_cfg.get("save_directory", "final_merged_model")
    save_method = saving_cfg.get("save_method", "merged_16bit")

    model.save_pretrained_merged(
        save_dir,
        tokenizer,
        save_method=save_method,
    )
    logger.info("Model saved to %s (method: %s)", save_dir, save_method)

    # Optional: push to hub
    if saving_cfg.get("push_to_hub", False):
        hub_repo = saving_cfg.get("hub_repo_id")
        hub_token = saving_cfg.get("hub_token")
        if hub_repo:
            model.push_to_hub_merged(
                hub_repo,
                tokenizer,
                save_method=save_method,
                token=hub_token,
            )
            logger.info("Model pushed to HuggingFace Hub: %s", hub_repo)

    logger.info("=" * 60)
    logger.info("Training pipeline completed successfully!")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
