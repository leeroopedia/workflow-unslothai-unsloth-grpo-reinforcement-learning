"""
GRPO (Group Relative Policy Optimization) training loop.

Implements the core RL training stage where the model generates multiple
candidate completions per prompt, scores them with reward functions, and
updates the policy to favor higher-reward completions. Uses Unsloth's patched
GRPOTrainer for memory-efficient batching and optimized gradient computation.
"""

import logging
from typing import Any, Callable, Dict, List, Optional

from datasets import Dataset
from trl import GRPOConfig, GRPOTrainer
from unsloth import FastLanguageModel, is_bfloat16_supported

from src.rewards.functions import (
    match_format_exactly,
    match_format_approximately,
    check_answer_correctness,
    check_numbers,
)

logger = logging.getLogger(__name__)


def run_grpo_training(
    model: Any,
    tokenizer: Any,
    train_dataset: Dataset,
    config: Dict[str, Any],
    reward_funcs: Optional[List[Callable]] = None,
    max_prompt_length: Optional[int] = None,
) -> Any:
    """Run GRPO reinforcement learning training.

    Patches TRL's GRPOTrainer with Unsloth optimizations and trains the model
    using multiple reward functions. For each batch, the model generates
    `num_generations` candidate completions per prompt, scores them, and
    optimizes the policy toward higher-reward outputs.

    Args:
        model: PeftModel with LoRA adapters (after optional SFT warmup).
        tokenizer: Configured tokenizer with chat template.
        train_dataset: Formatted dataset with 'prompt' and 'answer' columns.
        config: GRPO configuration dictionary.
        reward_funcs: List of reward function callables. If None, uses the
            default set (format, approximate format, correctness, numbers).
        max_prompt_length: Maximum prompt length in tokens. If None, uses a
            reasonable default based on max_seq_length.

    Returns:
        Trained model after GRPO optimization.
    """
    from unsloth import PatchFastRL
    PatchFastRL("grpo", FastLanguageModel)

    grpo_config = config.get("grpo", {})
    model_config = config.get("model", {})
    max_seq_length = model_config.get("max_seq_length", 2048)

    if max_prompt_length is None:
        max_prompt_length = max_seq_length // 2

    max_completion_length = grpo_config.get("max_completion_length")
    if max_completion_length is None:
        max_completion_length = max_seq_length - max_prompt_length

    if reward_funcs is None:
        reward_funcs = [
            match_format_exactly,
            match_format_approximately,
            check_answer_correctness,
            check_numbers,
        ]

    training_args = GRPOConfig(
        learning_rate=grpo_config.get("learning_rate", 5e-6),
        weight_decay=grpo_config.get("weight_decay", 0.1),
        warmup_ratio=grpo_config.get("warmup_ratio", 0.1),
        lr_scheduler_type=grpo_config.get("lr_scheduler_type", "cosine"),
        optim=grpo_config.get("optim", "adamw_torch_fused"),
        logging_steps=grpo_config.get("logging_steps", 1),
        per_device_train_batch_size=grpo_config.get("per_device_train_batch_size", 1),
        gradient_accumulation_steps=grpo_config.get("gradient_accumulation_steps", 4),
        num_generations=grpo_config.get("num_generations", 8),
        max_prompt_length=max_prompt_length,
        max_completion_length=max_completion_length,
        max_steps=grpo_config.get("max_steps", 1000),
        save_steps=grpo_config.get("save_steps", 250),
        max_grad_norm=grpo_config.get("max_grad_norm", 0.1),
        seed=grpo_config.get("seed", 3407),
        output_dir=config.get("saving", {}).get("output_dir", "outputs"),
        report_to="none",
        fp16=not is_bfloat16_supported(),
        bf16=is_bfloat16_supported(),
    )

    logger.info(
        "GRPO config: lr=%s, num_generations=%d, max_completion=%d, max_steps=%d",
        training_args.learning_rate,
        training_args.num_generations,
        training_args.max_completion_length,
        training_args.max_steps,
    )

    trainer = GRPOTrainer(
        model=model,
        processing_class=tokenizer,
        reward_funcs=reward_funcs,
        args=training_args,
        train_dataset=train_dataset,
    )

    logger.info("Starting GRPO training with %d reward functions", len(reward_funcs))
    trainer.train()
    logger.info("GRPO training completed")

    return model
