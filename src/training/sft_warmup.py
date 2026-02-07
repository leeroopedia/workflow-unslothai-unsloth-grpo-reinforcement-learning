"""
Optional SFT warmup stage before GRPO training.

Performs supervised fine-tuning on curated reasoning examples (e.g., LIMO dataset)
to establish baseline instruction-following and format compliance. Uses
train_on_responses_only to focus learning on the assistant's reasoning trace,
masking loss on system and user tokens.
"""

import logging
from typing import Any, Dict, Optional

from datasets import Dataset
from transformers import TrainingArguments
from trl import SFTTrainer, SFTConfig
from unsloth import is_bfloat16_supported
from unsloth.chat_templates import train_on_responses_only

logger = logging.getLogger(__name__)


def run_sft_warmup(
    model: Any,
    tokenizer: Any,
    train_dataset: Dataset,
    config: Dict[str, Any],
    instruction_part: Optional[str] = None,
    response_part: Optional[str] = None,
) -> Any:
    """Run SFT warmup training on the model.

    Trains the model on high-quality reasoning examples before transitioning
    to GRPO. Uses train_on_responses_only to mask loss on non-assistant tokens.

    Args:
        model: PeftModel with LoRA adapters.
        tokenizer: Configured tokenizer with chat template.
        train_dataset: Formatted SFT dataset with 'text' column.
        config: SFT warmup configuration dictionary.
        instruction_part: Token delimiter for instruction parts.
            Auto-detected from tokenizer if None.
        response_part: Token delimiter for response parts.
            Auto-detected from tokenizer if None.

    Returns:
        Trained model after SFT warmup.
    """
    sft_config = config.get("sft_warmup", {})

    training_args = SFTConfig(
        per_device_train_batch_size=sft_config.get("per_device_train_batch_size", 2),
        gradient_accumulation_steps=sft_config.get("gradient_accumulation_steps", 4),
        warmup_steps=sft_config.get("warmup_steps", 5),
        num_train_epochs=sft_config.get("num_train_epochs", 1),
        learning_rate=sft_config.get("learning_rate", 2e-4),
        fp16=not is_bfloat16_supported(),
        bf16=is_bfloat16_supported(),
        logging_steps=1,
        optim=sft_config.get("optim", "adamw_8bit"),
        weight_decay=sft_config.get("weight_decay", 0.01),
        lr_scheduler_type=sft_config.get("lr_scheduler_type", "linear"),
        seed=sft_config.get("seed", 3407),
        output_dir=config.get("saving", {}).get("output_dir", "outputs"),
        report_to="none",
    )

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_dataset,
        args=training_args,
        dataset_text_field="text",
        max_seq_length=config.get("model", {}).get("max_seq_length", 2048),
    )

    # Mask loss on instruction tokens, only train on response tokens
    if instruction_part or response_part:
        trainer = train_on_responses_only(
            trainer,
            instruction_part=instruction_part or "",
            response_part=response_part or "",
        )

    logger.info("Starting SFT warmup training")
    trainer.train()
    logger.info("SFT warmup completed")

    return model
