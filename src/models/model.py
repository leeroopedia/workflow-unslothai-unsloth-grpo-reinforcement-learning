"""
Model loading and LoRA adapter injection using Unsloth.

Wraps Unsloth's FastLanguageModel API to provide a clean interface for
loading quantized models and applying LoRA adapters for GRPO training.
"""

import logging
from typing import Any, Dict, List, Optional, Tuple

from unsloth import FastLanguageModel

logger = logging.getLogger(__name__)


def load_model(
    model_name: str,
    max_seq_length: int = 2048,
    load_in_4bit: bool = True,
    dtype: Optional[Any] = None,
    fast_inference: bool = True,
    gpu_memory_utilization: float = 0.5,
    max_lora_rank: int = 64,
) -> Tuple[Any, Any]:
    """Load a pretrained model with Unsloth optimizations.

    Uses Unsloth's unified loader to load the model with 4-bit quantization,
    optimized kernels, and optional vLLM fast inference engine for GRPO
    generation rollouts.

    Args:
        model_name: HuggingFace model ID or local path.
        max_seq_length: Maximum context length.
        load_in_4bit: Enable 4-bit QLoRA quantization.
        dtype: Compute dtype (None for auto-detection of bf16/fp16).
        fast_inference: Enable vLLM engine for batched generation.
        gpu_memory_utilization: Fraction of GPU memory for vLLM.
        max_lora_rank: Maximum LoRA rank for vLLM compatibility.

    Returns:
        Tuple of (model, tokenizer).
    """
    logger.info("Loading model: %s", model_name)
    logger.info(
        "Config: max_seq_length=%d, load_in_4bit=%s, fast_inference=%s",
        max_seq_length,
        load_in_4bit,
        fast_inference,
    )

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_name,
        max_seq_length=max_seq_length,
        dtype=dtype,
        load_in_4bit=load_in_4bit,
        fast_inference=fast_inference,
        gpu_memory_utilization=gpu_memory_utilization,
        max_lora_rank=max_lora_rank,
    )

    logger.info("Model loaded successfully")
    return model, tokenizer


def apply_lora(
    model: Any,
    rank: int = 64,
    alpha: int = 64,
    dropout: float = 0.0,
    target_modules: Optional[List[str]] = None,
    gradient_checkpointing: str = "unsloth",
    random_state: int = 3407,
    max_seq_length: int = 2048,
    use_rslora: bool = False,
) -> Any:
    """Apply LoRA adapters to the model for parameter-efficient training.

    Injects low-rank adapters into the specified linear layers using Unsloth's
    optimized LoRA implementation with fused kernels.

    Args:
        model: Base model from load_model().
        rank: LoRA rank (higher = more parameters, more expressive).
        alpha: LoRA scaling factor (typically set equal to rank).
        dropout: Dropout probability for LoRA layers.
        target_modules: List of module names to apply LoRA to.
        gradient_checkpointing: Checkpointing strategy ("unsloth" for memory-efficient).
        random_state: Random seed for reproducibility.
        max_seq_length: Maximum sequence length.
        use_rslora: Whether to use rank-stabilized LoRA.

    Returns:
        PeftModel with LoRA adapters applied.
    """
    if target_modules is None:
        target_modules = [
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ]

    logger.info("Applying LoRA: rank=%d, alpha=%d, targets=%s", rank, alpha, target_modules)

    model = FastLanguageModel.get_peft_model(
        model,
        r=rank,
        lora_alpha=alpha,
        lora_dropout=dropout,
        target_modules=target_modules,
        use_gradient_checkpointing=gradient_checkpointing,
        random_state=random_state,
        max_seq_length=max_seq_length,
        use_rslora=use_rslora,
    )

    logger.info("LoRA adapters applied successfully")
    return model
