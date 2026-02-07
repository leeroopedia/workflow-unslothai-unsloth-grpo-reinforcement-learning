#!/usr/bin/env python3
"""
Export a trained model to various formats.

Supports merging LoRA adapters and saving as SafeTensors, GGUF, or pushing
to HuggingFace Hub.

Usage:
    python scripts/export.py --model-path final_merged_model --save-method merged_16bit
    python scripts/export.py --model-path final_merged_model --push-to-hub user/model-name
    python scripts/export.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from src.models.model import load_model

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export a trained model to various formats",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--model-path",
        type=str,
        required=True,
        help="Path to the trained model.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="exported_model",
        help="Output directory for the exported model.",
    )
    parser.add_argument(
        "--save-method",
        type=str,
        default="merged_16bit",
        choices=["merged_16bit", "merged_4bit", "lora"],
        help="Save method for the model.",
    )
    parser.add_argument(
        "--push-to-hub",
        type=str,
        default=None,
        help="HuggingFace Hub repo ID to push to (e.g., 'user/model-name').",
    )
    parser.add_argument(
        "--hub-token",
        type=str,
        default=None,
        help="HuggingFace API token for Hub upload.",
    )
    parser.add_argument(
        "--max-seq-length",
        type=int,
        default=2048,
        help="Maximum sequence length.",
    )
    args = parser.parse_args()

    logger.info("Loading model from: %s", args.model_path)
    model, tokenizer = load_model(
        model_name=args.model_path,
        max_seq_length=args.max_seq_length,
        load_in_4bit=True,
        fast_inference=False,
    )

    # Save locally
    logger.info("Saving model to %s (method: %s)", args.output_dir, args.save_method)
    model.save_pretrained_merged(
        args.output_dir,
        tokenizer,
        save_method=args.save_method,
    )
    logger.info("Model saved successfully")

    # Push to hub if requested
    if args.push_to_hub:
        logger.info("Pushing to HuggingFace Hub: %s", args.push_to_hub)
        model.push_to_hub_merged(
            args.push_to_hub,
            tokenizer,
            save_method=args.save_method,
            token=args.hub_token,
        )
        logger.info("Model pushed successfully")

    logger.info("Export completed")


if __name__ == "__main__":
    main()
