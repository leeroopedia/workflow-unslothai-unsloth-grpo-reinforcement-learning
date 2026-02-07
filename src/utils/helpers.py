"""
Helper utilities for answer extraction, normalization, and comparison.

These functions support reward computation and evaluation by parsing model
outputs and comparing them against ground-truth answers.
"""

import logging
import re
from typing import Optional

logger = logging.getLogger(__name__)


def extract_answer(text: str, start_tag: str = "<answer>", end_tag: str = "</answer>") -> Optional[str]:
    """Extract text between XML-style tags from a model response.

    Args:
        text: The full model response text.
        start_tag: Opening tag to search for.
        end_tag: Closing tag to search for.

    Returns:
        Extracted text between the tags, or None if tags are not found.
    """
    if start_tag not in text or end_tag not in text:
        return None

    start_idx = text.rfind(start_tag) + len(start_tag)
    end_idx = text.rfind(end_tag)

    if start_idx >= end_idx:
        return None

    return text[start_idx:end_idx].strip()


def find_number(text: str) -> Optional[float]:
    """Find the last number in a string.

    Handles integers, decimals, and negative numbers. Strips common symbols
    like commas, dollar signs, and percent signs before parsing.

    Args:
        text: String to search for numbers.

    Returns:
        The last number found as a float, or None if no number is found.
    """
    if text is None:
        return None

    text = remove_symbols(text)
    numbers = re.findall(r"-?\d+\.?\d*", text)

    if not numbers:
        return None

    try:
        return float(numbers[-1])
    except ValueError:
        return None


def remove_symbols(text: str) -> str:
    """Remove common formatting symbols from a string.

    Strips commas, dollar signs, and percent signs that commonly appear
    in numerical answers.

    Args:
        text: Input string.

    Returns:
        Cleaned string with symbols removed.
    """
    text = text.replace(",", "")
    text = text.replace("$", "")
    text = text.replace("%", "")
    return text


def normalize_answer(answer: str) -> Optional[float]:
    """Normalize an answer string to a float for comparison.

    Handles strings that may contain formatting symbols, units, or
    extra whitespace.

    Args:
        answer: Answer string to normalize.

    Returns:
        Normalized float value, or None if parsing fails.
    """
    if answer is None:
        return None

    cleaned = remove_symbols(answer.strip())

    try:
        return float(cleaned)
    except ValueError:
        return find_number(cleaned)


def evaluate_answer_correctness(extracted_answer: str, ground_truth: str) -> float:
    """Evaluate how correct an extracted answer is compared to ground truth.

    Uses a tiered scoring system:
    - 3.0: Exact match after normalization
    - 1.5: Match after stripping whitespace
    - 1.0: Ratio within 0.9-1.1
    - 0.5: Ratio within 0.8-1.2
    - -1.5: Incorrect

    Args:
        extracted_answer: The answer extracted from model output.
        ground_truth: The correct answer.

    Returns:
        Score as a float.
    """
    if extracted_answer is None:
        return -1.5

    pred = normalize_answer(extracted_answer)
    truth = normalize_answer(ground_truth)

    if pred is None or truth is None:
        return -1.5

    # Exact match
    if pred == truth:
        return 3.0

    # Close match (handle floating point)
    if abs(pred - truth) < 1e-6:
        return 1.5

    # Ratio-based matching
    if truth != 0:
        ratio = pred / truth
        if 0.9 <= ratio <= 1.1:
            return 1.0
        if 0.8 <= ratio <= 1.2:
            return 0.5

    return -1.5


def extract_hash_answer(text: str) -> Optional[str]:
    """Extract the answer from GSM8K format (after ####).

    Args:
        text: GSM8K answer text containing #### delimiter.

    Returns:
        The answer string after ####, or None if not found.
    """
    if "####" not in text:
        return None
    return text.split("####")[-1].strip()
