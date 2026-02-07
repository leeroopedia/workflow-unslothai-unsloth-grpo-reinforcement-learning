"""
Reward functions for GRPO training.

Each reward function takes prompts, completions, and optional keyword arguments
(such as ground-truth answers) and returns a list of float scores. Multiple
reward functions can be combined to guide GRPO policy optimization along
different quality dimensions.

Function signature convention:
    reward_func(completions, *, prompts=None, answer=None, **kwargs) -> list[float]
"""

import logging
import re
from typing import List, Optional

from src.utils.helpers import extract_answer, find_number, normalize_answer

logger = logging.getLogger(__name__)


def match_format_exactly(completions: List[str], **kwargs) -> List[float]:
    """Reward exact format compliance with required XML tags.

    Checks that completions contain properly structured <reasoning> and <answer>
    tags. Awards full credit only for exact format match.

    Args:
        completions: List of model-generated completion strings.

    Returns:
        List of reward scores (3.0 for match, 0.0 otherwise).
    """
    pattern = r"<reasoning>[\s\S]+?</reasoning>\s*<answer>[\s\S]+?</answer>"
    rewards = []
    for completion in completions:
        text = completion if isinstance(completion, str) else completion[0]["content"]
        if re.search(pattern, text, re.DOTALL):
            rewards.append(3.0)
        else:
            rewards.append(0.0)
    return rewards


def match_format_approximately(completions: List[str], **kwargs) -> List[float]:
    """Reward partial format compliance with gradual scoring.

    Awards partial credit for having some but not all expected tags. This
    encourages the model to move toward correct formatting even when it
    does not yet produce perfect structure.

    Scoring:
        +0.5 per correct tag occurrence
        -1.0 for incorrect tag count (extra or missing)

    Args:
        completions: List of model-generated completion strings.

    Returns:
        List of partial reward scores.
    """
    expected_tags = ["<reasoning>", "</reasoning>", "<answer>", "</answer>"]
    rewards = []
    for completion in completions:
        text = completion if isinstance(completion, str) else completion[0]["content"]
        score = 0.0
        for tag in expected_tags:
            count = text.count(tag)
            if count == 1:
                score += 0.5
            elif count > 1:
                score -= 1.0
        rewards.append(score)
    return rewards


def check_answer_correctness(
    completions: List[str],
    answer: Optional[List[str]] = None,
    **kwargs,
) -> List[float]:
    """Reward correctness of the extracted answer vs. ground truth.

    Extracts the answer from <answer> tags and compares it numerically
    against the ground-truth answer using tiered scoring.

    Scoring:
        +3.0: Exact match
        +1.5: Match after stripping
        +1.0: Ratio within 0.9-1.1
        +0.5: Ratio within 0.8-1.2
        -1.5: Incorrect or missing

    Args:
        completions: List of model-generated completion strings.
        answer: List of ground-truth answer strings.

    Returns:
        List of correctness scores.
    """
    if answer is None:
        return [0.0] * len(completions)

    rewards = []
    for completion, truth in zip(completions, answer):
        text = completion if isinstance(completion, str) else completion[0]["content"]
        extracted = extract_answer(text)
        pred = normalize_answer(extracted) if extracted else None
        gt = normalize_answer(truth)

        if pred is None or gt is None:
            rewards.append(-1.5)
            continue

        if pred == gt:
            rewards.append(3.0)
        elif abs(pred - gt) < 1e-6:
            rewards.append(1.5)
        elif gt != 0 and 0.9 <= pred / gt <= 1.1:
            rewards.append(1.0)
        elif gt != 0 and 0.8 <= pred / gt <= 1.2:
            rewards.append(0.5)
        else:
            rewards.append(-1.5)
    return rewards


def check_numbers(
    completions: List[str],
    answer: Optional[List[str]] = None,
    **kwargs,
) -> List[float]:
    """Reward presence of a correct numerical answer in <answer> tags.

    A simpler correctness check that only verifies the final number
    matches the ground truth, without ratio-based partial credit.

    Args:
        completions: List of model-generated completion strings.
        answer: List of ground-truth answer strings.

    Returns:
        List of scores (+1.5 correct, -0.5 incorrect).
    """
    if answer is None:
        return [0.0] * len(completions)

    rewards = []
    for completion, truth in zip(completions, answer):
        text = completion if isinstance(completion, str) else completion[0]["content"]
        extracted = extract_answer(text)
        pred_num = find_number(extracted) if extracted else None
        truth_num = find_number(truth)

        if pred_num is not None and truth_num is not None and abs(pred_num - truth_num) < 1e-6:
            rewards.append(1.5)
        else:
            rewards.append(-0.5)
    return rewards
