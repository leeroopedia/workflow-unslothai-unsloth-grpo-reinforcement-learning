"""
Configuration loading and merging utilities.

Loads YAML configuration files and supports deep-merging experiment configs
on top of defaults.
"""

import copy
import logging
from pathlib import Path
from typing import Any, Dict, Optional

import yaml

logger = logging.getLogger(__name__)


def load_config(config_path: str) -> Dict[str, Any]:
    """Load a YAML configuration file.

    Args:
        config_path: Path to the YAML config file.

    Returns:
        Dictionary of configuration values.

    Raises:
        FileNotFoundError: If the config file does not exist.
        yaml.YAMLError: If the YAML is invalid.
    """
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")

    with open(path, "r") as f:
        config = yaml.safe_load(f)

    logger.info("Loaded configuration from %s", config_path)
    return config


def merge_configs(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """Deep-merge an override config on top of a base config.

    Values in `override` take precedence. Nested dicts are merged recursively;
    non-dict values are replaced entirely.

    Args:
        base: Base configuration dictionary.
        override: Override configuration dictionary.

    Returns:
        Merged configuration dictionary.
    """
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
            merged[key] = merge_configs(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def load_config_with_overrides(
    default_path: str,
    experiment_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Load the default config and optionally merge an experiment config.

    Args:
        default_path: Path to the default YAML config.
        experiment_path: Optional path to an experiment override YAML.

    Returns:
        Final merged configuration dictionary.
    """
    config = load_config(default_path)

    if experiment_path:
        experiment = load_config(experiment_path)
        config = merge_configs(config, experiment)
        logger.info("Merged experiment config from %s", experiment_path)

    return config
