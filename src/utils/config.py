"""
Configuration management for MusicGen training.

Provides utilities to load, merge, and validate Hydra/OmegaConf configurations.
AudioCraft uses Hydra config groups composed via YAML files and CLI overrides.
This module helps build valid configurations programmatically without requiring
the full Dora/Hydra CLI.
"""

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from omegaconf import DictConfig, OmegaConf

logger = logging.getLogger(__name__)

# Default training configuration matching AudioCraft's musicgen solver defaults
DEFAULT_TRAINING_CONFIG = {
    "solver": "musicgen",
    "sample_rate": 32000,
    "channels": 1,
    "compression_model_checkpoint": "//pretrained/facebook/encodec_32khz",
    "tokens": {
        "padding_with_special_token": False,
    },
    "dataset": {
        "batch_size": 128,
        "num_workers": 10,
        "segment_duration": 30,
        "min_segment_ratio": 0.8,
        "return_info": True,
        "sample_on_weight": False,
        "sample_on_duration": False,
        "train": {"num_samples": 1000000},
        "valid": {"num_samples": 10000},
        "evaluate": {"num_samples": 1000},
        "generate": {"num_samples": 50},
    },
    "optim": {
        "epochs": 200,
        "updates_per_epoch": 2000,
        "lr": 1e-4,
        "optimizer": "adamw",
        "max_norm": 1.0,
        "eager_sync": True,
        "adam": {
            "betas": [0.9, 0.95],
            "weight_decay": 0.1,
            "eps": 1e-8,
        },
        "ema": {
            "use": True,
            "updates": 10,
            "device": "cuda",
        },
    },
    "schedule": {
        "lr_scheduler": "cosine",
        "cosine": {
            "warmup": 4000,
            "lr_min_ratio": 0.0,
            "cycle_length": 1.0,
        },
    },
    "generate": {
        "every": 25,
        "num_workers": 5,
        "path": "samples",
        "audio": {
            "format": "wav",
            "strategy": "loudness",
            "loudness_headroom_db": 14,
        },
        "lm": {
            "prompted_samples": True,
            "unprompted_samples": True,
            "use_sampling": True,
            "temp": 1.0,
            "top_k": 250,
            "top_p": 0.0,
        },
    },
    "evaluate": {
        "every": 25,
        "num_workers": 5,
        "metrics": {
            "base": False,
            "fad": False,
            "kld": False,
            "text_consistency": False,
            "chroma_cosine": False,
        },
    },
    "checkpoint": {
        "save_last": True,
        "save_every": 50,
        "keep_last": 10,
    },
}


def load_config(config_path: Union[str, Path]) -> DictConfig:
    """Load a YAML configuration file.

    Args:
        config_path: Path to a YAML config file.

    Returns:
        Loaded OmegaConf DictConfig.

    Raises:
        FileNotFoundError: If the config file does not exist.
    """
    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    cfg = OmegaConf.load(config_path)
    logger.info("Loaded config from: %s", config_path)
    return cfg


def merge_configs(*configs: Union[DictConfig, Dict[str, Any]]) -> DictConfig:
    """Merge multiple configurations with later ones taking priority.

    Args:
        *configs: Variable number of DictConfig or dict objects to merge.
            Later arguments override earlier ones.

    Returns:
        Merged DictConfig.
    """
    oc_configs = []
    for cfg in configs:
        if isinstance(cfg, dict):
            cfg = OmegaConf.create(cfg)
        oc_configs.append(cfg)

    merged = OmegaConf.merge(*oc_configs)
    return merged


def get_default_config() -> DictConfig:
    """Return the default MusicGen training configuration.

    Returns:
        DictConfig with default values matching AudioCraft's musicgen solver.
    """
    return OmegaConf.create(DEFAULT_TRAINING_CONFIG)


def build_training_config(
    dataset_path: str,
    compression_model: str = "facebook/encodec_32khz",
    model_scale: str = "small",
    batch_size: int = 128,
    epochs: int = 200,
    learning_rate: float = 1e-4,
    updates_per_epoch: int = 2000,
    segment_duration: float = 30.0,
    sample_rate: int = 32000,
    use_fsdp: bool = False,
    continue_from: Optional[str] = None,
    overrides: Optional[Dict[str, Any]] = None,
) -> DictConfig:
    """Build a complete training configuration from high-level parameters.

    This is a convenience function that translates user-facing parameters
    into the nested Hydra config structure expected by AudioCraft.

    Args:
        dataset_path: Path to the dataset directory containing data.jsonl manifest.
        compression_model: Pretrained compression model identifier.
        model_scale: Model size - 'small' (300M), 'medium' (1.5B), or 'large' (3.3B).
        batch_size: Total batch size across all GPUs.
        epochs: Number of training epochs.
        learning_rate: Base learning rate.
        updates_per_epoch: Number of gradient update steps per epoch.
        segment_duration: Audio segment duration in seconds for training.
        sample_rate: Audio sample rate in Hz (must match compression model).
        use_fsdp: Whether to enable Fully Sharded Data Parallel.
        continue_from: Path or model ID to initialize from (for fine-tuning).
        overrides: Additional config overrides as a flat or nested dict.

    Returns:
        Complete DictConfig ready for solver instantiation.
    """
    cfg = get_default_config()

    # Core settings
    cfg.sample_rate = sample_rate
    cfg.compression_model_checkpoint = f"//pretrained/{compression_model}"

    # Dataset
    cfg.dataset.batch_size = batch_size
    cfg.dataset.segment_duration = segment_duration

    # Optimization
    cfg.optim.epochs = epochs
    cfg.optim.lr = learning_rate
    cfg.optim.updates_per_epoch = updates_per_epoch

    # Model scale determines optimizer choice for large models
    model_scale_configs = {
        "small": {},
        "medium": {
            "optim": {"optimizer": "adamw", "lr": 1e-4},
        },
        "large": {
            "optim": {"optimizer": "adamw", "lr": 1e-4, "max_norm": 3.0},
        },
    }
    if model_scale in model_scale_configs:
        cfg = merge_configs(cfg, model_scale_configs[model_scale])
    else:
        logger.warning("Unknown model_scale '%s', using defaults", model_scale)

    # FSDP settings
    if use_fsdp:
        cfg.autocast = False
        cfg = merge_configs(cfg, {"fsdp": {"use": True}})
    else:
        cfg.autocast = True
        cfg.autocast_dtype = "float16"

    # Fine-tuning
    if continue_from is not None:
        cfg.continue_from = continue_from

    # User overrides
    if overrides:
        cfg = merge_configs(cfg, overrides)

    logger.info(
        "Built training config: model_scale=%s, batch_size=%d, epochs=%d, lr=%g",
        model_scale,
        batch_size,
        epochs,
        learning_rate,
    )
    return cfg


def config_to_cli_overrides(cfg: DictConfig) -> List[str]:
    """Convert a DictConfig to Hydra CLI override strings.

    Useful when launching training via `dora run` with programmatic config.

    Args:
        cfg: Configuration to convert.

    Returns:
        List of Hydra override strings like ['optim.lr=0.001', 'dataset.batch_size=64'].
    """
    overrides = []

    def _flatten(d: Any, prefix: str = "") -> None:
        if isinstance(d, (DictConfig, dict)):
            for k, v in d.items():
                key = f"{prefix}.{k}" if prefix else k
                _flatten(v, key)
        elif isinstance(d, (list, tuple)):
            overrides.append(f"{prefix}={list(d)}")
        else:
            overrides.append(f"{prefix}={d}")

    _flatten(OmegaConf.to_container(cfg, resolve=True))
    return overrides
