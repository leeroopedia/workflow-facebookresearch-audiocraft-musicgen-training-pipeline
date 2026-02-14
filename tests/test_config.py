"""Tests for configuration management."""

import pytest
from omegaconf import DictConfig

from src.utils.config import (
    build_training_config,
    config_to_cli_overrides,
    get_default_config,
    merge_configs,
)


def test_get_default_config():
    """Default config should return a valid DictConfig with expected keys."""
    cfg = get_default_config()
    assert isinstance(cfg, DictConfig)
    assert cfg.solver == "musicgen"
    assert cfg.sample_rate == 32000
    assert cfg.channels == 1
    assert cfg.optim.epochs == 200
    assert cfg.optim.lr == 1e-4
    assert cfg.optim.optimizer == "adamw"


def test_merge_configs():
    """Merging configs should let later values override earlier ones."""
    base = {"optim": {"lr": 1e-4, "epochs": 200}}
    override = {"optim": {"lr": 1e-5}}

    merged = merge_configs(base, override)
    assert merged.optim.lr == 1e-5
    assert merged.optim.epochs == 200


def test_build_training_config_defaults():
    """build_training_config should produce a valid config with sensible defaults."""
    cfg = build_training_config(dataset_path="/data/music")
    assert cfg.sample_rate == 32000
    assert cfg.optim.optimizer == "adamw"
    assert cfg.autocast is True


def test_build_training_config_fsdp():
    """FSDP config should disable autocast."""
    cfg = build_training_config(dataset_path="/data/music", use_fsdp=True)
    assert cfg.autocast is False
    assert cfg.fsdp.use is True


def test_build_training_config_finetune():
    """Fine-tuning config should set continue_from."""
    cfg = build_training_config(
        dataset_path="/data/music",
        continue_from="//pretrained/facebook/musicgen-small",
    )
    assert cfg.continue_from == "//pretrained/facebook/musicgen-small"


def test_config_to_cli_overrides():
    """CLI override conversion should produce valid key=value strings."""
    cfg = get_default_config()
    overrides = config_to_cli_overrides(cfg)
    assert isinstance(overrides, list)
    assert any("solver=musicgen" in o for o in overrides)
    assert any("sample_rate=32000" in o for o in overrides)
