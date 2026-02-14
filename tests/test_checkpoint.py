"""Tests for checkpoint management."""

import tempfile
from pathlib import Path

import torch
import pytest

from src.training.checkpoint import CheckpointManager


def test_save_and_load_checkpoint():
    """Saving and loading a checkpoint should preserve state."""
    with tempfile.TemporaryDirectory() as tmpdir:
        mgr = CheckpointManager(tmpdir, keep_last=5, save_every=10)

        state = {"model": {"weight": torch.randn(10, 10)}, "epoch": 5}
        mgr.save(state, epoch=5)

        loaded = mgr.load()
        assert loaded is not None
        assert loaded["epoch"] == 5
        assert torch.equal(loaded["model"]["weight"], state["model"]["weight"])


def test_save_best_checkpoint():
    """Best checkpoint should be saved separately."""
    with tempfile.TemporaryDirectory() as tmpdir:
        mgr = CheckpointManager(tmpdir)

        state = {"epoch": 10, "loss": 0.5}
        mgr.save(state, epoch=10, is_best=True)

        best = mgr.load(name="best")
        assert best is not None
        assert best["epoch"] == 10


def test_list_checkpoints():
    """list_checkpoints should return info about saved checkpoints."""
    with tempfile.TemporaryDirectory() as tmpdir:
        mgr = CheckpointManager(tmpdir, save_every=1)

        for epoch in range(1, 4):
            mgr.save({"epoch": epoch}, epoch=epoch)

        checkpoints = mgr.list_checkpoints()
        assert len(checkpoints) >= 1


def test_resolve_path_missing():
    """Resolving a non-existent checkpoint should return None."""
    with tempfile.TemporaryDirectory() as tmpdir:
        mgr = CheckpointManager(tmpdir)
        assert mgr.resolve_path("best") is None
        assert mgr.resolve_path("999") is None
