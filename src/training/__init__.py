"""Training loop, solver, and optimization utilities for MusicGen."""

from .trainer import MusicGenTrainer
from .checkpoint import CheckpointManager

__all__ = ["MusicGenTrainer", "CheckpointManager"]
