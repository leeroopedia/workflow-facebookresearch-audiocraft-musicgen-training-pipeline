"""
Checkpoint management for MusicGen training.

Provides utilities for saving, loading, exporting, and managing training
checkpoints. Wraps AudioCraft's checkpoint utilities with additional
convenience functions for common operations like exporting trained models
for inference.
"""

import logging
from pathlib import Path
from typing import Any, Dict, Optional, Union

import torch

logger = logging.getLogger(__name__)


class CheckpointManager:
    """Manages training checkpoints for MusicGen experiments.

    Handles checkpoint I/O, best-state tracking, and model export for
    both standard and FSDP-distributed training setups.

    Args:
        checkpoint_dir: Directory to save/load checkpoints.
        keep_last: Number of recent checkpoints to keep (older ones deleted).
        save_every: Save a persistent checkpoint every N epochs.
    """

    def __init__(
        self,
        checkpoint_dir: Union[str, Path],
        keep_last: int = 10,
        save_every: int = 50,
    ):
        self.checkpoint_dir = Path(checkpoint_dir)
        self.keep_last = keep_last
        self.save_every = save_every
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

    def save(
        self,
        state: Dict[str, Any],
        epoch: int,
        is_best: bool = False,
    ) -> Path:
        """Save a training checkpoint.

        Args:
            state: State dict containing model weights, optimizer state,
                epoch counter, and any other training state.
            epoch: Current epoch number.
            is_best: Whether this is the best checkpoint so far.

        Returns:
            Path to the saved checkpoint file.
        """
        # Save latest
        latest_path = self.checkpoint_dir / "checkpoint.th"
        torch.save(state, latest_path)
        logger.info("Saved checkpoint at epoch %d to %s", epoch, latest_path)

        # Save periodic
        if epoch % self.save_every == 0:
            periodic_path = self.checkpoint_dir / f"checkpoint_{epoch}.th"
            torch.save(state, periodic_path)
            logger.info("Saved periodic checkpoint: %s", periodic_path)

        # Save best
        if is_best:
            best_path = self.checkpoint_dir / "checkpoint_best.th"
            torch.save(state, best_path)
            logger.info("Saved best checkpoint at epoch %d", epoch)

        # Flush old checkpoints
        self._flush_stale(epoch)

        return latest_path

    def load(
        self,
        name: Optional[str] = None,
        device: str = "cpu",
    ) -> Optional[Dict[str, Any]]:
        """Load a training checkpoint.

        Args:
            name: Checkpoint name - 'best', 'last', epoch number, or None
                for the latest checkpoint.
            device: Device to load tensors onto.

        Returns:
            Loaded state dict, or None if no checkpoint found.
        """
        checkpoint_path = self.resolve_path(name)

        if checkpoint_path is None or not checkpoint_path.exists():
            logger.info("No checkpoint found for name=%s", name)
            return None

        logger.info("Loading checkpoint from %s", checkpoint_path)
        state = torch.load(checkpoint_path, map_location=device, weights_only=False)
        return state

    def resolve_path(self, name: Optional[str] = None) -> Optional[Path]:
        """Resolve a checkpoint name to a file path.

        Args:
            name: Checkpoint identifier:
                - None or 'last': Latest checkpoint
                - 'best': Best checkpoint
                - Integer string: Specific epoch checkpoint

        Returns:
            Resolved path, or None if not found.
        """
        if name is None or name == "last":
            path = self.checkpoint_dir / "checkpoint.th"
        elif name == "best":
            path = self.checkpoint_dir / "checkpoint_best.th"
        else:
            try:
                epoch = int(name)
                path = self.checkpoint_dir / f"checkpoint_{epoch}.th"
            except ValueError:
                path = self.checkpoint_dir / name

        return path if path.exists() else None

    def export_for_inference(
        self,
        output_path: Union[str, Path],
        checkpoint_name: Optional[str] = "best",
    ) -> Path:
        """Export a trained model for inference use.

        Creates a lightweight checkpoint containing only the model weights
        and configuration, suitable for loading with MusicGen.get_pretrained().

        This wraps AudioCraft's export_lm() function.

        Args:
            output_path: Path for the exported model file.
            checkpoint_name: Which checkpoint to export ('best', 'last', epoch).

        Returns:
            Path to the exported model file.

        Raises:
            FileNotFoundError: If the checkpoint doesn't exist.
            ImportError: If audiocraft is not installed.
        """
        from audiocraft.utils.export import export_lm

        checkpoint_path = self.resolve_path(checkpoint_name)
        if checkpoint_path is None:
            raise FileNotFoundError(
                f"Checkpoint '{checkpoint_name}' not found in {self.checkpoint_dir}"
            )

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        logger.info("Exporting model from %s to %s", checkpoint_path, output_path)
        export_lm(str(checkpoint_path), str(output_path))

        logger.info("Model exported successfully to %s", output_path)
        return output_path

    def list_checkpoints(self) -> list:
        """List all available checkpoints.

        Returns:
            List of dicts with checkpoint info (name, path, size_mb, modified).
        """
        checkpoints = []
        for path in sorted(self.checkpoint_dir.glob("checkpoint*.th")):
            stat = path.stat()
            checkpoints.append({
                "name": path.stem,
                "path": str(path),
                "size_mb": round(stat.st_size / (1024 * 1024), 1),
                "modified": stat.st_mtime,
            })
        return checkpoints

    def _flush_stale(self, current_epoch: int) -> None:
        """Remove old periodic checkpoints, keeping the last N."""
        periodic = sorted(
            self.checkpoint_dir.glob("checkpoint_*.th"),
            key=lambda p: p.stat().st_mtime,
        )

        # Exclude the best checkpoint from removal
        periodic = [p for p in periodic if "best" not in p.name]

        # Keep the last N
        if len(periodic) > self.keep_last:
            to_remove = periodic[: len(periodic) - self.keep_last]
            for path in to_remove:
                path.unlink()
                logger.debug("Removed stale checkpoint: %s", path)
