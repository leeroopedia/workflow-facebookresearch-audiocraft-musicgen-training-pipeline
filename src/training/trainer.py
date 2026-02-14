"""
MusicGen training orchestration.

Provides a high-level MusicGenTrainer class that wraps AudioCraft's
MusicGenSolver, simplifying the training setup and launch process.
Handles the integration between environment setup, dataset preparation,
model building, and the Dora experiment manager.
"""

import logging
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

logger = logging.getLogger(__name__)


class MusicGenTrainer:
    """High-level trainer for MusicGen models.

    Orchestrates the complete training pipeline:
    1. Environment configuration
    2. Dataset validation
    3. Training launch via Dora
    4. Checkpoint management

    This class provides two training modes:
    - **Dora mode** (recommended): Uses `dora run` for full experiment
      management, checkpointing, and grid sweeps.
    - **Direct mode**: Instantiates MusicGenSolver directly for more
      control, useful for debugging or custom training loops.

    Args:
        dora_dir: Dora experiment output directory. Defaults to ./outputs/dora.
        team: AudioCraft team configuration name.
        reference_dir: Directory containing reference models for evaluation.
    """

    def __init__(
        self,
        dora_dir: Optional[str] = None,
        team: str = "default",
        reference_dir: Optional[str] = None,
    ):
        self.dora_dir = dora_dir or str(Path.cwd() / "outputs" / "dora")
        self.team = team
        self.reference_dir = reference_dir

        # Apply environment
        from src.utils.environment import setup_environment

        self.env_info = setup_environment(
            team=self.team,
            dora_dir=self.dora_dir,
            reference_dir=self.reference_dir,
        )

    def train_with_dora(
        self,
        solver: str = "musicgen/musicgen_base_32khz",
        dataset: Optional[str] = None,
        overrides: Optional[Dict[str, Any]] = None,
        num_gpus: int = 1,
        distributed: bool = False,
        grid: Optional[str] = None,
    ) -> str:
        """Launch training using Dora experiment manager.

        This is the recommended way to train MusicGen models. Dora handles
        experiment signatures, checkpoint management, and SLURM scheduling.

        Args:
            solver: Solver configuration name (Hydra config group).
                Common options:
                - 'musicgen/musicgen_base_32khz' (text-to-music)
                - 'musicgen/musicgen_melody_32khz' (melody conditioning)
            dataset: Dataset configuration override.
            overrides: Dict of Hydra config overrides (e.g.,
                {'optim.lr': 0.001, 'dataset.batch_size': 64}).
            num_gpus: Number of GPUs for local distributed training.
            distributed: Whether to launch with distributed (-d flag).
            grid: Grid name for sweep (e.g., 'musicgen.musicgen_base_32khz').
                If set, uses `dora grid` instead of `dora run`.

        Returns:
            Dora experiment signature string.
        """
        if grid:
            cmd = self._build_grid_command(grid)
        else:
            cmd = self._build_run_command(
                solver=solver,
                dataset=dataset,
                overrides=overrides,
                distributed=distributed,
            )

        logger.info("Launching training: %s", " ".join(cmd))
        return self._execute_dora(cmd)

    def train_direct(
        self,
        cfg: "DictConfig",
    ) -> None:
        """Launch training by directly instantiating the solver.

        This bypasses Dora and runs the training loop in-process. Useful
        for debugging, testing, or custom training setups.

        Args:
            cfg: Complete Hydra configuration for the MusicGen solver.
        """
        import torch

        from audiocraft.solvers.builders import get_solver

        logger.info("Starting direct training (bypassing Dora)")

        # Initialize distributed if needed
        if torch.cuda.device_count() > 1:
            import flashy.distrib
            flashy.distrib.init()
            logger.info("Initialized distributed training on %d GPUs",
                        torch.cuda.device_count())

        solver = get_solver(cfg)
        solver.run()

    def finetune(
        self,
        base_model: str,
        solver: str = "musicgen/musicgen_base_32khz",
        dataset: Optional[str] = None,
        overrides: Optional[Dict[str, Any]] = None,
        distributed: bool = False,
    ) -> str:
        """Launch fine-tuning from a pretrained MusicGen checkpoint.

        Sets up the continue_from parameter and adjusts defaults for
        fine-tuning (lower learning rate, fewer epochs).

        Args:
            base_model: Pretrained model to initialize from. Can be:
                - HuggingFace model ID: 'facebook/musicgen-small'
                - Dora signature: '//sig/abc123'
                - Local checkpoint path
            solver: Solver configuration name.
            dataset: Dataset configuration override.
            overrides: Additional Hydra config overrides.
            distributed: Whether to launch distributed.

        Returns:
            Dora experiment signature string.
        """
        finetune_overrides = {
            "continue_from": f"//pretrained/{base_model}",
            "optim.lr": 1e-5,
            "optim.epochs": 50,
        }

        if overrides:
            finetune_overrides.update(overrides)

        return self.train_with_dora(
            solver=solver,
            dataset=dataset,
            overrides=finetune_overrides,
            distributed=distributed,
        )

    def resume(self, signature: str) -> str:
        """Resume a previously interrupted training run.

        Dora automatically detects the existing checkpoint from the
        experiment signature and continues from where it left off.

        Args:
            signature: Dora experiment signature to resume.

        Returns:
            The same experiment signature.
        """
        cmd = ["dora", "run", "--sig", signature]
        logger.info("Resuming experiment: %s", signature)
        return self._execute_dora(cmd)

    def get_training_info(self, signature: str) -> str:
        """Get information about a training experiment.

        Args:
            signature: Dora experiment signature.

        Returns:
            Training log output.
        """
        cmd = ["dora", "info", "-f", signature, "-t"]
        try:
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=30,
            )
            return result.stdout
        except subprocess.TimeoutExpired:
            return f"Timeout getting info for {signature}"
        except FileNotFoundError:
            return "Dora not found. Install with: pip install dora-search"

    def _build_run_command(
        self,
        solver: str,
        dataset: Optional[str],
        overrides: Optional[Dict[str, Any]],
        distributed: bool,
    ) -> List[str]:
        """Build a dora run command."""
        cmd = ["dora", "run"]

        if distributed:
            cmd.append("-d")

        cmd.append(f"solver={solver}")

        if dataset:
            cmd.append(f"dset={dataset}")

        if overrides:
            for key, value in overrides.items():
                cmd.append(f"{key}={value}")

        return cmd

    def _build_grid_command(self, grid: str) -> List[str]:
        """Build a dora grid command."""
        return ["dora", "grid", grid]

    def _execute_dora(self, cmd: List[str]) -> str:
        """Execute a Dora command and return the experiment signature."""
        try:
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                check=True,
            )
            # Parse signature from output
            for line in result.stdout.split("\n"):
                if "sig:" in line.lower() or "signature" in line.lower():
                    parts = line.split()
                    for part in parts:
                        if len(part) == 8 and part.isalnum():
                            return part

            logger.info("Dora output:\n%s", result.stdout)
            return "unknown_sig"

        except FileNotFoundError:
            raise RuntimeError(
                "Dora not found. Install with: pip install dora-search\n"
                "Then ensure your audiocraft installation is accessible."
            )
        except subprocess.CalledProcessError as e:
            logger.error("Dora command failed: %s\nStderr: %s", e, e.stderr)
            raise
