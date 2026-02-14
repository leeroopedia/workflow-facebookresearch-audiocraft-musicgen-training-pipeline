"""
Environment setup for MusicGen training.

Configures the AudioCraft environment including team settings, Dora experiment
directories, and cluster-specific paths. Wraps AudioCraft's AudioCraftEnvironment
singleton with validation and sensible defaults for standalone training runs.
"""

import logging
import os
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


def setup_environment(
    team: str = "default",
    dora_dir: Optional[str] = None,
    reference_dir: Optional[str] = None,
) -> dict:
    """Configure the AudioCraft training environment.

    Sets environment variables consumed by AudioCraft's AudioCraftEnvironment
    singleton and validates that required paths exist.

    Args:
        team: Team configuration name. Maps to config/teams/{team}.yaml in
            AudioCraft. Use 'default' for standalone setups.
        dora_dir: Override for the Dora experiment output directory. If None,
            uses AUDIOCRAFT_DORA_DIR env var or falls back to ./outputs/dora.
        reference_dir: Override for the reference directory (shared pretrained
            models, FAD/CLAP checkpoints). If None, uses
            AUDIOCRAFT_REFERENCE_DIR env var.

    Returns:
        Dict with resolved environment paths:
            - team: Active team name
            - dora_dir: Path to Dora output directory
            - reference_dir: Path to reference directory (may be None)
    """
    # Set team
    os.environ["AUDIOCRAFT_TEAM"] = team
    logger.info("AudioCraft team set to: %s", team)

    # Set Dora directory
    if dora_dir is not None:
        os.environ["AUDIOCRAFT_DORA_DIR"] = dora_dir
    elif "AUDIOCRAFT_DORA_DIR" not in os.environ:
        default_dora = str(Path.cwd() / "outputs" / "dora")
        os.environ["AUDIOCRAFT_DORA_DIR"] = default_dora
        logger.info("No AUDIOCRAFT_DORA_DIR set, defaulting to: %s", default_dora)

    resolved_dora = os.environ["AUDIOCRAFT_DORA_DIR"]
    Path(resolved_dora).mkdir(parents=True, exist_ok=True)
    logger.info("Dora directory: %s", resolved_dora)

    # Set reference directory
    if reference_dir is not None:
        os.environ["AUDIOCRAFT_REFERENCE_DIR"] = reference_dir

    resolved_ref = os.environ.get("AUDIOCRAFT_REFERENCE_DIR")
    if resolved_ref:
        logger.info("Reference directory: %s", resolved_ref)
    else:
        logger.warning(
            "No reference directory set. Evaluation metrics requiring external "
            "model checkpoints (FAD, CLAP) may not work."
        )

    return {
        "team": team,
        "dora_dir": resolved_dora,
        "reference_dir": resolved_ref,
    }


def validate_gpu_environment() -> dict:
    """Check GPU availability and report device information.

    Returns:
        Dict with GPU info:
            - available: Whether CUDA is available
            - device_count: Number of GPUs
            - device_names: List of GPU names
    """
    import torch

    available = torch.cuda.is_available()
    device_count = torch.cuda.device_count() if available else 0
    device_names = []

    if available:
        for i in range(device_count):
            name = torch.cuda.get_device_name(i)
            device_names.append(name)
            logger.info("GPU %d: %s", i, name)
    else:
        logger.warning(
            "No CUDA devices found. Training requires GPU(s). "
            "CPU-only mode can be used for debugging with small configs."
        )

    return {
        "available": available,
        "device_count": device_count,
        "device_names": device_names,
    }
