#!/usr/bin/env python3
"""
Train a MusicGen autoregressive language model.

This is the main entry point for MusicGen training. It supports two modes:

1. **Dora mode** (recommended): Launches via AudioCraft's Dora experiment
   manager, which handles checkpointing, resumption, and experiment tracking.

2. **Direct mode**: Runs the training loop in-process using AudioCraft's
   MusicGenSolver directly.

Usage:
    # Dora mode (recommended) - uses Hydra config composition
    python scripts/train.py --dora \
        --solver musicgen/musicgen_base_32khz \
        --override optim.lr=1e-4 \
        --override dataset.batch_size=64

    # Direct mode - uses YAML config files
    python scripts/train.py \
        --config config/default.yaml \
        --dataset-path /path/to/dataset

    # Fine-tuning
    python scripts/train.py --dora \
        --solver musicgen/musicgen_base_32khz \
        --continue-from facebook/musicgen-small \
        --override optim.lr=1e-5 \
        --override optim.epochs=50

    # Show configuration without training
    python scripts/train.py --config config/default.yaml --dry-run
"""

import argparse
import logging
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    # Mode selection
    parser.add_argument(
        "--dora",
        action="store_true",
        help="Use Dora experiment manager (recommended for production training)",
    )

    # Dora mode arguments
    dora_group = parser.add_argument_group("Dora mode")
    dora_group.add_argument(
        "--solver",
        default="musicgen/musicgen_base_32khz",
        help="Solver config name (default: musicgen/musicgen_base_32khz)",
    )
    dora_group.add_argument(
        "--grid",
        default=None,
        help="Grid name for hyperparameter sweep (e.g., musicgen.musicgen_base_32khz)",
    )
    dora_group.add_argument(
        "--override",
        action="append",
        default=[],
        help="Hydra config override (e.g., optim.lr=1e-4). Can be specified multiple times.",
    )
    dora_group.add_argument(
        "--distributed",
        action="store_true",
        help="Launch with distributed training (-d flag for Dora)",
    )

    # Direct mode arguments
    direct_group = parser.add_argument_group("Direct mode")
    direct_group.add_argument(
        "--config",
        default=None,
        help="Path to YAML config file (default: config/default.yaml)",
    )
    direct_group.add_argument(
        "--experiment",
        default=None,
        help="Path to experiment-specific YAML overrides",
    )
    direct_group.add_argument(
        "--dataset-path",
        default=None,
        help="Path to dataset directory containing data.jsonl manifest",
    )

    # Common arguments
    common_group = parser.add_argument_group("Common")
    common_group.add_argument(
        "--continue-from",
        default=None,
        help="Pretrained model to initialize from (e.g., facebook/musicgen-small)",
    )
    common_group.add_argument(
        "--dora-dir",
        default=None,
        help="Override Dora experiment directory",
    )
    common_group.add_argument(
        "--team",
        default="default",
        help="AudioCraft team config (default: default)",
    )
    common_group.add_argument(
        "--dry-run",
        action="store_true",
        help="Print configuration and exit without training",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    logger.info("MusicGen Training Pipeline")
    logger.info("=" * 60)

    # Setup environment
    from src.utils.environment import setup_environment, validate_gpu_environment

    env_info = setup_environment(
        team=args.team,
        dora_dir=args.dora_dir,
    )
    gpu_info = validate_gpu_environment()

    if not gpu_info["available"]:
        logger.warning("No GPU detected. Training will be very slow on CPU.")

    if args.dora:
        # Dora mode
        logger.info("Training mode: Dora (experiment manager)")
        _run_dora_mode(args)
    else:
        # Direct mode
        logger.info("Training mode: Direct (in-process)")
        _run_direct_mode(args)


def _run_dora_mode(args: argparse.Namespace) -> None:
    """Launch training via Dora experiment manager."""
    from src.training.trainer import MusicGenTrainer

    trainer = MusicGenTrainer(
        dora_dir=args.dora_dir,
        team=args.team,
    )

    # Build overrides dict
    overrides = {}
    for override in args.override:
        if "=" in override:
            key, value = override.split("=", 1)
            # Try to parse numeric values
            try:
                value = int(value)
            except ValueError:
                try:
                    value = float(value)
                except ValueError:
                    if value.lower() == "true":
                        value = True
                    elif value.lower() == "false":
                        value = False
            overrides[key] = value

    if args.continue_from:
        overrides["continue_from"] = f"//pretrained/{args.continue_from}"

    if args.dry_run:
        logger.info("Dry run - would launch with:")
        logger.info("  Solver: %s", args.solver)
        logger.info("  Grid: %s", args.grid)
        logger.info("  Overrides: %s", overrides)
        return

    sig = trainer.train_with_dora(
        solver=args.solver,
        overrides=overrides if overrides else None,
        distributed=args.distributed,
        grid=args.grid,
    )
    logger.info("Training launched with signature: %s", sig)


def _run_direct_mode(args: argparse.Namespace) -> None:
    """Launch training directly using MusicGenSolver."""
    from omegaconf import OmegaConf

    from src.utils.config import build_training_config, get_default_config, load_config, merge_configs

    # Build config
    if args.config:
        cfg = load_config(args.config)
    else:
        cfg = get_default_config()

    # Apply experiment overrides
    if args.experiment:
        exp_cfg = load_config(args.experiment)
        cfg = merge_configs(cfg, exp_cfg)

    # Apply continue_from
    if args.continue_from:
        cfg.continue_from = f"//pretrained/{args.continue_from}"

    if args.dry_run:
        logger.info("Dry run - final configuration:")
        print(OmegaConf.to_yaml(cfg))
        return

    # Validate dataset
    if args.dataset_path:
        manifest_path = Path(args.dataset_path) / "data.jsonl"
        if not manifest_path.exists():
            logger.error(
                "Dataset manifest not found: %s\n"
                "Create one with: python scripts/prepare_data.py --audio-dir %s",
                manifest_path,
                args.dataset_path,
            )
            sys.exit(1)

    logger.info("Starting training with config:\n%s", OmegaConf.to_yaml(cfg, resolve=True))

    from src.training.trainer import MusicGenTrainer

    trainer = MusicGenTrainer(
        dora_dir=args.dora_dir,
        team=args.team,
    )
    trainer.train_direct(cfg)


if __name__ == "__main__":
    main()
