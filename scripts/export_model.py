#!/usr/bin/env python3
"""
Export a trained MusicGen model for inference.

Converts training checkpoints into lightweight inference-ready format that
can be loaded with MusicGen.get_pretrained(). Strips optimizer state and
training metadata, keeping only model weights and config.

Usage:
    # Export from Dora experiment
    python scripts/export_model.py --sig abc12345 --output ./exported_model/

    # Export from checkpoint file
    python scripts/export_model.py --checkpoint /path/to/checkpoint.th \
        --output ./exported_model/

    # Export best checkpoint
    python scripts/export_model.py --checkpoint-dir /path/to/checkpoints/ \
        --name best --output ./exported_model/

    # Validate exported model
    python scripts/export_model.py --validate ./exported_model/
"""

import argparse
import logging
import sys
from pathlib import Path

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

    # Source
    source_group = parser.add_mutually_exclusive_group()
    source_group.add_argument(
        "--sig",
        type=str,
        help="Dora experiment signature to export from",
    )
    source_group.add_argument(
        "--checkpoint",
        type=str,
        help="Direct path to a training checkpoint file",
    )
    source_group.add_argument(
        "--checkpoint-dir",
        type=str,
        help="Directory containing training checkpoints",
    )
    source_group.add_argument(
        "--validate",
        type=str,
        help="Path to an exported model directory to validate",
    )

    parser.add_argument(
        "--output",
        type=str,
        default="./exported_model",
        help="Output directory for exported model (default: ./exported_model)",
    )
    parser.add_argument(
        "--name",
        type=str,
        default="best",
        help="Checkpoint name to export: 'best', 'last', or epoch number (default: best)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        help="Device for validation (default: cpu)",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.validate:
        _validate_export(args)
        return

    if not (args.sig or args.checkpoint or args.checkpoint_dir):
        logger.error("Specify --sig, --checkpoint, --checkpoint-dir, or --validate")
        sys.exit(1)

    logger.info("MusicGen Model Export")
    logger.info("=" * 60)

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.sig:
        _export_from_sig(args, output_dir)
    elif args.checkpoint:
        _export_from_checkpoint(args.checkpoint, output_dir)
    elif args.checkpoint_dir:
        _export_from_dir(args, output_dir)


def _export_from_sig(args: argparse.Namespace, output_dir: Path) -> None:
    """Export model from a Dora experiment signature."""
    from audiocraft.utils.export import export_lm

    logger.info("Exporting from Dora signature: %s", args.sig)

    out_file = output_dir / "state_dict.bin"
    export_lm(f"//sig/{args.sig}", str(out_file))

    logger.info("Model exported to: %s", out_file)
    logger.info("Load with: MusicGen.get_pretrained('%s')", output_dir)


def _export_from_checkpoint(checkpoint_path: str, output_dir: Path) -> None:
    """Export model from a checkpoint file."""
    from audiocraft.utils.export import export_lm

    logger.info("Exporting from checkpoint: %s", checkpoint_path)

    out_file = output_dir / "state_dict.bin"
    export_lm(checkpoint_path, str(out_file))

    logger.info("Model exported to: %s", out_file)
    logger.info("Load with: MusicGen.get_pretrained('%s')", output_dir)


def _export_from_dir(args: argparse.Namespace, output_dir: Path) -> None:
    """Export model from a checkpoint directory."""
    from src.training.checkpoint import CheckpointManager

    mgr = CheckpointManager(args.checkpoint_dir)
    checkpoint_path = mgr.resolve_path(args.name)

    if checkpoint_path is None:
        logger.error("Checkpoint '%s' not found in %s", args.name, args.checkpoint_dir)
        available = mgr.list_checkpoints()
        if available:
            logger.info("Available checkpoints:")
            for ckpt in available:
                logger.info("  %s (%.1f MB)", ckpt["name"], ckpt["size_mb"])
        sys.exit(1)

    _export_from_checkpoint(str(checkpoint_path), output_dir)


def _validate_export(args: argparse.Namespace) -> None:
    """Validate an exported model by loading it."""
    import torch
    from audiocraft.models import MusicGen

    export_path = Path(args.validate)
    logger.info("Validating exported model: %s", export_path)

    if not export_path.exists():
        logger.error("Export path does not exist: %s", export_path)
        sys.exit(1)

    try:
        device = args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu"
        model = MusicGen.get_pretrained(str(export_path), device=device)

        logger.info("Model loaded successfully!")
        logger.info("  Sample rate: %d", model.sample_rate)
        logger.info("  LM parameters: %.1fM",
                     sum(p.numel() for p in model.lm.parameters()) / 1e6)

        # Quick generation test
        logger.info("Running quick generation test...")
        model.set_generation_params(duration=2.0)
        wav = model.generate(["test prompt"], progress=False)
        logger.info("  Generated audio shape: %s", wav.shape)
        logger.info("Validation passed!")

    except Exception as e:
        logger.error("Validation failed: %s", e)
        sys.exit(1)


if __name__ == "__main__":
    main()
