#!/usr/bin/env python3
"""
Prepare audio data for MusicGen training.

Creates JSONL manifest files from directories of audio files. AudioCraft's
MusicDataset expects manifests listing each audio file with its metadata.

Usage:
    # Create manifest from audio directory
    python scripts/prepare_data.py --audio-dir /path/to/audio --output /path/to/data.jsonl

    # Create manifest with metadata from companion .json files
    python scripts/prepare_data.py --audio-dir /path/to/audio --output /path/to/data.jsonl --with-metadata

    # Validate an existing manifest
    python scripts/prepare_data.py --validate /path/to/data.jsonl

    # Create train/valid/test splits
    python scripts/prepare_data.py --audio-dir /path/to/audio --output-dir /path/to/dataset --split
"""

import argparse
import json
import logging
import random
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

    parser.add_argument(
        "--audio-dir",
        type=str,
        help="Root directory containing audio files (scanned recursively)",
    )
    parser.add_argument(
        "--output",
        type=str,
        help="Output path for JSONL manifest file",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        help="Output directory for split manifests (used with --split)",
    )
    parser.add_argument(
        "--with-metadata",
        action="store_true",
        help="Look for companion .json metadata files alongside audio",
    )
    parser.add_argument(
        "--validate",
        type=str,
        help="Path to an existing manifest to validate",
    )
    parser.add_argument(
        "--split",
        action="store_true",
        help="Create train/valid/test splits (90/5/5)",
    )
    parser.add_argument(
        "--split-ratios",
        type=str,
        default="0.9,0.05,0.05",
        help="Split ratios as comma-separated values (default: 0.9,0.05,0.05)",
    )
    parser.add_argument(
        "--min-duration",
        type=float,
        default=1.0,
        help="Minimum audio duration in seconds (default: 1.0)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for splitting (default: 42)",
    )
    parser.add_argument(
        "--check-files",
        action="store_true",
        default=True,
        help="Verify audio files exist during validation (default: True)",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.validate:
        _validate_manifest(args)
    elif args.audio_dir:
        if args.split:
            _create_split_manifests(args)
        else:
            _create_manifest(args)
    else:
        logger.error("Specify either --audio-dir or --validate. Use --help for usage.")
        sys.exit(1)


def _create_manifest(args: argparse.Namespace) -> None:
    """Create a single manifest file."""
    from src.data.manifest import create_manifest

    if not args.output:
        logger.error("--output is required when creating a manifest")
        sys.exit(1)

    count = create_manifest(
        audio_dir=args.audio_dir,
        output_path=args.output,
        include_metadata=args.with_metadata,
    )

    logger.info("Created manifest with %d entries: %s", count, args.output)


def _create_split_manifests(args: argparse.Namespace) -> None:
    """Create train/valid/test split manifests."""
    from src.data.manifest import create_manifest

    if not args.output_dir:
        logger.error("--output-dir is required when using --split")
        sys.exit(1)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # First create a single manifest
    full_manifest = output_dir / "data_full.jsonl"
    count = create_manifest(
        audio_dir=args.audio_dir,
        output_path=full_manifest,
        include_metadata=args.with_metadata,
    )

    # Read all entries
    entries = []
    with open(full_manifest, "r") as f:
        for line in f:
            line = line.strip()
            if line:
                entries.append(line)

    # Shuffle and split
    random.seed(args.seed)
    random.shuffle(entries)

    ratios = [float(r) for r in args.split_ratios.split(",")]
    assert len(ratios) == 3, "Expected 3 split ratios (train, valid, test)"
    assert abs(sum(ratios) - 1.0) < 1e-6, "Split ratios must sum to 1.0"

    n = len(entries)
    n_train = int(n * ratios[0])
    n_valid = int(n * ratios[1])

    splits = {
        "train": entries[:n_train],
        "valid": entries[n_train : n_train + n_valid],
        "evaluate": entries[n_train + n_valid :],
    }

    for split_name, split_entries in splits.items():
        split_path = output_dir / f"{split_name}.jsonl"
        with open(split_path, "w") as f:
            for entry in split_entries:
                f.write(entry + "\n")
        logger.info("  %s: %d entries -> %s", split_name, len(split_entries), split_path)

    # Also create the default data.jsonl pointing to train split
    train_path = output_dir / "data.jsonl"
    with open(train_path, "w") as f:
        for entry in splits["train"]:
            f.write(entry + "\n")

    logger.info("Dataset prepared: %d total entries split across train/valid/evaluate", count)
    logger.info("Dataset directory: %s", output_dir)

    # Clean up full manifest
    full_manifest.unlink()


def _validate_manifest(args: argparse.Namespace) -> None:
    """Validate an existing manifest."""
    from src.data.manifest import validate_manifest

    report = validate_manifest(
        manifest_path=args.validate,
        check_files_exist=args.check_files,
        min_duration=args.min_duration,
    )

    logger.info("Validation Report:")
    logger.info("  Total entries: %d", report["total"])
    logger.info("  Valid entries: %d", report["valid"])

    if report["errors"]:
        logger.info("  Errors (%d):", len(report["errors"]))
        for err in report["errors"][:20]:
            logger.info("    - %s", err)
        if len(report["errors"]) > 20:
            logger.info("    ... and %d more", len(report["errors"]) - 20)

    if report["warnings"]:
        logger.info("  Warnings (%d):", len(report["warnings"]))
        for warn in report["warnings"][:10]:
            logger.info("    - %s", warn)
        if len(report["warnings"]) > 10:
            logger.info("    ... and %d more", len(report["warnings"]) - 10)

    if report["errors"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
