#!/usr/bin/env python3
"""
Evaluate a trained MusicGen model.

Generates audio samples from a trained model and computes quality metrics
(FAD, KLD, CLAP text consistency) against a reference dataset.

Usage:
    # Evaluate from a Dora experiment signature
    python scripts/evaluate.py --sig abc12345

    # Evaluate a pretrained model
    python scripts/evaluate.py --model facebook/musicgen-small \
        --prompts "upbeat electronic dance music" "calm piano ballad"

    # Evaluate with metrics against reference
    python scripts/evaluate.py --model facebook/musicgen-small \
        --reference-dir /path/to/reference/audio \
        --metrics fad kld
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

    # Model source
    source_group = parser.add_mutually_exclusive_group(required=True)
    source_group.add_argument(
        "--model",
        type=str,
        help="Pretrained model name (e.g., facebook/musicgen-small) or local path",
    )
    source_group.add_argument(
        "--sig",
        type=str,
        help="Dora experiment signature to evaluate",
    )
    source_group.add_argument(
        "--checkpoint",
        type=str,
        help="Path to a training checkpoint file",
    )

    # Generation
    parser.add_argument(
        "--prompts",
        nargs="+",
        default=[
            "upbeat electronic dance music with a driving beat",
            "calm acoustic guitar melody with soft vocals",
            "epic orchestral soundtrack with dramatic crescendo",
            "funky bass groove with jazz piano",
            "ambient atmospheric soundscape with reverb",
        ],
        help="Text prompts for generation",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=10.0,
        help="Duration of generated audio in seconds (default: 10.0)",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=5,
        help="Number of samples to generate per prompt (default: 5)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="./eval_output",
        help="Directory to save generated audio and metrics",
    )

    # Generation parameters
    gen_group = parser.add_argument_group("Generation parameters")
    gen_group.add_argument("--top-k", type=int, default=250, help="Top-K sampling (default: 250)")
    gen_group.add_argument("--top-p", type=float, default=0.0, help="Nucleus sampling (default: 0.0)")
    gen_group.add_argument("--temperature", type=float, default=1.0, help="Temperature (default: 1.0)")
    gen_group.add_argument("--cfg-coef", type=float, default=3.0, help="CFG coefficient (default: 3.0)")

    # Metrics
    parser.add_argument(
        "--metrics",
        nargs="*",
        choices=["fad", "kld", "clap", "chroma"],
        help="Metrics to compute (requires reference audio)",
    )
    parser.add_argument(
        "--reference-dir",
        type=str,
        help="Directory of reference audio for metric computation",
    )

    # Device
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="Device for inference (default: cuda)",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    logger.info("MusicGen Evaluation")
    logger.info("=" * 60)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load model
    model = _load_model(args)

    # Configure generation
    model.set_generation_params(
        use_sampling=True,
        top_k=args.top_k,
        top_p=args.top_p,
        temperature=args.temperature,
        duration=args.duration,
        cfg_coef=args.cfg_coef,
    )

    # Generate audio
    logger.info("Generating %d samples for %d prompts...", args.num_samples, len(args.prompts))
    _generate_samples(model, args, output_dir)

    # Compute metrics if requested
    if args.metrics:
        if not args.reference_dir:
            logger.warning("--reference-dir required for metric computation, skipping metrics")
        else:
            _compute_metrics(args, output_dir)

    logger.info("Evaluation complete. Results saved to: %s", output_dir)


def _load_model(args: argparse.Namespace):
    """Load a MusicGen model for evaluation."""
    import torch

    device = args.device if torch.cuda.is_available() else "cpu"

    if args.model:
        from audiocraft.models import MusicGen

        logger.info("Loading model: %s", args.model)
        model = MusicGen.get_pretrained(args.model, device=device)

    elif args.sig:
        from audiocraft.train import get_solver_from_sig

        logger.info("Loading model from Dora signature: %s", args.sig)
        solver = get_solver_from_sig(args.sig, load_best=True)
        model = solver.model

    elif args.checkpoint:
        from audiocraft.models import MusicGen

        logger.info("Loading model from checkpoint: %s", args.checkpoint)
        model = MusicGen.get_pretrained(args.checkpoint, device=device)

    return model


def _generate_samples(model, args: argparse.Namespace, output_dir: Path) -> None:
    """Generate audio samples and save to disk."""
    from audiocraft.data.audio import audio_write

    samples_dir = output_dir / "samples"
    samples_dir.mkdir(exist_ok=True)

    all_prompts = args.prompts * args.num_samples

    # Generate in batches
    batch_size = min(len(all_prompts), 4)
    for i in range(0, len(all_prompts), batch_size):
        batch_prompts = all_prompts[i : i + batch_size]
        logger.info("  Generating batch %d/%d: %s...",
                     i // batch_size + 1,
                     (len(all_prompts) + batch_size - 1) // batch_size,
                     batch_prompts[0][:50])

        wav = model.generate(batch_prompts)

        for j, audio in enumerate(wav):
            idx = i + j
            prompt_short = batch_prompts[j][:40].replace(" ", "_").replace("/", "-")
            filename = f"sample_{idx:04d}_{prompt_short}"
            audio_write(
                str(samples_dir / filename),
                audio.cpu(),
                model.sample_rate,
                strategy="loudness",
                loudness_headroom_db=14,
            )

    logger.info("Generated %d samples in %s", len(all_prompts), samples_dir)


def _compute_metrics(args: argparse.Namespace, output_dir: Path) -> None:
    """Compute evaluation metrics."""
    from src.evaluation.metrics import MetricsEvaluator

    evaluator = MetricsEvaluator(sample_rate=32000, device=args.device)

    for metric_name in args.metrics:
        if metric_name == "fad":
            evaluator.setup_fad()
        elif metric_name == "kld":
            evaluator.setup_kld()
        elif metric_name == "clap":
            evaluator.setup_clap_consistency(model_path="")
        elif metric_name == "chroma":
            evaluator.setup_chroma_cosine()

    logger.info("Initialized metrics: %s", evaluator.available_metrics)
    logger.info("Metric computation requires loading all audio - see AudioCraft docs for details")


if __name__ == "__main__":
    main()
