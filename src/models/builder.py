"""
Model building utilities for MusicGen training.

Handles loading the pretrained compression model (EnCodec) that serves as the
audio tokenizer, and constructing the language model (LMModel) that is trained
to predict token sequences. These map to AudioCraft's get_compression_model()
and get_lm_model() builder functions.
"""

import logging
from typing import Optional, Union

import torch

logger = logging.getLogger(__name__)


def build_compression_model(
    model_id: str = "facebook/encodec_32khz",
    device: Optional[Union[str, torch.device]] = None,
) -> "torch.nn.Module":
    """Load a pretrained audio compression model for tokenization.

    The compression model encodes raw audio waveforms into discrete token
    sequences that the MusicGen language model is trained to predict.
    AudioCraft supports EnCodec (default) and DAC tokenizers.

    Args:
        model_id: Pretrained model identifier. Common options:
            - 'facebook/encodec_32khz' (default for MusicGen, 4 codebooks)
            - 'facebook/encodec_24khz' (lower sample rate variant)
            - 'dac_44khz' (Descript Audio Codec)
            - 'dac_24khz'
            Or a local path to a trained EnCodec checkpoint.
        device: Target device. If None, uses CUDA if available.

    Returns:
        Loaded CompressionModel instance with encode() and decode() methods.

    Raises:
        ImportError: If audiocraft is not installed.
        RuntimeError: If the model cannot be loaded.
    """
    from audiocraft.models.encodec import CompressionModel

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    logger.info("Loading compression model: %s (device=%s)", model_id, device)

    model = CompressionModel.get_pretrained(model_id, device=device)

    # Log model info
    logger.info(
        "Compression model loaded: sample_rate=%d, channels=%d, "
        "num_codebooks=%d, cardinality=%d, frame_rate=%.1f",
        model.sample_rate,
        model.channels,
        model.num_codebooks,
        model.cardinality,
        model.frame_rate,
    )

    return model


def build_lm_model(
    cfg: "DictConfig",
    compression_model: Optional["torch.nn.Module"] = None,
) -> "torch.nn.Module":
    """Build the MusicGen language model from configuration.

    Constructs the transformer-based autoregressive language model that
    operates over discrete audio tokens. The model includes:
    - Codebook pattern provider (delayed pattern by default)
    - Conditioning provider (T5 text encoder, etc.)
    - Condition fuser (cross-attention or prepend)
    - Transformer decoder

    This is typically called internally by MusicGenSolver.build_model().
    For most training runs, use the MusicGenTrainer which handles this
    automatically.

    Args:
        cfg: Hydra configuration with model parameters under cfg.transformer_lm
            and cfg.codebooks_pattern.
        compression_model: Optional compression model to extract n_q and card
            parameters from. If None, these must be set in cfg.

    Returns:
        Constructed LMModel instance (not yet trained).

    Raises:
        ImportError: If audiocraft is not installed.
    """
    from audiocraft.models.builders import get_lm_model

    logger.info("Building LM model from config")
    model = get_lm_model(cfg)

    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(
        "LM model built: %.1fM total params, %.1fM trainable",
        total_params / 1e6,
        trainable_params / 1e6,
    )

    return model


def get_model_info(model_id: str = "facebook/encodec_32khz") -> dict:
    """Get information about a compression model without loading it.

    Args:
        model_id: Pretrained model identifier.

    Returns:
        Dict with model properties:
            - model_id: The model identifier
            - expected_sample_rate: Expected sample rate
            - expected_codebooks: Expected number of codebooks
            - expected_cardinality: Expected codebook vocabulary size
    """
    # Known model configurations
    known_models = {
        "facebook/encodec_32khz": {
            "model_id": "facebook/encodec_32khz",
            "expected_sample_rate": 32000,
            "expected_codebooks": 4,
            "expected_cardinality": 2048,
            "description": "EnCodec 32kHz mono, default tokenizer for MusicGen",
        },
        "facebook/encodec_24khz": {
            "model_id": "facebook/encodec_24khz",
            "expected_sample_rate": 24000,
            "expected_codebooks": 8,
            "expected_cardinality": 1024,
            "description": "EnCodec 24kHz, higher quality with more codebooks",
        },
        "dac_44khz": {
            "model_id": "dac_44khz",
            "expected_sample_rate": 44100,
            "expected_codebooks": 9,
            "expected_cardinality": 1024,
            "description": "Descript Audio Codec at 44.1kHz",
        },
        "dac_24khz": {
            "model_id": "dac_24khz",
            "expected_sample_rate": 24000,
            "expected_codebooks": 9,
            "expected_cardinality": 1024,
            "description": "Descript Audio Codec at 24kHz",
        },
    }

    if model_id in known_models:
        return known_models[model_id]

    return {
        "model_id": model_id,
        "description": "Custom or unknown model - load to inspect properties",
    }
