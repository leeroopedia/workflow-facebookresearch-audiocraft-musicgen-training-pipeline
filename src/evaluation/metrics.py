"""
Evaluation metrics for MusicGen training.

Wraps AudioCraft's evaluation metrics (FAD, KLD, CLAP text consistency,
chroma cosine similarity) into a unified evaluator that can be run on
generated audio samples against reference datasets.
"""

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import torch

logger = logging.getLogger(__name__)


class MetricsEvaluator:
    """Unified evaluator for MusicGen audio generation quality.

    Computes standard metrics used to assess music generation models:

    - **FAD** (Frechet Audio Distance): Measures distributional similarity
      between generated and reference audio using VGGish embeddings.
      Lower is better.

    - **KLD** (KL Divergence): Measures how well generated audio matches
      the class distribution of reference audio using a PaSST classifier.
      Lower is better.

    - **CLAP Text Consistency**: Measures alignment between generated audio
      and the text descriptions used to condition generation. Uses CLAP
      embeddings. Higher is better.

    - **Chroma Cosine Similarity**: Measures melodic similarity between
      generated and reference audio using chromagram features. Higher is
      better (relevant for melody-conditioned models).

    Args:
        sample_rate: Sample rate of audio to evaluate.
        device: Computation device.
    """

    def __init__(
        self,
        sample_rate: int = 32000,
        device: str = "cuda",
    ):
        self.sample_rate = sample_rate
        self.device = device
        self._metrics = {}

    def setup_fad(
        self,
        model_path: Optional[str] = None,
        tf_bin: Optional[str] = None,
    ) -> None:
        """Initialize the FAD metric.

        FAD requires TensorFlow and the frechet_audio_distance library.

        Args:
            model_path: Path to VGGish model checkpoint.
            tf_bin: Path to TensorFlow Python binary (if separate env).
        """
        try:
            from audiocraft.metrics.fad import FrechetAudioDistanceMetric

            self._metrics["fad"] = FrechetAudioDistanceMetric(
                bin=tf_bin,
                model_path=model_path,
            )
            logger.info("FAD metric initialized")
        except ImportError as e:
            logger.warning("Cannot initialize FAD: %s", e)

    def setup_kld(
        self,
        pretrained_length: int = 20,
    ) -> None:
        """Initialize the KLD metric.

        KLD uses a PaSST audio classifier pretrained on AudioSet.

        Args:
            pretrained_length: Expected input length in seconds (20 or 30).
        """
        try:
            from audiocraft.metrics.kld import PasstKLDivergenceMetric

            self._metrics["kld"] = PasstKLDivergenceMetric(
                pretrained_length=pretrained_length,
            )
            logger.info("KLD metric initialized (pretrained_length=%d)", pretrained_length)
        except ImportError as e:
            logger.warning("Cannot initialize KLD: %s", e)

    def setup_clap_consistency(
        self,
        model_path: str,
        model_arch: str = "HTSAT-base",
        enable_fusion: bool = False,
    ) -> None:
        """Initialize the CLAP text consistency metric.

        Args:
            model_path: Path to CLAP model checkpoint.
            model_arch: CLAP architecture ('HTSAT-tiny' or 'HTSAT-base').
            enable_fusion: Whether to enable CLAP feature fusion.
        """
        try:
            from audiocraft.metrics.clap_consistency import CLAPTextConsistencyMetric

            self._metrics["text_consistency"] = CLAPTextConsistencyMetric(
                model_path=model_path,
                model_arch=model_arch,
                enable_fusion=enable_fusion,
            )
            logger.info("CLAP text consistency metric initialized")
        except ImportError as e:
            logger.warning("Cannot initialize CLAP: %s", e)

    def setup_chroma_cosine(
        self,
        n_chroma: int = 12,
        radix2_exp: int = 14,
    ) -> None:
        """Initialize the chroma cosine similarity metric.

        Args:
            n_chroma: Number of chroma bins (12 for standard chromagram).
            radix2_exp: FFT size as power of 2.
        """
        try:
            from audiocraft.metrics.chroma_cosine import ChromaCosineSimilarityMetric

            self._metrics["chroma_cosine"] = ChromaCosineSimilarityMetric(
                sample_rate=self.sample_rate,
                n_chroma=n_chroma,
                radix2_exp=radix2_exp,
            )
            logger.info("Chroma cosine similarity metric initialized")
        except ImportError as e:
            logger.warning("Cannot initialize chroma cosine: %s", e)

    def evaluate(
        self,
        generated_audio: torch.Tensor,
        reference_audio: torch.Tensor,
        descriptions: Optional[List[str]] = None,
        sample_rates: Optional[torch.Tensor] = None,
    ) -> Dict[str, float]:
        """Run all initialized metrics on a batch of audio.

        Args:
            generated_audio: Generated audio tensor [B, C, T].
            reference_audio: Reference audio tensor [B, C, T].
            descriptions: Text descriptions used for generation (needed for
                CLAP text consistency).
            sample_rates: Per-sample rates tensor [B]. If None, uses
                self.sample_rate for all.

        Returns:
            Dict mapping metric names to scores.
        """
        if not self._metrics:
            logger.warning("No metrics initialized. Call setup_* methods first.")
            return {}

        results = {}
        batch_size = generated_audio.shape[0]
        sizes = torch.tensor([generated_audio.shape[-1]] * batch_size)

        if sample_rates is None:
            sample_rates = torch.tensor([self.sample_rate] * batch_size)

        for name, metric in self._metrics.items():
            try:
                if name == "text_consistency" and descriptions is not None:
                    metric.update(
                        generated_audio,
                        descriptions,
                        sizes,
                        sample_rates,
                    )
                else:
                    metric.update(
                        generated_audio,
                        reference_audio,
                        sizes,
                        sample_rates,
                    )

                result = metric.compute()
                if isinstance(result, dict):
                    for k, v in result.items():
                        results[f"{name}_{k}"] = v.item() if torch.is_tensor(v) else v
                else:
                    results[name] = result.item() if torch.is_tensor(result) else result

                metric.reset()
                logger.info("  %s: %s", name, results.get(name, result))

            except Exception as e:
                logger.warning("Error computing %s: %s", name, e)
                results[name] = float("nan")

        return results

    @property
    def available_metrics(self) -> List[str]:
        """List currently initialized metric names."""
        return list(self._metrics.keys())
