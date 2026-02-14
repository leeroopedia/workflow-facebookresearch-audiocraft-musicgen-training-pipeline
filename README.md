# MusicGen Training Pipeline

> End-to-end training pipeline for MusicGen autoregressive language models using Meta's AudioCraft framework.

## Overview

### What is this?

MusicGen is a neural network that generates music from text descriptions. This repository provides a structured training pipeline that takes you from raw audio data to a trained MusicGen model capable of generating music conditioned on text prompts like "upbeat electronic dance music" or "calm piano ballad."

### Why use this?

Training a MusicGen model from scratch involves coordinating many moving parts: dataset preparation, audio tokenization, distributed training, metric evaluation, and checkpoint management. AudioCraft provides all the building blocks but expects familiarity with its internal Dora/Hydra configuration system. This pipeline wraps that complexity into clear scripts with documented configurations, so you can focus on your data and training goals rather than infrastructure.

### When to use this?

Use this pipeline when you need to:

- **Train from scratch** on a custom music dataset with specific genres, instruments, or styles
- **Fine-tune** an existing MusicGen model (small/medium/large) on your own data
- **Evaluate** model quality using standard audio generation metrics (FAD, KLD, CLAP)
- **Export** trained models for inference deployment

**Example use cases:**
- Train a model specialized in a particular music genre (e.g., lo-fi hip hop, classical orchestral)
- Fine-tune MusicGen on proprietary music libraries for production use
- Research new conditioning approaches or architecture modifications
- Reproduce MusicGen training results for academic benchmarking

---

## Quick Start

### Prerequisites

- Python 3.10+
- CUDA-capable GPU (1 GPU minimum for debugging, 32+ GPUs recommended for full training)
- 50GB+ disk space for checkpoints and generated samples

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-facebookresearch-audiocraft-musicgen-training-pipeline.git
cd workflow-facebookresearch-audiocraft-musicgen-training-pipeline
pip install -r requirements.txt
```

### Basic Usage

**1. Prepare your dataset:**

```bash
# Create a manifest from a directory of audio files with companion .json metadata
python scripts/prepare_data.py \
    --audio-dir /path/to/your/music/ \
    --output-dir ./data/my_dataset \
    --with-metadata \
    --split
```

Each audio file should have a companion `.json` file with metadata:
```json
{
    "title": "Summer Breeze",
    "artist": "Example Artist",
    "description": "upbeat tropical house with steel drums and synth pads",
    "genre": "electronic",
    "bpm": 124,
    "key": "C major"
}
```

**2. Launch training (via Dora):**

```bash
# Train MusicGen-small from scratch
python scripts/train.py --dora \
    --solver musicgen/musicgen_base_32khz \
    --override optim.lr=1e-4 \
    --override dataset.batch_size=64

# Fine-tune from pretrained model
python scripts/train.py --dora \
    --solver musicgen/musicgen_base_32khz \
    --continue-from facebook/musicgen-small \
    --override optim.lr=1e-5 \
    --override optim.epochs=50
```

**3. Evaluate the trained model:**

```bash
python scripts/evaluate.py \
    --model facebook/musicgen-small \
    --prompts "jazz piano trio" "heavy metal guitar riff" \
    --duration 10 \
    --output-dir ./eval_output
```

**4. Export for inference:**

```bash
python scripts/export_model.py \
    --sig abc12345 \
    --output ./exported_model/
```

---

## Project Structure

```
workflow-facebookresearch-audiocraft-musicgen-training-pipeline/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   ├── default.yaml                    # Default training hyperparameters
│   └── experiments/
│       ├── finetune_small.yaml         # Fine-tuning MusicGen-small
│       └── train_medium_fsdp.yaml      # Training MusicGen-medium with FSDP
├── src/
│   ├── __init__.py
│   ├── data/
│   │   ├── __init__.py
│   │   ├── dataset.py                  # MusicTrainingDataset for loading audio segments
│   │   ├── manifest.py                 # JSONL manifest creation and validation
│   │   └── transforms.py              # Audio preprocessing (resample, normalize)
│   ├── models/
│   │   ├── __init__.py
│   │   └── builder.py                 # Compression model and LM model loading
│   ├── training/
│   │   ├── __init__.py
│   │   ├── trainer.py                 # MusicGenTrainer orchestration class
│   │   └── checkpoint.py             # Checkpoint save/load/export management
│   ├── evaluation/
│   │   ├── __init__.py
│   │   └── metrics.py                # FAD, KLD, CLAP text consistency evaluator
│   └── utils/
│       ├── __init__.py
│       ├── environment.py            # AudioCraft environment configuration
│       └── config.py                 # Config loading, merging, and building
├── scripts/
│   ├── train.py                      # Main training entry point
│   ├── prepare_data.py               # Dataset manifest creation
│   ├── evaluate.py                   # Model evaluation and sample generation
│   └── export_model.py              # Model export for inference
└── tests/
    ├── __init__.py
    ├── test_config.py                # Config management tests
    ├── test_manifest.py              # Manifest validation tests
    └── test_checkpoint.py            # Checkpoint management tests
```

**Why this structure?** This follows standard ML training project conventions: `config/` for hyperparameters, `src/` for library code organized by responsibility (data, models, training, evaluation), `scripts/` for user-facing entry points, and `tests/` for validation. The separation between `src/training/trainer.py` (orchestration) and `scripts/train.py` (CLI) keeps the training logic reusable while providing a clean command-line interface.

---

## Configuration

Training is configured through YAML files that mirror AudioCraft's Hydra config system. The default config (`config/default.yaml`) provides sensible defaults; experiment-specific overrides go in `config/experiments/`.

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `sample_rate` | Audio sample rate (must match compression model) | `32000` |
| `dataset.batch_size` | Total batch size across all GPUs | `128` |
| `dataset.segment_duration` | Training audio segment length in seconds | `30` |
| `optim.epochs` | Number of training epochs | `200` |
| `optim.updates_per_epoch` | Gradient steps per epoch | `2000` |
| `optim.lr` | Learning rate | `1e-4` |
| `optim.optimizer` | Optimizer type (`adamw`, `adam`, `dadam`) | `adamw` |
| `optim.max_norm` | Gradient clipping max norm | `1.0` |
| `optim.ema.use` | Enable Exponential Moving Average of weights | `true` |
| `schedule.lr_scheduler` | LR schedule (`cosine`, `exponential`, `step`) | `cosine` |
| `schedule.cosine.warmup` | Warmup steps for cosine schedule | `4000` |
| `generate.every` | Generate audio samples every N epochs | `25` |
| `evaluate.every` | Run evaluation metrics every N epochs | `25` |
| `checkpoint.save_every` | Save persistent checkpoint every N epochs | `50` |
| `checkpoint.keep_last` | Number of recent checkpoints to retain | `10` |

### Compression Model Options

| Model | Sample Rate | Codebooks | Use Case |
|-------|-------------|-----------|----------|
| `facebook/encodec_32khz` | 32 kHz | 4 | Default for MusicGen |
| `facebook/encodec_24khz` | 24 kHz | 8 | Higher quality, more compute |
| `dac_44khz` | 44.1 kHz | 9 | Descript Audio Codec |

### Model Scales

| Scale | Parameters | GPUs (recommended) | Optimizer |
|-------|-----------|-------------------|-----------|
| Small | 300M | 32 | DAdaptAdam (lr=1) |
| Medium | 1.5B | 64 | AdamW (lr=1e-4) + FSDP |
| Large | 3.3B | 96 | AdamW (lr=1e-4) + FSDP |

---

## Detailed Usage

### Step-by-Step Training Guide

#### Step 1: Environment Setup

Set environment variables for your cluster:

```bash
export AUDIOCRAFT_TEAM=default           # Team config (default/labs/custom)
export AUDIOCRAFT_DORA_DIR=./outputs/dora  # Experiment output directory
export AUDIOCRAFT_REFERENCE_DIR=/path/to/refs  # Shared model references (for FAD/CLAP)
```

#### Step 2: Prepare Audio Dataset

Your audio files need companion JSON metadata files:

```
my_dataset/
├── track001.wav
├── track001.json    # {"description": "upbeat pop", "genre": "pop", "bpm": 120}
├── track002.mp3
├── track002.json
└── ...
```

Create the training manifest:

```bash
python scripts/prepare_data.py \
    --audio-dir ./my_dataset/ \
    --output-dir ./data/prepared/ \
    --with-metadata \
    --split \
    --split-ratios 0.9,0.05,0.05
```

This creates `train.jsonl`, `valid.jsonl`, and `evaluate.jsonl` splits.

Validate your manifest:

```bash
python scripts/prepare_data.py --validate ./data/prepared/train.jsonl
```

#### Step 3: Select Audio Tokenizer

The default tokenizer is `facebook/encodec_32khz`. To use a different one:

```bash
python scripts/train.py --dora \
    --solver musicgen/musicgen_base_32khz \
    --override compression_model_checkpoint=//pretrained/facebook/encodec_24khz \
    --override sample_rate=24000
```

#### Step 4: Configure and Launch Training

For a quick debugging run on 1 GPU:

```bash
python scripts/train.py --dora \
    --solver musicgen/musicgen_base_32khz \
    --override dataset.batch_size=4 \
    --override optim.updates_per_epoch=10 \
    --override optim.epochs=2
```

For production training with Dora grids:

```bash
# Uses SLURM for multi-node distributed training
dora grid musicgen.musicgen_base_32khz
```

#### Step 5: Monitor Training

```bash
# Tail training logs for an experiment
dora info -f <SIGNATURE> -t

# List running experiments
dora info
```

Training logs include:
- **Cross-entropy loss** and **perplexity** (per epoch)
- **Generated audio samples** (every `generate.every` epochs)
- **Evaluation metrics** (every `evaluate.every` epochs)

#### Step 6: Export Trained Model

```bash
# Export from Dora experiment
python scripts/export_model.py --sig <SIGNATURE> --output ./my_model/

# Validate the export
python scripts/export_model.py --validate ./my_model/
```

### Fine-Tuning

```bash
python scripts/train.py --dora \
    --solver musicgen/musicgen_base_32khz \
    --continue-from facebook/musicgen-small \
    --override optim.lr=1e-5 \
    --override optim.epochs=50 \
    --override dataset.batch_size=32
```

Or use the provided experiment config:

```bash
python scripts/train.py \
    --config config/default.yaml \
    --experiment config/experiments/finetune_small.yaml
```

### Distributed Training with FSDP

For models larger than 300M parameters:

```bash
python scripts/train.py --dora \
    --solver musicgen/musicgen_base_32khz \
    --override model/lm/model_scale=medium \
    --override autocast=false \
    --override fsdp.use=true \
    --override optim.optimizer=adamw \
    --override optim.lr=1e-4 \
    --distributed
```

---

## Development

### Running Tests

```bash
pip install pytest
pytest tests/ -v
```

### Code Style

This project follows standard Python conventions with type hints on public function signatures.

---

## References

- [AudioCraft Repository](https://github.com/facebookresearch/audiocraft) - Original implementation
- [MusicGen Paper](https://arxiv.org/abs/2306.05284) - "Simple and Controllable Music Generation" (Copet et al., 2023)
- [AudioCraft Training Documentation](https://facebookresearch.github.io/audiocraft/TRAINING.html)
- [EnCodec Paper](https://arxiv.org/abs/2210.13438) - Audio compression model used for tokenization
- [Dora Documentation](https://github.com/facebookresearch/dora) - Experiment management framework

---

## License

This project wraps Meta's AudioCraft framework. See the [AudioCraft license](https://github.com/facebookresearch/audiocraft/blob/main/LICENSE) for terms governing the upstream code. Code in this repository is provided under the MIT License.
