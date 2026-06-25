# CoDiR: Confidence-Guided Diffusion Refinement for Semi-Supervised Histopathology Segmentation

Official PyTorch implementation of **CoDiR**. This repository provides training, evaluation, and inference for semi-supervised gland segmentation on **GLAS** and **CRAG**.

## Project Structure

```
.
├── configs/          # GLAS & CRAG experiment configs
├── datasets/         # Data loading & augmentations
├── evaluation/       # Metrics, sliding-window inference, test runner
├── losses/           # Segmentation losses
├── models/           # Segmentation backbone, diffusion model
├── scripts/          # train.py, test.py, inference.py
├── trainers/         # Training loop
├── utils/            # Config, logging, checkpoints
├── outputs/          # Checkpoints & logs (created at runtime)
├── pyproject.toml
└── uv.lock
```

## Installation

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then:

```bash
git clone https://github.com/mahmoodlab/CONCH
cd CONCH
uv pip install -e .
cd ..

uv sync

uv pip install torch==2.0.1 torchvision==0.15.2 torchaudio==2.0.2 \
  --index-url https://download.pytorch.org/whl/cu118
```

Activate the environment (optional):

```bash
source .venv/bin/activate
```

Create a `.env` file with your Hugging Face token (required for the UNI backbone):

```bash
echo 'hf_token=hf_...' > .env
```

## Dataset

Set `paths.data_root` in `configs/glas.yaml` or `configs/crag.yaml` if needed.

```
data/
└── dataset/
    ├── glas/dataset_10/
    │   ├── train_sup/{image, mask}
    │   ├── train_unsup/{image, mask}
    │   ├── val/{image, mask}
    │   └── test/{image, mask}
    └── crag/dataset_10/
        └── ...
```

Default: `./data/dataset/<glas|crag>/dataset_10`.

## Training

```bash
uv run python scripts/train.py --config configs/glas.yaml
uv run python scripts/train.py --config configs/crag.yaml
```

Checkpoints and logs are saved to `outputs/checkpoints/<dataset>/` and `outputs/logs/<dataset>/`.

## Test & Inference

```bash
uv run python scripts/test.py --config configs/glas.yaml

uv run python scripts/inference.py \
  --config configs/glas.yaml \
  --image /path/to/image.png \
  --out pred.png

uv run python scripts/inference.py --config configs/glas.yaml --save-masks
```
