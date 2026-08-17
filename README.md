# QuickDraw Line-Icon LoRA

Fine-tune Stable Diffusion 1.5 with LoRA to generate consistent, hand-drawn black line icons from text prompts. The project turns a fixed, documented subset of QuickDraw vector sketches into high-resolution raster training images, so its data pipeline is reproducible and does not depend on ad-hoc web scraping.

## What it does

- Downloads recognized QuickDraw vector sketches from a selected set of safe everyday-object categories.
- Renders them at 512 px with deterministic train/validation/test splits and captions.
- Fine-tunes a rank-16 SD 1.5 LoRA through the official Diffusers training example.
- Generates icons through a CLI or a local Gradio interface.
- Compares base SD 1.5 and the LoRA over a fixed 24-prompt blinded evaluation suite.

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
accelerate config
quickdraw-lora prepare-data --samples-per-category 600
```

The default preparation run uses eight categories and creates 4,800 images with an approximately 80/10/10 deterministic train/validation/locked-test split. Category source files are cached under `data/raw/`; interrupted downloads retry and resume when you run the same command again. Raw files and rendered images are ignored by Git.

To protect split integrity, preparation refuses to write into a non-empty output folder. Use a new `--output` directory when creating another dataset version.

If a prepared dataset needs a new deterministic split rule, create a new version without downloading again:

```powershell
quickdraw-lora rebalance-splits --input data/prepared --output data/prepared-v2
```

```powershell
.\scripts\bootstrap_diffusers_examples.ps1
quickdraw-lora train --manifest data/prepared-v2/train/metadata.jsonl --output checkpoints/quickdraw-icons-r16
quickdraw-lora generate --adapter checkpoints/quickdraw-icons-r16 --prompt "<quickdraw_icon> a simple hand-drawn black line icon of a bicycle, centered on white" --strength 0.6
quickdraw-lora app --adapter checkpoints/quickdraw-icons-r16
```

The bootstrap script installs the pinned Diffusers `v0.39.0` checkout that supplies the training example. This prevents a version mismatch between the script and the installed `diffusers` package.

## Verified evaluation

In a blinded 24-prompt, single-reviewer comparison, the LoRA was preferred for the intended hand-drawn style in 18/24 pairs (75.0%). It was not preferred over the base model for prompt adherence or artifact freedom (11/24 pairs for each), so those trade-offs are documented rather than hidden. Full settings and results are in [`results/release.json`](results/release.json).

## Example generations

These images were generated locally with the released LoRA using the supported QuickDraw categories.

| Airplane | Book | Camera |
| --- | --- | --- |
| ![Hand-drawn airplane icon](assets/gallery/airplane.webp) | ![Hand-drawn book icon](assets/gallery/book.webp) | ![Hand-drawn camera icon](assets/gallery/camera.webp) |

| Computer | House | Umbrella |
| --- | --- | --- |
| ![Hand-drawn computer icon](assets/gallery/computer.webp) | ![Hand-drawn house icon](assets/gallery/house.webp) | ![Hand-drawn umbrella icon](assets/gallery/umbrella.webp) |

## Project flow

```mermaid
flowchart LR
  A[QuickDraw vectors] --> B[Deterministic render and split]
  B --> C[Captioned 512 px images]
  C --> D[SD 1.5 LoRA]
  D --> E[CLI and Gradio generator]
  D --> F[24-prompt blinded comparison]
```

## Verification

```powershell
pytest
ruff check src tests
```

See [the dataset card](docs/DATASET_CARD.md), [evaluation protocol](docs/EVALUATION_PROTOCOL.md), and [model card](docs/MODEL_CARD.md).
