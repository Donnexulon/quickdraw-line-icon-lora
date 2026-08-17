# Dataset card — QuickDraw line-icon subset

## Source

The project uses the Google QuickDraw dataset's simplified vector drawings. The official dataset is made available under **Creative Commons Attribution 4.0 International (CC BY 4.0)**. The raw source files are not committed; each category is downloaded from the public dataset endpoint during `prepare-data`.

Default categories: `airplane`, `bicycle`, `book`, `camera`, `computer`, `house`, `light bulb`, and `umbrella`.

## Preparation

`quickdraw-lora prepare-data` streams recognized drawings, deterministically samples the requested count for each category, renders 512 px PNG images, and writes captions plus a deterministic approximately 80/10/10 train/validation/test split.

Each image caption uses this template:

```text
<quickdraw_icon> a simple hand-drawn black line icon of a {category}, centered on white
```

The split is derived from a SHA-256 hash of the QuickDraw `key_id` and seed. A drawing's split therefore does not depend on download order or the machine that prepared the dataset.

## Limits and exclusions

- Use only categories selected for the project; do not include person-related or sensitive categories.
- QuickDraw sketches were crowdsourced and may be visually inconsistent. Only recognized drawings are used.
- The resulting images are simple black-line graphics, not SVG assets or a replacement for a production icon library.
- Preserve the dataset attribution and cite QuickDraw in any release or report.
