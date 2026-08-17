"""Deterministic QuickDraw download, rendering, captioning, and data splitting."""

from __future__ import annotations

import hashlib
import http.client
import json
import random
import shutil
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageDraw

QUICKDRAW_BASE_URL = "https://storage.googleapis.com/quickdraw_dataset/full/simplified"
DEFAULT_CATEGORIES = ("airplane", "bicycle", "book", "camera", "computer", "house", "light bulb", "umbrella")
SPLITS = ("train", "val", "test")


@dataclass(frozen=True)
class PreparedSample:
    category: str
    key_id: str
    drawing: list[list[list[int]]]


def category_url(category: str) -> str:
    return f"{QUICKDRAW_BASE_URL}/{urllib.parse.quote(category)}.ndjson"


def deterministic_split(key_id: str, seed: int) -> str:
    """Use a stable hash so a source drawing never crosses dataset splits."""
    digest = hashlib.sha256(f"{seed}:{key_id}".encode()).digest()
    fraction = int.from_bytes(digest[:8], byteorder="big") / 2**64
    return "train" if fraction < 0.8 else "val" if fraction < 0.9 else "test"


def caption(category: str) -> str:
    return f"<quickdraw_icon> a simple hand-drawn black line icon of a {category}, centered on white"


def download_category(category: str, raw_cache: Path, retries: int = 5) -> Path:
    """Download a category once, resuming a partial Google Storage transfer on retry."""
    raw_cache = Path(raw_cache)
    raw_cache.mkdir(parents=True, exist_ok=True)
    destination = raw_cache / f"{category.replace(' ', '_')}.ndjson"
    partial = destination.with_suffix(".ndjson.part")
    if destination.is_file():
        return destination
    url = category_url(category)
    last_error: OSError | urllib.error.URLError | http.client.HTTPException | None = None
    for attempt in range(1, retries + 1):
        offset = partial.stat().st_size if partial.is_file() else 0
        headers = {"User-Agent": "quickdraw-line-icon-lora/0.1"}
        if offset:
            headers["Range"] = f"bytes={offset}-"
        request = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                # A server that ignores Range must start the file over rather than corrupt it.
                append = offset > 0 and response.status == 206
                with partial.open("ab" if append else "wb") as output:
                    while chunk := response.read(1024 * 1024):
                        output.write(chunk)
            partial.replace(destination)
            return destination
        except (OSError, urllib.error.URLError, http.client.HTTPException) as error:
            last_error = error
            if attempt == retries:
                break
    raise RuntimeError(
        f"Could not download {category!r} after {retries} attempts. "
        f"Keep the partial file and retry the same command to resume it. Last error: {last_error}"
    )


def _reservoir_samples(path: Path, count: int, seed: int) -> list[PreparedSample]:
    """Sample recognized drawings from a locally cached category file."""
    reservoir: list[PreparedSample] = []
    rng = random.Random(seed)
    seen = 0
    with Path(path).open(encoding="utf-8") as response:
        for raw_line in response:
            record = json.loads(raw_line)
            if not record.get("recognized"):
                continue
            sample = PreparedSample(
                category=str(record["word"]),
                key_id=str(record["key_id"]),
                drawing=record["drawing"],
            )
            seen += 1
            if len(reservoir) < count:
                reservoir.append(sample)
                continue
            index = rng.randrange(seen)
            if index < count:
                reservoir[index] = sample
    if len(reservoir) < count:
        raise ValueError(f"Only found {len(reservoir)} recognized samples in {path}; expected {count}")
    return sorted(reservoir, key=lambda item: item.key_id)


def render_drawing(drawing: list[list[list[int]]], size: int = 512, line_width: int = 6) -> Image.Image:
    """Render vector strokes with a consistent margin and aspect ratio."""
    points = [(x, y) for stroke in drawing for x, y in zip(stroke[0], stroke[1])]
    if not points:
        raise ValueError("Drawing has no points")
    min_x, max_x = min(x for x, _ in points), max(x for x, _ in points)
    min_y, max_y = min(y for _, y in points), max(y for _, y in points)
    span_x, span_y = max(max_x - min_x, 1), max(max_y - min_y, 1)
    margin = int(size * 0.12)
    scale = min((size - 2 * margin) / span_x, (size - 2 * margin) / span_y)
    offset_x = (size - span_x * scale) / 2 - min_x * scale
    offset_y = (size - span_y * scale) / 2 - min_y * scale
    image = Image.new("RGB", (size, size), "white")
    painter = ImageDraw.Draw(image)
    for stroke in drawing:
        path = [(int(x * scale + offset_x), int(y * scale + offset_y)) for x, y in zip(stroke[0], stroke[1])]
        if len(path) == 1:
            x, y = path[0]
            painter.ellipse((x - line_width, y - line_width, x + line_width, y + line_width), fill="black")
        elif len(path) > 1:
            painter.line(path, fill="black", width=line_width, joint="curve")
    return image


def _write_metadata(rows: Iterable[dict[str, str]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")


def prepare_dataset(
    output: Path,
    categories: Iterable[str] = DEFAULT_CATEGORIES,
    samples_per_category: int = 600,
    seed: int = 42,
    size: int = 512,
    raw_cache: Path | None = None,
) -> dict[str, int]:
    """Download a reproducible subset and create split-specific ImageFolder directories."""
    if samples_per_category < 10:
        raise ValueError("samples_per_category must be at least 10")
    output = Path(output)
    raw_cache = Path(raw_cache) if raw_cache else output.parent / "raw"
    if output.exists() and any(output.iterdir()):
        raise ValueError(
            f"Output directory {output} already contains prepared data. "
            "Use a new --output directory to avoid mixing incompatible splits."
        )
    category_list = tuple(categories)
    if not category_list:
        raise ValueError("At least one category is required")
    metadata: dict[str, list[dict[str, str]]] = {split: [] for split in SPLITS}
    for category in category_list:
        source_path = download_category(category, raw_cache)
        samples = _reservoir_samples(source_path, samples_per_category, seed)
        for sample in samples:
            split = deterministic_split(sample.key_id, seed)
            target = output / split
            target.mkdir(parents=True, exist_ok=True)
            file_name = f"{category.replace(' ', '_')}-{sample.key_id}.png"
            render_drawing(sample.drawing, size=size).save(target / file_name)
            metadata[split].append({"file_name": file_name, "text": caption(sample.category)})
    for split, rows in metadata.items():
        _write_metadata(rows, output / split / "metadata.jsonl")
    (output / "release-metadata.json").write_text(
        json.dumps(
            {
                "categories": category_list,
                "source_urls": {category: category_url(category) for category in category_list},
                "raw_cache": str(raw_cache),
                "samples_per_category": samples_per_category,
                "seed": seed,
                "image_size": size,
                "split_counts": {split: len(rows) for split, rows in metadata.items()},
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return {split: len(rows) for split, rows in metadata.items()}


def rebalance_dataset(input_dir: Path, output: Path, seed: int = 42) -> dict[str, int]:
    """Rebuild split folders from an existing prepared dataset without re-downloading it."""
    input_dir, output = Path(input_dir), Path(output)
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"Output directory {output} already contains prepared data.")
    metadata: dict[str, list[dict[str, str]]] = {split: [] for split in SPLITS}
    for old_split in SPLITS:
        metadata_file = input_dir / old_split / "metadata.jsonl"
        if not metadata_file.is_file():
            continue
        for raw_line in metadata_file.read_text(encoding="utf-8").splitlines():
            if not raw_line.strip():
                continue
            row = json.loads(raw_line)
            file_name = str(row["file_name"])
            source = input_dir / old_split / file_name
            if not source.is_file():
                raise FileNotFoundError(f"Missing prepared image listed in metadata: {source}")
            key_id = Path(file_name).stem.rsplit("-", maxsplit=1)[-1]
            new_split = deterministic_split(key_id, seed)
            destination = output / new_split / file_name
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)
            metadata[new_split].append({"file_name": file_name, "text": str(row["text"])})
    if not sum(len(rows) for rows in metadata.values()):
        raise ValueError(f"No metadata found in {input_dir}")
    for split, rows in metadata.items():
        _write_metadata(rows, output / split / "metadata.jsonl")
    (output / "release-metadata.json").write_text(
        json.dumps(
            {
                "rebalanced_from": str(input_dir),
                "seed": seed,
                "split_counts": {split: len(rows) for split, rows in metadata.items()},
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return {split: len(rows) for split, rows in metadata.items()}
