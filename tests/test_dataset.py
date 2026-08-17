import json

from PIL import Image

from quickdraw_lora.dataset import (
    _write_metadata,
    caption,
    deterministic_split,
    rebalance_dataset,
    render_drawing,
)


def test_split_is_deterministic_and_exclusive() -> None:
    keys = ["1", "2", "3", "4", "5", "600000001"]
    first = [deterministic_split(key, 42) for key in keys]
    second = [deterministic_split(key, 42) for key in keys]
    assert first == second
    assert set(first).issubset({"train", "val", "test"})


def test_split_distribution_tracks_the_documented_ratio() -> None:
    splits = [deterministic_split(str(index), 42) for index in range(10_000)]
    assert 0.77 < splits.count("train") / len(splits) < 0.83
    assert 0.08 < splits.count("val") / len(splits) < 0.12
    assert 0.08 < splits.count("test") / len(splits) < 0.12


def test_caption_keeps_the_trigger_and_category() -> None:
    assert caption("light bulb") == (
        "<quickdraw_icon> a simple hand-drawn black line icon of a light bulb, centered on white"
    )


def test_render_drawing_produces_a_white_canvas_with_black_strokes() -> None:
    drawing = [[[0, 255], [0, 255]]]
    image = render_drawing(drawing, size=64, line_width=2)
    assert image.size == (64, 64)
    assert image.getpixel((0, 0)) == (255, 255, 255)
    assert min(channel for pixel in image.getdata() for channel in pixel) == 0


def test_metadata_writer_creates_an_empty_split_directory(tmp_path) -> None:
    target = tmp_path / "empty-validation" / "metadata.jsonl"
    _write_metadata([], target)
    assert target.read_text(encoding="utf-8") == "\n"


def test_rebalance_moves_existing_metadata_into_the_correct_new_split(tmp_path) -> None:
    source = tmp_path / "old"
    image_name = "book-123.png"
    (source / "train").mkdir(parents=True)
    Image.new("RGB", (2, 2), "white").save(source / "train" / image_name)
    _write_metadata(
        [{"file_name": image_name, "text": caption("book")}], source / "train" / "metadata.jsonl"
    )
    result = rebalance_dataset(source, tmp_path / "new", seed=42)
    split = deterministic_split("123", 42)
    assert result[split] == 1
    assert (tmp_path / "new" / split / image_name).is_file()
    rows = (tmp_path / "new" / split / "metadata.jsonl").read_text(encoding="utf-8")
    assert json.loads(rows)["file_name"] == image_name
