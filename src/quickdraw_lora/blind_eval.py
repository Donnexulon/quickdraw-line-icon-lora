from __future__ import annotations

import csv
import json
import random
from pathlib import Path

from .generate import save_one
from .prompts import PROMPTS


def make_blind_set(adapter: str, output: Path, seed: int = 42, strength: float = 0.6) -> Path:
    """Generate randomized base-versus-LoRA pairs plus an unshared answer key."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    mapping: list[dict[str, str | int]] = []
    score_rows: list[dict[str, str | int]] = []
    for prompt_id, prompt in enumerate(PROMPTS, 1):
        pair = [("base", None), ("lora", adapter)]
        rng.shuffle(pair)
        image_names: dict[str, str] = {}
        for label, (identity, selected_adapter) in zip(("A", "B"), pair):
            filename = f"{prompt_id:02d}_{label}.png"
            save_one(selected_adapter, prompt, 10_000 + prompt_id, output / filename, strength)
            image_names[label] = filename
            mapping.append({"prompt_id": prompt_id, "label": label, "identity": identity})
        score_rows.append(
            {
                "prompt_id": prompt_id,
                "prompt": prompt,
                "image_a": image_names["A"],
                "image_b": image_names["B"],
                "preferred_style_label": "",
                "preferred_prompt_label": "",
                "artifact_free_label": "",
                "notes": "",
            }
        )
    with (output / "scorecard.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=score_rows[0].keys())
        writer.writeheader()
        writer.writerows(score_rows)
    (output / "mapping.private.json").write_text(json.dumps(mapping, indent=2), encoding="utf-8")
    return output
