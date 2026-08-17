from __future__ import annotations

_CATEGORIES = ("airplane", "bicycle", "book", "camera", "computer", "house", "light bulb", "umbrella")

PROMPTS = [
    f"<quickdraw_icon> {template.format(item=item)}"
    for template in (
        "a simple hand-drawn black line icon of a {item}, centered on white",
        "a centered black line drawing of a {item} on a white background",
        "a minimal single-object black ink sketch of a {item}, centered on white",
    )
    for item in _CATEGORIES
]

NEGATIVE_PROMPT = "color, text, letters, watermark, logo, photorealistic, shading, duplicate objects"
