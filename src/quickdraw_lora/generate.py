from __future__ import annotations

from pathlib import Path

from .prompts import NEGATIVE_PROMPT


def load_pipeline(adapter: str | None = None):
    import torch
    from diffusers import StableDiffusionPipeline

    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    pipeline = StableDiffusionPipeline.from_pretrained(
        "runwayml/stable-diffusion-v1-5", torch_dtype=dtype, safety_checker=None
    ).to("cuda" if torch.cuda.is_available() else "cpu")
    if adapter:
        pipeline.load_lora_weights(adapter)
    return pipeline


def generate_one(
    pipeline,
    prompt: str,
    seed: int,
    steps: int = 30,
    guidance: float = 7.0,
    negative_prompt: str = NEGATIVE_PROMPT,
    strength: float = 1.0,
):
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    generator = torch.Generator(device=device).manual_seed(seed)
    return pipeline(
        prompt=prompt,
        negative_prompt=negative_prompt,
        num_inference_steps=steps,
        guidance_scale=guidance,
        generator=generator,
        cross_attention_kwargs={"scale": strength},
    ).images[0]


def save_one(adapter: str | None, prompt: str, seed: int, output: Path, strength: float = 1.0) -> Path:
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    generate_one(load_pipeline(adapter), prompt, seed, strength=strength).save(output)
    return output
