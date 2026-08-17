from __future__ import annotations

from .generate import generate_one, load_pipeline


def launch(adapter: str | None, host: str = "127.0.0.1", port: int = 7860) -> None:
    import gradio as gr

    pipeline = load_pipeline(adapter)

    def render(
        prompt: str,
        negative_prompt: str,
        seed: int,
        steps: int,
        guidance: float,
        strength: float,
        count: int,
    ):
        return [
            generate_one(pipeline, prompt, seed + offset, steps, guidance, negative_prompt, strength)
            for offset in range(count)
        ]

    with gr.Blocks(title="QuickDraw Line-Icon LoRA") as demo:
        gr.Markdown("# QuickDraw Line Icons\nLocal Stable Diffusion 1.5 + LoRA generator")
        with gr.Row():
            prompt = gr.Textbox(
                label="Prompt",
                value="<quickdraw_icon> a simple hand-drawn black line icon of a bicycle, centered on white",
            )
            negative = gr.Textbox(
                label="Negative prompt", value="color, text, watermark, photorealistic"
            )
        with gr.Row():
            seed = gr.Slider(0, 2_147_483_647, value=42, step=1, label="Seed")
            steps = gr.Slider(10, 60, value=30, step=1, label="Steps")
            guidance = gr.Slider(1, 15, value=7, step=0.5, label="Guidance")
            strength = gr.Slider(0, 1.2, value=0.6, step=0.05, label="LoRA strength")
            count = gr.Slider(1, 4, value=1, step=1, label="Images")
        button = gr.Button("Generate")
        gallery = gr.Gallery(label="Generated icons", columns=2)
        button.click(render, [prompt, negative, seed, steps, guidance, strength, count], gallery)
    demo.launch(server_name=host, server_port=port)
