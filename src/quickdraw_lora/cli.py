from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

from .app import launch
from .blind_eval import make_blind_set
from .dataset import DEFAULT_CATEGORIES, prepare_dataset, rebalance_dataset
from .generate import save_one


def prepare_data(args: argparse.Namespace) -> int:
    categories = args.category or list(DEFAULT_CATEGORIES)
    print(
        prepare_dataset(
            output=Path(args.output),
            categories=categories,
            samples_per_category=args.samples_per_category,
            seed=args.seed,
            size=args.size,
            raw_cache=Path(args.raw_cache),
        )
    )
    return 0


def rebalance_data(args: argparse.Namespace) -> int:
    print(rebalance_dataset(Path(args.input), Path(args.output), args.seed))
    return 0


def train(args: argparse.Namespace) -> int:
    script = Path(args.examples_dir) / "examples" / "text_to_image" / "train_text_to_image_lora.py"
    if not script.is_file():
        raise SystemExit(
            f"Diffusers example not found at {script}. Run scripts/bootstrap_diffusers_examples.ps1 first."
        )
    command = [
        "accelerate",
        "launch",
        str(script),
        "--pretrained_model_name_or_path",
        "runwayml/stable-diffusion-v1-5",
        "--train_data_dir",
        str(Path(args.manifest).parent),
        "--image_column",
        "image",
        "--caption_column",
        "text",
        "--resolution",
        "512",
        "--train_batch_size",
        "1",
        "--gradient_accumulation_steps",
        "4",
        "--gradient_checkpointing",
        "--mixed_precision",
        "fp16",
        "--rank",
        "16",
        "--learning_rate",
        "0.0001",
        "--max_train_steps",
        str(args.steps),
        "--checkpointing_steps",
        "500",
        "--seed",
        str(args.seed),
        "--output_dir",
        args.output,
    ]
    if args.xformers:
        command.append("--enable_xformers_memory_efficient_attention")
    print("Running:", " ".join(command))
    return subprocess.call(command)


def generate(args: argparse.Namespace) -> int:
    print(f"Wrote {save_one(args.adapter, args.prompt, args.seed, Path(args.output), args.strength)}")
    return 0


def blind_set(args: argparse.Namespace) -> int:
    print(
        f"Wrote blinded comparison set to "
        f"{make_blind_set(args.adapter, Path(args.output), args.seed, args.strength)}"
    )
    return 0


def run_app(args: argparse.Namespace) -> int:
    launch(args.adapter, args.host, args.port)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="quickdraw-lora")
    actions = parser.add_subparsers(dest="command", required=True)
    prepare = actions.add_parser("prepare-data")
    prepare.add_argument("--output", default="data/prepared")
    prepare.add_argument("--category", action="append")
    prepare.add_argument("--samples-per-category", type=int, default=600)
    prepare.add_argument("--seed", type=int, default=42)
    prepare.add_argument("--size", type=int, default=512)
    prepare.add_argument("--raw-cache", default="data/raw")
    prepare.set_defaults(func=prepare_data)
    rebalance = actions.add_parser("rebalance-splits")
    rebalance.add_argument("--input", default="data/prepared")
    rebalance.add_argument("--output", default="data/prepared-v2")
    rebalance.add_argument("--seed", type=int, default=42)
    rebalance.set_defaults(func=rebalance_data)
    fit = actions.add_parser("train")
    fit.add_argument("--manifest", default="data/prepared/train/metadata.jsonl")
    fit.add_argument("--output", default="checkpoints/quickdraw-icons-r16")
    fit.add_argument("--examples-dir", default="vendor/diffusers")
    fit.add_argument("--steps", type=int, default=4_000)
    fit.add_argument("--seed", type=int, default=42)
    fit.add_argument("--xformers", action="store_true")
    fit.set_defaults(func=train)
    image = actions.add_parser("generate")
    image.add_argument("--adapter", required=True)
    image.add_argument("--prompt", required=True)
    image.add_argument("--seed", type=int, default=42)
    image.add_argument("--strength", type=float, default=1.0)
    image.add_argument("--output", default="outputs/generation.png")
    image.set_defaults(func=generate)
    compare = actions.add_parser("make-blind-set")
    compare.add_argument("--adapter", required=True)
    compare.add_argument("--output", default="outputs/blind-set")
    compare.add_argument("--seed", type=int, default=42)
    compare.add_argument("--strength", type=float, default=0.6)
    compare.set_defaults(func=blind_set)
    app = actions.add_parser("app")
    app.add_argument("--adapter", required=True)
    app.add_argument("--host", default="127.0.0.1")
    app.add_argument("--port", type=int, default=7860)
    app.set_defaults(func=run_app)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
