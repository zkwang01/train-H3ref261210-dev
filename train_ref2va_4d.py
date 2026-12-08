"""Train a Ref2VA LoRA and ViewNeXt camera branch with per-frame scene time."""
import argparse
import gc
import json
import math
import os
import tempfile
from pathlib import Path

import torch
from diffsynth.pipelines.minimax_h3_audio_video import MiniMaxH3Pipeline, ModelConfig

from ref2va4d.data import Ref2VA4DDataset
from ref2va4d.training import attach_trainable_layers, encode_sample, save_adapter, training_loss


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset", type=Path, help="Dataset directory containing metadata.json")
    p.add_argument("--stage", choices=["fit", "prepare", "train"], default="fit")
    p.add_argument("--cache_dir", type=Path, help="Persistent encoded dataset; required for separate stages")
    p.add_argument("--model_root", type=Path, help="MiniMax-H3 directory containing Ref2VA/ (local weights)")
    p.add_argument("--nf4_dir", type=Path, help="Directory with the official Ref2VA NF4 weights")
    p.add_argument("--output_path", type=Path, default=Path(__file__).resolve().parent / "outputs/ref2va-4d")
    p.add_argument("--viewnext_adapter", type=Path, help="Optional static ViewNeXt camera branch initialization")
    p.add_argument("--lora_rank", type=int, default=128)
    p.add_argument("--height", type=int, default=480)
    p.add_argument("--width", type=int, default=832)
    p.add_argument("--num_frames", type=int, default=39)
    p.add_argument("--ref_image_short_edge", type=int, default=768)
    p.add_argument("--ref_video_short_edge", type=int, default=480)
    p.add_argument("--ref_video_max_pixels", type=int, default=480 * 832)
    p.add_argument("--num_epochs", type=int, default=1)
    p.add_argument("--dataset_repeat", type=int, default=1)
    p.add_argument("--learning_rate", type=float, default=1e-4)
    p.add_argument("--flow_shift", type=float, default=12.0, help="Video flow-matching training shift")
    p.add_argument("--audio_flow_shift", type=float, default=3.0, help="Audio flow-matching training shift")
    p.add_argument("--save_steps", type=int, default=0, help="Also save adapter weights every N optimizer steps")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    if not all(math.isfinite(s) and s > 0 for s in (args.flow_shift, args.audio_flow_shift)):
        p.error("flow shifts must be finite positive numbers")
    if args.stage != "fit" and args.cache_dir is None:
        p.error("--cache_dir is required for separate prepare/train stages")
    if min(args.lora_rank, args.num_epochs, args.dataset_repeat, args.ref_image_short_edge,
           args.ref_video_short_edge, args.ref_video_max_pixels) <= 0 or args.learning_rate <= 0 or args.save_steps < 0:
        p.error("Invalid rank, training length, learning rate, save interval or reference resolution")
    return args


def weight_config(args, pattern, nf4_file=None):
    if args.nf4_dir is not None and nf4_file:
        path = args.nf4_dir / nf4_file
        if not path.is_file():
            raise FileNotFoundError(path)
        return ModelConfig(path=str(path))
    if args.model_root is None:
        return ModelConfig(model_id="MiniMax/MiniMax-H3", origin_file_pattern=pattern)
    paths = sorted(args.model_root.glob(pattern))
    if not paths:
        raise FileNotFoundError(f"Missing {args.model_root}/{pattern}")
    return ModelConfig(path=str(paths[0]) if len(paths) == 1 else [str(path) for path in paths])


def load_pipeline(args, stage):
    if args.nf4_dir is not None:
        # The inference-only ViewNeXt release omits some optional DiffSynth quantization backends.
        from diffsynth.core.quant import backends
        upstream = os.environ.get("DIFFSYNTH_DIR")
        if upstream:
            backends.__path__.append(str(Path(upstream) / "diffsynth/core/quant/backends"))
        try:
            from diffsynth.core.quant.backends.bitsandbytes import BitsAndBytesQuantBackend
        except ImportError as exc:
            raise ImportError("NF4 needs bitsandbytes and the full DiffSynth quant backend. "
                              "Set DIFFSYNTH_DIR to a DiffSynth-Studio checkout or use BF16.") from exc
    processor = None
    if stage == "prepare":
        processor = weight_config(args, "Ref2VA/processor/")
        configs = [
            weight_config(args, "Ref2VA/text_encoder/model*.safetensors", "minimax-h3-text-encoder-nf4.safetensors"),
            weight_config(args, "Ref2VA/video_vae/source/model.safetensors", "video_vae_nf4.safetensors"),
        ]
    else:
        configs = [weight_config(args, "Ref2VA/transformer/model*.safetensors", "minimax-h3-ref2va-nf4.safetensors")]
    pipe = MiniMaxH3Pipeline.from_pretrained(torch_dtype=torch.bfloat16, device="cuda",
                                             model_configs=configs, processor_config=processor)
    required = ("processor", "text_encoder", "video_vae") if stage == "prepare" else ("dit",)
    for name in required:
        if getattr(pipe, name) is None:
            raise RuntimeError(f"DiffSynth could not identify {name} in the supplied Ref2VA weights.")
    pipe.requires_grad_(False)
    pipe.scheduler.set_timesteps(1000, training=True, shift=args.flow_shift)
    pipe.scheduler_audio.set_timesteps(1000, training=True, shift=args.audio_flow_shift)
    return pipe


def prepare(args, cache):
    dataset = Ref2VA4DDataset(args.dataset / "metadata.json", height=args.height,
                              width=args.width, num_frames=args.num_frames)
    # Publish a completed cache in one rename; a failed encode never becomes a training dataset.
    if cache.exists():
        raise FileExistsError(f"Use --stage train to use the existing cache, or choose a new cache path: {cache}")
    cache.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=cache.parent) as staging:
        working = Path(staging) / "items"
        working.mkdir()
        pipe = load_pipeline(args, "prepare")
        for i, sample in enumerate(dataset):
            item = encode_sample(pipe, sample, seed=args.seed + i, ref_image_short_edge=args.ref_image_short_edge,
                                 ref_video_short_edge=args.ref_video_short_edge,
                                 ref_video_max_pixels=args.ref_video_max_pixels)
            torch.save(item, working / f"{i:07d}.pt")
            print(f"Encoded {i+1}/{len(dataset)}", flush=True)
        manifest = dict(format="ref2va4d-v1", count=len(dataset), dataset=str(args.dataset.resolve()),
                        width=args.width, height=args.height, num_frames=args.num_frames)
        (working / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        working.rename(cache)


def train(args, cache):
    manifest = json.loads((cache / "manifest.json").read_text(encoding="utf-8"))
    if manifest["format"] != "ref2va4d-v1" or manifest["count"] < 1:
        raise ValueError("Invalid Ref2VA 4D cache manifest")
    if Path(manifest["dataset"]) != args.dataset.resolve():
        raise ValueError("The cache belongs to a different dataset directory")
    pipe = load_pipeline(args, "train")
    options = dict(lora_rank=args.lora_rank, heads=8, head_dim=128, rank=128, time_dim=16)
    attach_trainable_layers(pipe, **options)
    if args.viewnext_adapter:
        from ref2va4d.adapter import load_viewnext_camera
        load_viewnext_camera(pipe.dit, args.viewnext_adapter)
    pipe.dit.train()
    params = [p for p in pipe.dit.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.learning_rate, foreach=False)
    args.output_path.mkdir(parents=True, exist_ok=True)
    generator = torch.Generator().manual_seed(args.seed)
    count = manifest["count"]
    step = 0
    for epoch in range(args.num_epochs):
        for index in torch.randperm(count * args.dataset_repeat, generator=generator).tolist():
            item = torch.load(cache / f"{index % count:07d}.pt", map_location="cpu", weights_only=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = training_loss(pipe, item)
            if not torch.isfinite(loss).all():
                raise FloatingPointError(f"Nonfinite loss at step {step+1}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            optimizer.step()
            step += 1
            print(f"epoch={epoch+1} step={step} loss={loss.item():.5f}", flush=True)
            if args.save_steps and step % args.save_steps == 0:
                save_adapter(pipe, args.output_path / f"step-{step}.safetensors", options)
        save_adapter(pipe, args.output_path / f"epoch-{epoch+1}.safetensors", options)


def main():
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; run the training launcher on a GPU worker.")
    torch.manual_seed(args.seed)
    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output_path.parent) as tmp:
        cache = args.cache_dir or (Path(tmp) / "encoded")
        if args.stage in ("fit", "prepare"):
            prepare(args, cache)
        if args.stage in ("fit", "train"):
            gc.collect()
            torch.cuda.empty_cache()
            train(args, cache)


if __name__ == "__main__":
    main()
