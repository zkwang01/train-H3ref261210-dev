"""Train a Ref2VA LoRA with a ViewNeXt or RICE camera branch and per-frame scene time."""
import argparse
from contextlib import nullcontext
import gc
import json
import math
import os
import random
import tempfile
import time
from pathlib import Path

import torch
from diffsynth.pipelines.minimax_h3_audio_video import MiniMaxH3Pipeline, ModelConfig

from ref2va4d.data import Ref2VA4DDataset
from ref2va4d.training import attach_trainable_layers, encode_sample, save_adapter, training_loss


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset", type=Path, help="Dataset directory containing metadata.json")
    p.add_argument("--dataset_format", choices=["metadata", "dl3dv"], default="metadata")
    p.add_argument("--samples_per_epoch", type=int, help="Number of DL3DV random draws per epoch")
    p.add_argument("--encoder_device", default="cuda", help="Device for the frozen video VAE")
    p.add_argument("--block_device", help="Second GPU for the middle half of DiT blocks during training")
    p.add_argument("--text_device", help="Optional separate GPU for the frozen text encoder")
    p.add_argument("--fixed_prompt_cache", type=Path,
                   help="Use cached task text embeddings; image and video references use the VAE only")
    p.add_argument("--stage", choices=["fit", "prepare", "train"], default="fit")
    p.add_argument("--cache_dir", type=Path, help="Persistent encoded dataset; required for separate stages")
    p.add_argument("--model_root", type=Path, help="MiniMax-H3 directory containing Ref2VA/ (local weights)")
    p.add_argument("--nf4_dir", type=Path, help="Directory with the official Ref2VA NF4 weights")
    p.add_argument("--output_path", type=Path, default=Path(__file__).resolve().parent / "outputs/ref2va-4d")
    p.add_argument("--viewnext_adapter", type=Path, help="Optional static ViewNeXt camera branch initialization")
    p.add_argument("--camera_encoding", choices=("viewnext", "rice"), default="viewnext",
                   help="Camera attention operator stored with the adapter")
    p.add_argument("--rice_dense_registers", action="store_true",
                   help="Give each source frame of a compressed latent one RICE register per spatial patch")
    p.add_argument("--rice_init_adapter", type=Path,
                   help="Warm-start RICE LoRA and shared projections from a trained ref2va4d ViewNeXt checkpoint")
    warp = p.add_mutually_exclusive_group()
    warp.add_argument("--pi3x_warp_reference", action="store_true",
                   help="Add a target-view point-cloud video rendered using the reference images and camera tracks")
    p.add_argument("--pi3x_repo", type=Path, help="Checkout of Pi3 containing the pi3 package")
    p.add_argument("--pi3x_weights", type=Path, help="Local Pi3X safetensors weights")
    warp.add_argument("--loopmap_warp_reference", action="store_true",
                      help="Render the point-cloud reference using LoopMap")
    p.add_argument("--loopmap_repo", type=Path)
    p.add_argument("--loopmap_weights", type=Path)
    p.add_argument("--max_image_refs", type=int, default=6, help="Maximum number of DL3DV image references")
    p.add_argument("--gradient_accumulation_steps", type=int, default=1)
    p.add_argument("--reference_dropout", type=float, default=0.,
                   help="Probability of target-only conditioning with a neutral prompt during online fitting")
    p.add_argument("--nonfinite_retries", type=int, default=0,
                   help="Retry an optimizer batch with new diffusion noise after a nonfinite loss or gradient")
    p.add_argument("--lora_rank", type=int, default=128)
    p.add_argument("--height", type=int, default=480)
    p.add_argument("--width", type=int, default=832)
    p.add_argument("--num_frames", type=int, default=39)
    p.add_argument("--ref_image_short_edge", type=int, default=768)
    p.add_argument("--ref_video_short_edge", type=int, default=480)
    p.add_argument("--ref_video_max_pixels", type=int, default=480 * 832)
    p.add_argument("--num_epochs", type=int, default=1)
    p.add_argument("--max_steps", type=int, help="Stop after this global update, keeping the usual scene order")
    p.add_argument("--benchmark_report_step", type=int,
                   help="At this global update, report peak per-rank GPU memory and continue training")
    p.add_argument("--dataset_repeat", type=int, default=1)
    p.add_argument("--learning_rate", type=float, default=1e-4)
    p.add_argument("--flow_shift", type=float, default=12.0, help="Video flow-matching training shift")
    p.add_argument("--audio_flow_shift", type=float, default=3.0, help="Audio flow-matching training shift")
    p.add_argument("--no_cpu_offload", action="store_true",
                   help="Keep checkpointed activations, Pi3X weights and online encoded tensors on GPU")
    p.add_argument("--fsdp", action="store_true", help="Shard the DiT across data-parallel workers")
    p.add_argument("--image_device", default="cpu", help="DL3DV JPEG decoding and resizing device")
    p.add_argument("--state_interval", type=int, default=0, help="Update resumable latest.pt every N updates")
    p.add_argument("--resume", action="store_true", help="Restore latest.pt in output_path")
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
    if args.samples_per_epoch is not None and args.samples_per_epoch < 1:
        p.error("--samples_per_epoch must be positive")
    if min(args.max_image_refs, args.gradient_accumulation_steps) < 1:
        p.error("Reference count and gradient accumulation must be positive")
    if not 0 <= args.reference_dropout <= 1 or args.nonfinite_retries < 0:
        p.error("Expected a reference dropout probability in [0, 1] and a nonnegative retry count")
    if args.reference_dropout and (args.fixed_prompt_cache is None or args.stage != "fit"
                                   or args.dataset_format != "dl3dv"):
        p.error("Reference dropout requires online DL3DV fitting with a fixed prompt cache")
    if args.max_steps is not None and args.max_steps < 1:
        p.error("--max_steps must be positive")
    if args.benchmark_report_step is not None and args.benchmark_report_step < 1:
        p.error("--benchmark_report_step must be positive")
    if (args.rice_dense_registers or args.rice_init_adapter) and args.camera_encoding != "rice":
        p.error("--rice_dense_registers and --rice_init_adapter require --camera_encoding rice")
    if args.rice_init_adapter and (args.viewnext_adapter or args.resume):
        p.error("Choose one source of initial weights: --rice_init_adapter, --viewnext_adapter, or --resume")
    if (args.pi3x_repo or args.pi3x_weights) and not args.pi3x_warp_reference:
        p.error("--pi3x_repo and --pi3x_weights require --pi3x_warp_reference")
    if args.loopmap_warp_reference != bool(args.loopmap_repo and args.loopmap_weights):
        p.error("LoopMap rendering requires --loopmap_warp_reference, --loopmap_repo and --loopmap_weights")
    if not args.loopmap_warp_reference and (args.loopmap_repo or args.loopmap_weights):
        p.error("LoopMap paths require --loopmap_warp_reference")
    if (args.fixed_prompt_cache is not None and args.dataset_format == "dl3dv"
            and not (args.pi3x_warp_reference or args.loopmap_warp_reference)):
        p.error("DL3DV fixed prompt layouts require a projected video reference")
    if args.fsdp and args.block_device:
        p.error("--fsdp manages DiT placement and requires --block_device to be omitted")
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
        configs = []
        required = ["video_vae"]
        if args.fixed_prompt_cache is None:
            processor = weight_config(args, "Ref2VA/processor/")
            text = weight_config(args, "Ref2VA/text_encoder/model*.safetensors", "minimax-h3-text-encoder-nf4.safetensors")
            if args.text_device is not None:
                text.computation_device = args.text_device
            configs.append(text)
            required.extend(["processor", "text_encoder"])
        configs.append(weight_config(args, "Ref2VA/video_vae/source/model.safetensors", "video_vae_nf4.safetensors"))
    else:
        configs = [weight_config(args, "Ref2VA/transformer/model*.safetensors", "minimax-h3-ref2va-nf4.safetensors")]
        required = ["dit"]
    device = args.encoder_device if stage == "prepare" else "cuda"
    if stage == "train" and args.fsdp and args.stage != "fit":
        configs[0].computation_device = "cpu"
    pipe = MiniMaxH3Pipeline.from_pretrained(torch_dtype=torch.bfloat16, device=device,
                                             model_configs=configs, processor_config=processor)
    for name in required:
        if getattr(pipe, name) is None:
            raise RuntimeError(f"DiffSynth could not identify {name} in the supplied Ref2VA weights.")
    pipe.requires_grad_(False)
    pipe.scheduler.set_timesteps(1000, training=True, shift=args.flow_shift)
    pipe.scheduler_audio.set_timesteps(1000, training=True, shift=args.audio_flow_shift)
    return pipe


def make_dataset(args):
    if args.dataset_format == "dl3dv":
        from ref2va4d.dl3dv import StaticDL3DVDataset
        return StaticDL3DVDataset(args.dataset, height=args.height, width=args.width,
                                  num_frames=args.num_frames, seed=args.seed,
                                  samples_per_epoch=args.samples_per_epoch, image_device=args.image_device,
                                  max_image_refs=args.max_image_refs)
    return Ref2VA4DDataset(args.dataset / "metadata.json", height=args.height,
                              width=args.width, num_frames=args.num_frames)


def warp_config(args):
    if args.loopmap_warp_reference:
        from ref2va4d.warp_reference import LOOPMAP_CONDITIONING

        return dict(mode=LOOPMAP_CONDITIONING, repo=str(args.loopmap_repo.resolve()),
                    checkpoint=str(args.loopmap_weights.resolve()))
    if not args.pi3x_warp_reference:
        return None
    from ref2va4d.pi3x_warp import DEFAULT_PI3X_CHECKPOINT, DEFAULT_PI3X_REPO
    from ref2va4d.warp_reference import PI3X_CONDITIONING
    return dict(mode=PI3X_CONDITIONING, repo=str(Path(args.pi3x_repo or DEFAULT_PI3X_REPO).resolve()),
                checkpoint=str(Path(args.pi3x_weights or DEFAULT_PI3X_CHECKPOINT).resolve()))


def build_warp_renderer(args, config):
    if config is None:
        return None
    from ref2va4d.warp_reference import LOOPMAP_CONDITIONING

    if config["mode"] == LOOPMAP_CONDITIONING:
        from ref2va4d.loopmap_warp import LoopMapWarpRenderer

        return LoopMapWarpRenderer(repo=config["repo"], checkpoint=config["checkpoint"], device=args.encoder_device)
    from ref2va4d.pi3x_warp import Pi3XWarpRenderer
    return Pi3XWarpRenderer(repo=config["repo"], checkpoint=config["checkpoint"], device=args.encoder_device)


def encode_draw(args, pipe, sample, draw, renderer=None, fixed_prompt=None, output_device="cpu"):
    source_count = len(sample["references"])
    warp_info = ""
    video_short_edge, max_video_pixels = args.ref_video_short_edge, args.ref_video_max_pixels
    drop_references = (args.reference_dropout > 0 and
                       random.Random(f"reference-dropout/{args.seed}/{draw}").random() < args.reference_dropout)
    if drop_references:
        geometry = sample["scene_geometry"]
        sample = dict(sample, references=[], scene_geometry=dict(
            geometry, references=[], normalization_references=geometry["references"]))
        source_count = 0
        warp_info = " reference_dropout=True"
    elif renderer is not None:
        from ref2va4d.warp_reference import add_warp_reference
        try:
            sample = add_warp_reference(sample, renderer)
        finally:
            if not args.no_cpu_offload:
                renderer.offload()
        stats = renderer.last_stats
        warp_info = (f" warp_frames={len(sample['references'][-1]['video'])} "
                     f"warp_coverage={stats['mean_coverage']:.3f} scale_source={stats['scale_source']}")
        if "loop_steps" in stats:
            warp_info += f" loopmap_steps={stats['loop_steps']}"
        video_short_edge, max_video_pixels = min(args.width, args.height), args.width * args.height
    print(f"Encoding draw={draw} scene={sample.get('scene', '')} refs={source_count} "
          f"frames={len(sample['video'])} canvas={sample['video'][0].size}{warp_info}", flush=True)
    return encode_sample(pipe, sample, seed=args.seed + draw, ref_image_short_edge=args.ref_image_short_edge,
                         ref_video_short_edge=video_short_edge, ref_video_max_pixels=max_video_pixels,
                         fixed_prompt=fixed_prompt, output_device=output_device)


def prepare(args, cache, fixed_prompt=None):
    dataset = make_dataset(args)
    # Publish a completed cache in one rename; a failed encode never becomes a training dataset.
    if cache.exists():
        raise FileExistsError(f"Use --stage train to use the existing cache, or choose a new cache path: {cache}")
    cache.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=cache.parent) as staging:
        working = Path(staging) / "items"
        working.mkdir()
        pipe = load_pipeline(args, "prepare")
        warp = warp_config(args)
        renderer = build_warp_renderer(args, warp)
        for i in range(len(dataset)):
            item = encode_draw(args, pipe, dataset[i], i, renderer, fixed_prompt)
            torch.save(item, working / f"{i:07d}.pt")
            print(f"Encoded {i+1}/{len(dataset)}", flush=True)
        manifest = dict(format="ref2va4d-v1", count=len(dataset), dataset=str(args.dataset.resolve()),
                        width=args.width, height=args.height, num_frames=args.num_frames)
        if warp is not None:
            manifest["warp_reference"] = warp
        if fixed_prompt is not None:
            manifest["fixed_prompt"] = fixed_prompt["identity"]
        (working / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        working.rename(cache)


def report_peak_gpu_memory(device, replicas, rank, step):
    peak = torch.tensor([torch.cuda.max_memory_allocated(device), torch.cuda.max_memory_reserved(device)],
                        dtype=torch.int64, device=device)
    if replicas > 1:
        torch.distributed.all_reduce(peak, op=torch.distributed.ReduceOp.MAX)
    if rank == 0:
        allocated, reserved = peak.tolist()
        print(f"completed_step={step} max_rank_peak_allocated_bytes={allocated} "
              f"max_rank_peak_reserved_bytes={reserved}", flush=True)


def train(args, cache, fixed_prompt=None):
    from ref2va4d.replicas import init_replicas, partition_steps, sync_gradients
    from ref2va4d.train_state import save_train_state, restore_train_state
    if args.fsdp:
        # The launcher exposes only this worker's physical GPU.
        torch.cuda.set_device(0)
        torch.cuda.init()
    rank, replicas = init_replicas()
    online = cache is None
    prompt_identity = fixed_prompt["identity"] if fixed_prompt is not None else None
    warp = warp_config(args)
    renderer = build_warp_renderer(args, warp) if online else None
    if online:
        dataset = make_dataset(args)
        if not args.fsdp:
            encoder = load_pipeline(args, "prepare")
        count = len(dataset)
    else:
        manifest = json.loads((cache / "manifest.json").read_text(encoding="utf-8"))
        if manifest["format"] != "ref2va4d-v1" or manifest["count"] < 1:
            raise ValueError("Invalid Ref2VA 4D cache manifest")
        if Path(manifest["dataset"]) != args.dataset.resolve():
            raise ValueError("The cache belongs to a different dataset directory")
        if manifest.get("warp_reference") != warp:
            raise ValueError("Cache warp conditioning differs from the requested training configuration")
        if manifest.get("fixed_prompt") != prompt_identity:
            raise ValueError("Encoded dataset and requested text conditioning differ")
        if warp is not None and (manifest["width"], manifest["height"], manifest["num_frames"]) != (
                args.width, args.height, args.num_frames):
            raise ValueError("Warp cache dimensions or target frame count differ from the requested training run")
        count = manifest["count"]
    pipe = load_pipeline(args, "train")
    options = dict(lora_rank=args.lora_rank, heads=8, head_dim=128, rank=128, time_dim=16)
    if args.camera_encoding == "rice":
        options.update(camera_encoding="rice", rice_dense_registers=args.rice_dense_registers, time_dim=28)
    attach_trainable_layers(pipe, **options)
    pipe.ref2va4d_reference_conditioning = warp["mode"] if warp is not None else None
    pipe.ref2va4d_fixed_prompt = prompt_identity
    if args.rice_init_adapter:
        from ref2va4d.training import initialize_rice_from_adapter
        initialize_rice_from_adapter(pipe, args.rice_init_adapter, options)
    if args.viewnext_adapter:
        from ref2va4d.adapter import load_viewnext_camera
        load_viewnext_camera(pipe.dit, args.viewnext_adapter)
    if args.fsdp:
        from ref2va4d.sharded import (shard_dit, clip_sharded_grad_norm_, save_sharded_adapter,
                                      save_sharded_train_state, restore_sharded_train_state)
        shard_dit(pipe.dit)
        if online:
            # Load the frozen encoders after distributing the backbone. Each GPU
            # can then encode and train on its own scene without CPU offloading.
            torch.cuda.empty_cache()
            encoder = load_pipeline(args, "prepare")
    if args.block_device:
        from accelerate.hooks import AlignDevicesHook, add_hook_to_module
        blocks = pipe.dit.blocks
        first, stop = len(blocks) // 4, 3 * len(blocks) // 4
        for i in range(first, stop + 1):
            device = args.block_device if i < stop else pipe.device
            add_hook_to_module(blocks[i], AlignDevicesHook(execution_device=device, place_submodules=True))
    pipe.dit.train()
    params = [p for p in pipe.dit.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.learning_rate, foreach=False)
    args.output_path.mkdir(parents=True, exist_ok=True)
    generator = torch.Generator().manual_seed(args.seed)
    identity = dict(dataset=str(args.dataset.resolve()), count=count, repeat=args.dataset_repeat,
                    seed=args.seed, replicas=replicas, height=args.height, width=args.width,
                    frames=args.num_frames, rank=args.lora_rank, lr=args.learning_rate,
                    model_root=str(args.model_root), flow_shift=args.flow_shift, audio_flow_shift=args.audio_flow_shift)
    if args.camera_encoding == "rice":
        identity.update(camera_encoding="rice", rice_dense_registers=args.rice_dense_registers)
    if args.gradient_accumulation_steps != 1:
        identity["gradient_accumulation_steps"] = args.gradient_accumulation_steps
    if args.reference_dropout:
        identity["reference_dropout"] = args.reference_dropout
    if args.max_image_refs != 6:
        identity["max_image_refs"] = args.max_image_refs
    if warp is not None:
        identity["warp_reference"] = warp
    if prompt_identity is not None:
        identity["fixed_prompt"] = prompt_identity
    state_path = args.output_path / "latest.pt"
    restore_state = restore_sharded_train_state if args.fsdp else restore_train_state
    write_state = save_sharded_train_state if args.fsdp else save_train_state
    write_adapter = save_sharded_adapter if args.fsdp else save_adapter
    step = restore_state(state_path, pipe, optimizer, identity) if args.resume else 0
    batch_size = replicas * args.gradient_accumulation_steps
    steps_per_epoch = math.ceil(count * args.dataset_repeat / batch_size)
    if args.max_steps is not None and args.num_epochs * steps_per_epoch < args.max_steps:
        raise ValueError("Increase --num_epochs to reach --max_steps")
    print(f"rank={rank}/{replicas} draws_per_epoch={count * args.dataset_repeat} "
          f"updates_per_epoch={steps_per_epoch} resume_step={step} global_batch_size={batch_size} "
          f"gradient_accumulation_steps={args.gradient_accumulation_steps} max_image_refs={args.max_image_refs} reference_dropout={args.reference_dropout}", flush=True)
    checkpoint_offload = online and (args.rice_dense_registers or warp is not None) and not args.no_cpu_offload
    encoded_device = pipe.device if args.no_cpu_offload else "cpu"
    if rank == 0:
        print(f"no_cpu_offload={args.no_cpu_offload} gradient_checkpointing=True "
              f"checkpoint_activation_cpu_offload={checkpoint_offload} "
              f"warp_cpu_offload={renderer is not None and not args.no_cpu_offload} "
              f"online_item_cpu_staging={online and not args.no_cpu_offload}", flush=True)
    if args.max_steps is not None or args.benchmark_report_step is not None:
        torch.cuda.reset_peak_memory_stats(pipe.device)
    for epoch in range(args.num_epochs):
        order = torch.randperm(count * args.dataset_repeat, generator=generator).tolist()
        for offset, start in enumerate(range(0, len(order), batch_size)):
            if args.max_steps is not None and step >= args.max_steps:
                break
            global_step = epoch * steps_per_epoch + offset + 1
            if global_step <= step:
                continue
            started = time.monotonic()
            batch = order[start:start + batch_size]
            active_count = len(batch)
            microsteps = math.ceil(active_count / replicas)
            for attempt in range(args.nonfinite_retries + 1):
                optimizer.zero_grad(set_to_none=True)
                loss_value = torch.zeros((), device=pipe.device)
                contributed = False
                failed_loss = False
                for microstep, (index, _, active) in enumerate(partition_steps(batch, rank, replicas)):
                    if args.fsdp and args.gradient_accumulation_steps > 1:
                        pipe.dit.set_requires_gradient_sync(microstep + 1 == microsteps)
                    draw = (global_step - 1) * batch_size + microstep * replicas + rank
                    if replicas > 1 or args.state_interval or args.resume or args.gradient_accumulation_steps > 1 or attempt:
                        torch.manual_seed(args.seed + draw + attempt * 1_000_003)
                    if not (active or args.fsdp):
                        continue
                    if online:
                        draw_epoch = epoch * args.dataset_repeat + index // count
                        if dataset.epoch != draw_epoch:
                            dataset.set_epoch(draw_epoch)
                        item = encode_draw(args, encoder, dataset[index % count], draw, renderer, fixed_prompt,
                                           output_device=encoded_device)
                    else:
                        item = torch.load(cache / f"{index % count:07d}.pt", map_location="cpu", weights_only=True)
                    anomaly_step = os.environ.get("REF2VA_ANOMALY_STEP")
                    debug = torch.autograd.detect_anomaly() if str(global_step) == anomaly_step else nullcontext()
                    with debug:
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            loss = training_loss(pipe, item, checkpoint_offload=checkpoint_offload)
                        del item
                        bad_loss = (~torch.isfinite(loss)).to(torch.int32)
                        if args.fsdp:
                            torch.distributed.all_reduce(bad_loss, op=torch.distributed.ReduceOp.MAX)
                        if (args.fsdp or replicas == 1) and bad_loss.item():
                            if args.fsdp and microsteps > 1:
                                raise FloatingPointError(f"Nonfinite loss at step {global_step}, microstep {microstep + 1}")
                            failed_loss = True
                            del loss
                            break
                        if args.fsdp:
                            # Reduce accumulated gradients once, after the final microbatch.
                            # Weight by the whole optimizer batch, including short final batches.
                            (loss * (replicas / active_count if active else 0.)).backward()
                        else:
                            (loss / active_count if replicas == 1 else loss).backward()
                    if active:
                        contributed = True
                        loss_value += loss.detach().float().reshape(())
                    del loss
                try:
                    if failed_loss:
                        raise FloatingPointError(f"Nonfinite loss at microstep {microstep + 1}")
                    if replicas > 1:
                        if not args.fsdp:
                            sync_gradients(params, active_count, contributed)
                        torch.distributed.all_reduce(loss_value)
                    loss_value /= active_count
                    grad_norm = (clip_sharded_grad_norm_(params, 1.0) if args.fsdp else
                                 torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=False))
                    if not torch.isfinite(grad_norm):
                        raise FloatingPointError("Nonfinite gradient norm")
                except FloatingPointError as exc:
                    if args.nonfinite_retries and not failed_loss:
                        names, grads = [], []
                        for name, parameter in pipe.dit.named_parameters():
                            if parameter.grad is not None:
                                names.append(name)
                                grads.append(parameter.grad.to_local() if args.fsdp else parameter.grad)
                        if grads:
                            norms = torch.stack(torch._foreach_norm(grads, 2.))
                            bad = (~torch.isfinite(norms)).nonzero().flatten().tolist()
                            del grads, norms
                            if bad:
                                print(f"nonfinite_gradients step={global_step} rank={rank} count={len(bad)} "
                                      f"parameters={[names[i] for i in bad[:12]]}", flush=True)
                    if attempt == args.nonfinite_retries:
                        raise FloatingPointError(f"Step {global_step} failed on attempt {attempt + 1}: {exc}") from exc
                    if rank == 0:
                        print(f"retry_step={global_step} attempt={attempt + 1} reason={exc}", flush=True)
                else:
                    break
            optimizer.step()
            step = global_step
            if rank == 0:
                for device in {p.device for p in params}:
                    torch.cuda.synchronize(device)
                print(f"epoch={epoch+1} step={step} samples={active_count} loss={loss_value.item():.5f} "
                      f"grad_norm={grad_norm.item():.5f} seconds={time.monotonic()-started:.2f}", flush=True)
            if step == args.benchmark_report_step:
                report_peak_gpu_memory(pipe.device, replicas, rank, step)
            if rank == 0 or args.fsdp:
                epoch_end = offset + 1 == steps_per_epoch
                final_step = step == args.max_steps
                if (args.save_steps and step % args.save_steps == 0) or (final_step and not epoch_end):
                    write_adapter(pipe, args.output_path / f"step-{step}.safetensors", options)
                if epoch_end:
                    write_adapter(pipe, args.output_path / f"epoch-{epoch+1}.safetensors", options)
                if args.state_interval and (step % args.state_interval == 0 or epoch_end or final_step):
                    write_state(state_path, pipe, optimizer, step, identity)
        if args.max_steps is not None and step >= args.max_steps:
            break
    if args.max_steps is not None and step != args.benchmark_report_step:
        report_peak_gpu_memory(pipe.device, replicas, rank, step)
    if replicas > 1:
        torch.distributed.barrier()
        torch.distributed.destroy_process_group()



def main():
    args = parse_args()
    fixed_prompt = None
    if args.fixed_prompt_cache is not None:
        from ref2va4d.fixed_prompt import load_fixed_prompt
        fixed_prompt = load_fixed_prompt(args.fixed_prompt_cache)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; run the training launcher on a GPU worker.")
    torch.manual_seed(args.seed)
    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    if args.dataset_format == "dl3dv" and args.stage == "fit":
        if args.cache_dir is not None:
            raise ValueError("DL3DV fit samples online; use separate prepare/train stages for a fixed cache")
        train(args, None, fixed_prompt)
        return
    with tempfile.TemporaryDirectory(dir=args.output_path.parent) as tmp:
        cache = args.cache_dir or (Path(tmp) / "encoded")
        if args.stage in ("fit", "prepare"):
            prepare(args, cache, fixed_prompt)
        if args.stage in ("fit", "train"):
            gc.collect()
            torch.cuda.empty_cache()
            train(args, cache, fixed_prompt)


if __name__ == "__main__":
    main()
