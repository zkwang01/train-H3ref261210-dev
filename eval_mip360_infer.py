"""Generate the frozen six-reference Mip360 trajectories with a trained Ref2VA adapter."""
import argparse
import ctypes
from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
import tempfile
import subprocess
import sys
import uuid

import torch
from tqdm import tqdm
from PIL import Image

GIB = 1024**3


class GpuUnavailable(RuntimeError):
    """Selected GPU cannot currently be used exclusively by this worker."""


def cuda_uuid(device):
    # CUDA ordinals obey CUDA_VISIBLE_DEVICES and may differ from nvidia-smi indices.
    # The driver queries below need no context or GPU allocations.
    try:
        lib = ctypes.CDLL("libcuda.so.1")
    except OSError as exc:
        raise GpuUnavailable(f"CUDA driver unavailable: {exc}") from exc
    handle = ctypes.c_int()
    raw = (ctypes.c_ubyte * 16)()
    if (device.type != "cuda" or lib.cuInit(0) or
            lib.cuDeviceGet(ctypes.byref(handle), device.index or 0) or
            lib.cuDeviceGetUuid_v2(ctypes.byref(raw), handle)):
        raise GpuUnavailable(f"{device} is unavailable")
    return "GPU-" + str(uuid.UUID(bytes=bytes(raw)))


def model_weight_bytes(root, checkpoint, *, online_text=True):
    """Count loaded parameters from safetensors headers without reading weight payloads."""
    def count(files, element_size, keep=lambda key: True):
        if not files:
            raise FileNotFoundError(f"Missing weight files under {root}")
        total = 0
        for path in files:
            with path.open("rb") as stream:
                header_size = int.from_bytes(stream.read(8), "little")
                header = json.loads(stream.read(header_size))
            total += sum(math.prod(entry["shape"]) * element_size for key, entry in header.items()
                         if key != "__metadata__" and keep(key))
        return total

    def retained_text(key):
        # ViewNeXt's MiniMaxH3TextEncoderStateDictConverter keeps the first 50 Qwen layers.
        if key == "lm_head.weight" or key.startswith("model.language_model.norm."):
            return False
        prefix = "model.language_model.layers."
        return not key.startswith(prefix) or int(key[len(prefix):].split(".", 1)[0]) < 50

    return {
        "dit": count(list((root / "transformer").glob("model*.safetensors")), 2),
        "text_encoder": count(list((root / "text_encoder").glob("model*.safetensors")), 2, retained_text) if online_text else 0,
        "video_vae": count([root / "video_vae/source/model.safetensors"], 2, lambda key: key != "decoder.mask_token"),
        "adapter": count([checkpoint], 4),  # trained layers retain FP32 parameters
    }


class GpuGuard:
    def __init__(self, reservation):
        self.ids = {device: cuda_uuid(device) for device in reservation}
        self.pid = os.getpid()
        for device, size in reservation.items():
            self.check(device, size + 4 * GIB, "initial check")
        for device, size in reservation.items():
            self.check(device, size + 4 * GIB, "reserve model weights")
            try:
                # Delete the tensor immediately so weight allocations can reuse its segment.
                chunk = torch.empty(size, dtype=torch.uint8, device=device)
                del chunk
            except torch.OutOfMemoryError as exc:
                raise GpuUnavailable(f"Model reservation failed for {device}: {exc}") from exc
            cached = torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)
            if cached < size:
                raise GpuUnavailable(f"Allocator did not retain the requested cache on {device}")
            print(f"Worker {self.pid} reserved {size/GIB:.2f} GiB for model weights "
                  f"on {device} ({self.ids[device]})", flush=True)
        for device in reservation:
            self.check(device, 0, "CUDA registration")

    def query(self, device, option):
        try:
            return subprocess.check_output(
                ["nvidia-smi", "-i", self.ids[device], option, "--format=csv,noheader,nounits"],
                text=True, stderr=subprocess.STDOUT, timeout=10,
            ).strip()
        except (OSError, subprocess.SubprocessError) as exc:
            raise GpuUnavailable(f"Cannot verify {device}: {exc}") from exc

    def check(self, device, required, stage):
        rows = self.query(device, "--query-compute-apps=pid").splitlines()
        others = [row.strip() for row in rows if row.strip() != str(self.pid)]
        if others:
            raise GpuUnavailable(f"{stage}: {device} ({self.ids[device]}) has other compute PIDs {others}")
        if required:
            value = self.query(device, "--query-gpu=memory.free")
            if not value.isdecimal():
                raise GpuUnavailable(f"{stage}: cannot verify free memory on {device}: {value}")
            cached = torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)
            free = int(value) * 1024**2 + cached
            if free < required:
                raise GpuUnavailable(f"{stage}: {device} has {free/GIB:.1f} GiB free, needs {required/GIB:.1f} GiB")


def install_single_gpu_residency(pipe, device, guard):
    """Honor H3's unit-level model requests with exactly one model resident."""
    models = {name: getattr(pipe, name) for name in ("video_vae", "text_encoder", "dit")
              if getattr(pipe, name) is not None}
    current = None

    def activate(names):
        nonlocal current
        requested = [name for name in names if name in models]
        if len(requested) > 1:
            raise RuntimeError(f"Single-GPU stage requested multiple models: {requested}")
        next_name = requested[0] if requested else None
        if next_name == current:
            return
        if current is not None:
            models[current].to("cpu")
            current = None
        if next_name is not None:
            model = models[next_name]
            size = sum(t.numel() * t.element_size() for t in (*model.parameters(), *model.buffers()))
            guard.check(device, size + 4 * GIB, f"load {next_name}")
            model.to(device)
            current = next_name
            print(f"Single GPU: {next_name} on {device}", flush=True)

    pipe.load_models_to_device = activate


def load_pipeline(model_root, checkpoint, dit_device, encoder_device, guard, sizes, single_gpu=False, fixed_prompt=None):
    from diffsynth.pipelines.minimax_h3_audio_video import MiniMaxH3Pipeline, ModelConfig
    from ref2va4d.training import load_adapter

    class CheckedModelConfig(ModelConfig):
        def download_if_necessary(self):
            if self.computation_device.type == "cuda":
                files = self.path if isinstance(self.path, list) else [self.path]
                guard.check(self.computation_device, self.resident_size + 4 * GIB, f"load {Path(files[0]).parent.name}")
            return super().download_if_necessary()

    root = model_root / "Ref2VA"
    initial_dit = torch.device("cpu") if single_gpu else dit_device
    initial_encoder = torch.device("cpu") if single_gpu else encoder_device

    def config(pattern, device, component):
        paths = sorted(map(str, root.glob(pattern)))
        if not paths:
            raise FileNotFoundError(root / pattern)
        cfg = CheckedModelConfig(path=paths if len(paths) > 1 else paths[0], computation_device=device)
        cfg.resident_size = sizes[component]
        return cfg

    components = [("transformer/model*.safetensors", initial_dit, "dit"),
                  ("video_vae/source/model.safetensors", initial_encoder, "video_vae")]
    if fixed_prompt is None:
        components.insert(1, ("text_encoder/model*.safetensors", initial_encoder, "text_encoder"))
    pipe = MiniMaxH3Pipeline.from_pretrained(
        torch_dtype=torch.bfloat16, device=str(encoder_device),
        model_configs=[config(pattern, device, name) for pattern, device, name in components],
        processor_config=ModelConfig(path=str(root / "processor")) if fixed_prompt is None else None,
    )
    for _, expected, name in components:
        model = getattr(pipe, name)
        if model is None or next(model.parameters()).device != expected:
            raise RuntimeError(f"{name} did not load on {expected}")
    # The v2 metric protocol rounds normalized video RGB to nearest uint8.
    def quantize_video(frames, min_value, max_value):
        if frames.ndim != 5 or frames.shape[:2] != (1, 3) or (min_value, max_value) != (0, 1):
            raise ValueError(f"Unexpected decoded video shape or range: {frames.shape}")
        return [
            Image.fromarray((frame.float().clamp(0, 1) * 255 + 0.5).floor()
                            .to(torch.uint8).permute(1, 2, 0).contiguous().cpu().numpy())
            for frame in frames[0].unbind(1)
        ]
    pipe.vae_output_to_video = quantize_video
    if not single_gpu:
        guard.check(dit_device, sizes["adapter"] + 4 * GIB, "load trained adapter")
    load_adapter(pipe, checkpoint)
    pipe.fixed_prompt_bundle = fixed_prompt
    pipe.requires_grad_(False)
    pipe.eval()
    pipe.denoiser_device = dit_device
    pipe.gpu_guard = guard
    if single_gpu:
        install_single_gpu_residency(pipe, dit_device, guard)
    return pipe


@contextmanager
def on_dit_device(pipe, device):
    """Run the conditioned denoiser on its GPU; retain the native scheduler and VAEs on the encoder GPU."""
    native = pipe.model_fn
    packed_cache = {}
    constants = {}

    def denoise(*, packed, **inputs):
        # Preserve the packing identity over steps; camera_controls reuses its geometry by identity.
        key = id(packed)
        if key not in packed_cache:
            packed_cache[key] = (packed, {k: v.to(device) if torch.is_tensor(v) else v for k, v in packed.items()})
        for name in ("prompt_embeds", "ref_visual_anchor"):
            source = inputs.get(name)
            if source is not None:
                if id(source) not in constants:
                    constants[id(source)] = (source, source.to(device))
                inputs[name] = constants[id(source)][1]
        for name in ("video_latents", "audio_latents", "timestep_video", "timestep_audio"):
            inputs[name] = inputs[name].to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            prediction = native(packed=packed_cache[key][1], **inputs)
        return tuple(x.to(pipe.device) for x in prediction)

    pipe.model_fn = denoise
    try:
        yield
    finally:
        pipe.model_fn = native


def prepare_reference_cfg(pipe, shared, positive, tracks):
    """Keep all reference media in the positive branch and pack a target-only negative."""
    from diffsynth.pipelines.minimax_h3_audio_video import (
        MiniMaxH3Unit_PackedSequenceBuilder, MiniMaxH3Unit_PromptEmbedder,
    )
    # " " is one neutral token in H3. An empty string tokenizes to zero rows.
    bundle = getattr(pipe, "fixed_prompt_bundle", None)
    if bundle is None:
        negative = MiniMaxH3Unit_PromptEmbedder().process(pipe, prompt=" ", ref_blocks=[])
    else:
        from ref2va4d.fixed_prompt import fixed_prompt_tensors
        negative = fixed_prompt_tensors(bundle, [], negative=True, device=pipe.device)
    negative.update(MiniMaxH3Unit_PackedSequenceBuilder().process(
        pipe, negative["prompt_embeds"], shared["video_latents"], shared["audio_latents"],
        text_token_tags=negative["text_token_tags"], ref_blocks=[]))
    negative["ref_blocks"] = []
    negative["scene_geometry"] = dict(tracks, normalization_references=tracks["references"], references=[])
    for key in ("references", "ref_blocks", "ref_visual_anchor", "ref_audio_anchor"):
        positive[key] = shared.pop(key)
    video = shared["video_latents"]
    target_rows = video.shape[2] * (video.shape[3] // 2) * (video.shape[4] // 2)
    num_null_rows = negative["packed"]["img_pos"].numel()
    null_text = negative["text_token_tags"]
    if (num_null_rows != target_rows or null_text.numel() != 1 or int(null_text.item()) != 1
            or positive["packed"]["img_pos"].numel() - num_null_rows != positive["ref_visual_anchor"].shape[0]):
        raise ValueError("Unexpected target-only reference CFG packing")
    print(f"Reference CFG: positive reference blocks={len(positive['ref_blocks'])}, "
          f"visual anchor rows={positive['ref_visual_anchor'].shape[0]}; "
          f"negative images=0, visual anchor rows=0, text tokens=1, target rows={target_rows}", flush=True)
    return negative


def decode_trajectory(pipe, references, seed, steps, canvas_wh, *, cfg_scale=1.0, tracks=None):
    """Native image-conditioned joint denoising followed by video-only decoding."""
    from diffsynth.pipelines.minimax_h3_audio_video import MiniMaxH3Unit_PromptEmbedder
    from ref2va4d.fixed_prompt import fixed_prompt_tensors
    pipe.scheduler.set_timesteps(steps, shift=12.0)
    pipe.scheduler_audio.set_timesteps(steps, shift=3.0)
    width, height = canvas_wh
    short_edge = min(canvas_wh)
    shared = dict(height=height, width=width, num_frames=len(tracks["target"]["scene_time"]) if tracks is not None else 124, references=references, ref_image_short_edge=short_edge,
                  ref_video_short_edge=short_edge, ref_video_max_pixels=width * height, seed=seed, rand_device="cpu",
                  tiled=True, tile_size=256, tile_overlap=64, cfg_scale=1.0,
                  imgvid_cond_noise_aug=pipe.imgvid_cond_noise_aug, audio_cond_noise_aug=pipe.audio_cond_noise_aug)
    positive, negative = {"prompt": " "}, {"negative_prompt": " "}
    bundle = getattr(pipe, "fixed_prompt_bundle", None)
    for unit in pipe.units:
        if bundle is not None and isinstance(unit, MiniMaxH3Unit_PromptEmbedder):
            layout_frames = shared["num_frames"] if getattr(pipe, "ablate_warp_video", False) else None
            positive.update(fixed_prompt_tensors(bundle, references, device=pipe.device,
                                                 image_only_layout_frames=layout_frames))
            continue
        shared, positive, negative = pipe.unit_runner(unit, pipe, shared, positive, negative)
    if (shared["width"], shared["height"]) != canvas_wh:
        raise RuntimeError("Ref2VA preprocessing changed the evaluation canvas")
    for ref, block in zip(references, shared["ref_blocks"], strict=True):
        if ref["type"] != block["kind"]:
            raise RuntimeError("Ref2VA changed the reference order")
        if ref["type"] == "image":
            media = [block["prepared_image"]]
        else:
            media = block["prepared_frames"]
            if len(media) != len(ref["video"]):
                raise RuntimeError("Ref2VA truncated the warp video")
        if any(image.size != canvas_wh for image in media):
            raise RuntimeError("Ref2VA preprocessing changed the reference canvas")
    if cfg_scale != 1.0:
        negative = prepare_reference_cfg(pipe, shared, positive, tracks)
    models = {name: getattr(pipe, name) for name in pipe.in_iteration_models}
    pipe.load_models_to_device(pipe.in_iteration_models)
    for index, video_time in enumerate(tqdm(pipe.scheduler.timesteps, desc="Ref2VA")):
        if index % 5 == 0:
            for device in pipe.gpu_guard.ids:
                pipe.gpu_guard.check(device, 0, f"denoising step {index+1}")
        audio_time = pipe.scheduler_audio.timesteps[index]
        times = dict(timestep_video=video_time.reshape(1).to(pipe.device, torch.float32),
                     timestep_audio=audio_time.reshape(1).to(pipe.device, torch.float32))
        video_pred, audio_pred = pipe.cfg_guided_model_fn(
            pipe.model_fn, cfg_scale, shared, positive, negative, **models, **times)
        shared["video_latents"] = pipe.step(pipe.scheduler, shared["video_latents"], index, video_pred)
        shared["audio_latents"] = pipe.step(pipe.scheduler_audio, shared["audio_latents"], index, audio_pred)
    pipe.gpu_guard.check(torch.device(pipe.device), 0, "video decoding")
    pipe.load_models_to_device(["video_vae"])
    decoded = pipe.video_vae.decode_video(shared["video_latents"], dtype=pipe.torch_dtype,
                                          tiled=True, tile_size=256, tile_overlap=64)
    return pipe.vae_output_to_video(decoded, min_value=0, max_value=1)


def generate(pipe, sample, seed, steps, canvas_wh, *, cfg_scale=1.0):
    from ref2va4d.adapter import camera_controls
    for device in pipe.gpu_guard.ids:
        pipe.gpu_guard.check(device, 0, "scene preparation")
    refs, tracks = sample["references"], sample["scene_geometry"]
    frame_count = len(tracks["target"]["scene_time"])
    if frame_count < 5 or frame_count % 17 != 5:
        raise ValueError("Ref2VA needs a 17n+5 frame camera trajectory")
    if len(refs) not in (6, 7) or any(
            ref["type"] != "image" or ref["image"].size != canvas_wh for ref in refs[:6]):
        raise ValueError(f"Mip360 requires six {canvas_wh} reference images followed by an optional warp")
    if len(tracks["references"]) != len(refs):
        raise ValueError("Each visual reference must have a matching camera track")
    if len(refs) == 7:
        if (refs[-1]["type"] != "video" or len(refs[-1]["video"]) != frame_count
                or any(frame.size != canvas_wh for frame in refs[-1]["video"])):
            raise ValueError("Expected one rendered target view per target camera")
        warp_track = tracks["references"][-1]
        if any(not torch.equal(warp_track[key], tracks["target"][key]) for key in ("K", "c2w", "scene_time")):
            raise ValueError("Warp frames must use the same intrinsics, poses, and times as the targets")
    for track in [*tracks["references"], tracks["target"]]:
        if tuple(track["size"]) != canvas_wh[::-1] or any(t != 0 for t in track["scene_time"]):
            raise ValueError(f"Expected static, time-zero camera tracks on the {canvas_wh} canvas")
    with torch.inference_mode(), on_dit_device(pipe, pipe.denoiser_device), camera_controls(pipe, tracks):
        frames = decode_trajectory(pipe, refs, seed, steps, canvas_wh, cfg_scale=cfg_scale, tracks=tracks)
    if len(frames) != frame_count or any(im.size != canvas_wh for im in frames):
        raise RuntimeError("Decoded frames differ from the frozen trajectory or resolution")
    return frames


def write_trajectory(path, frames):
    import av
    with av.open(str(path), "w") as container:
        stream = container.add_stream("libx264", rate=24)
        stream.width, stream.height = frames[0].size
        stream.pix_fmt = "yuv420p"
        stream.options = {"crf": "17"}
        for image in frames:
            for packet in stream.encode(av.VideoFrame.from_image(image)):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


def scene_manifest(name, sample, settings):
    targets = [dict(t, prediction=f"target_{t['frame_index']:03d}.png") for t in sample["targets"]]
    return json.loads(json.dumps(dict(scene=name, settings=settings, targets=targets), default=str))


def outputs_complete(destination, manifest, save_video):
    record = destination / "predictions.json"
    if not record.exists():
        return False
    if json.loads(record.read_text()) != manifest:
        raise ValueError(f"Different evaluation already saved in {destination}")
    files = [t["prediction"] for t in manifest["targets"]]
    if save_video:
        files.append("trajectory.mp4")
    if "pi3x_warp" in manifest["settings"]:
        files.extend(["warp.mp4", "warp_stats.json"])
    return all((destination / name).is_file() for name in files)


def load_mip360_prefix(name, canvas_wh, frames, *, camera_only=False):
    from eval_mip360_data import load_scene

    sample = load_scene(name, direct_resize_wh=canvas_wh, target_camera_only=camera_only)
    geometry = sample["scene_geometry"]
    target = geometry["target"]
    if frames == len(target["scene_time"]):
        return sample
    if not 0 < frames < len(target["scene_time"]):
        raise ValueError(f"Invalid Mip360 trajectory prefix length: {frames}")
    cropped = dict(target)
    for field in ("c2w", "K", "scene_time"):
        cropped[field] = target[field][:frames]
    return dict(sample, scene_geometry=dict(geometry, target=cropped),
                targets=[row for row in sample["targets"] if row["frame_index"] < frames])


def infer_scene(pipe, name, output_dir, settings, *, save_video=False, sample=None):
    canvas_wh = (settings["width"], settings["height"])
    if sample is None:
        if "pi3x_warp" in settings:
            raise ValueError("Pi3X inference requires a prepared sample with its rendered video")
        direct = canvas_wh if settings.get("preprocessing") == "direct_resize_no_crop" else None
        sample = load_mip360_prefix(name, direct, settings["frames"],
                                    camera_only=direct is not None and settings["frames"] < 124)
    destination = output_dir / name
    manifest = scene_manifest(name, sample, settings)
    targets = manifest["targets"]
    record = destination / "predictions.json"
    if outputs_complete(destination, manifest, save_video):
        print(f"{name}: already complete", flush=True)
        return
    video_name = "trajectory.mp4"
    frames = generate(pipe, sample, settings["seed"], settings["steps"], canvas_wh, cfg_scale=settings["cfg"])
    destination.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination) as tmp:
        tmp = Path(tmp)
        for target in targets:
            filename = target["prediction"]
            frames[target["frame_index"]].convert("RGB").save(tmp / filename, format="PNG")
            os.replace(tmp / filename, destination / filename)
        if "pi3x_warp" in settings:
            write_trajectory(tmp / "warp.mp4", sample["references"][-1]["video"])
            os.replace(tmp / "warp.mp4", destination / "warp.mp4")
            (tmp / "warp_stats.json").write_text(json.dumps(sample["pi3x_warp_stats"], indent=2) + "\n")
            os.replace(tmp / "warp_stats.json", destination / "warp_stats.json")
        if save_video:
            write_trajectory(tmp / video_name, frames)
            os.replace(tmp / video_name, destination / video_name)
        (tmp / record.name).write_text(json.dumps(manifest, indent=2) + "\n")
        os.replace(tmp / record.name, record)
    print(f"{name}: {len(targets)} held-out frames saved to {destination}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-root", type=Path, default=Path("/data2/wzk/worldmodel/worldgen/weights/MiniMax-H3"))
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--scenes", nargs="+", required=True)
    ap.add_argument("--direct-resize-640x352", action="store_true",
                    help="Resize the complete source images to 640x352 and generate at that resolution")
    ap.add_argument("--single-gpu", action="store_true",
                    help="Run H3 stages in sequence on the denoiser GPU, parking inactive weights on CPU")
    ap.add_argument("--dit-device", default="cuda:0")
    ap.add_argument("--encoder-device", default="cuda:1")
    ap.add_argument("--reference-cfg", type=float, default=1.0,
                    help="Guide against a blank-text branch without reference VAE or vision tokens")
    ap.add_argument("--save-video", action="store_true", help="Also save the complete 24 fps trajectory")
    ap.add_argument("--pi3x-warp-reference", action="store_true",
                    help="Append Pi3X's 124 target-view renders to the six reference images; evaluate at 640x352")
    ap.add_argument("--pi3x-alignment", choices=("calibrated_depth", "sim3_centers", "sim3_oriented"),
                    default="calibrated_depth", help="Point-cloud alignment to the calibrated cameras")
    ap.add_argument("--pi3x-repo", type=Path, help="Path to the Pi3 source checkout")
    ap.add_argument("--fixed-prompt-cache", type=Path,
                    help="Use the trained adapter's cached text conditioning; references use the VAE only")
    ap.add_argument("--ablate-warp-video", action="store_true",
                    help="Drop the visual warp and reuse its fixed text layout for the image-only ablation")
    ap.add_argument("--pi3x-weights", type=Path, help="Path to the frozen Pi3X checkpoint")
    ap.add_argument("--first-frames", type=int, default=124,
                    help="Jointly generate only the first N cameras of the frozen Mip360 path")
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if not math.isfinite(args.reference_cfg) or args.reference_cfg < 0:
        ap.error("reference CFG scale must be finite and nonnegative")
    if not 5 <= args.first_frames <= 124 or args.first_frames % 17 != 5:
        ap.error("--first-frames must be 17n+5 and at most 124")
    if args.steps < 1:
        ap.error("steps must be positive")
    if args.pi3x_alignment != "calibrated_depth" and not args.pi3x_warp_reference:
        ap.error("--pi3x-alignment requires --pi3x-warp-reference")
    if args.ablate_warp_video and (args.fixed_prompt_cache is None or args.pi3x_warp_reference):
        ap.error("--ablate-warp-video requires a fixed prompt cache and no warp video")
    if args.fixed_prompt_cache is not None and not (args.pi3x_warp_reference or args.ablate_warp_video):
        ap.error("Mip360 fixed prompt layouts require the projected video from --pi3x-warp-reference")
    checkpoint = args.checkpoint.resolve(strict=True)
    from safetensors import safe_open
    from ref2va4d.fixed_prompt import load_fixed_prompt
    fixed_prompt = load_fixed_prompt(args.fixed_prompt_cache) if args.fixed_prompt_cache else None
    prompt_identity = fixed_prompt["identity"] if fixed_prompt is not None else None
    with safe_open(str(checkpoint), framework="pt", device="cpu") as reader:
        saved_prompt = (reader.metadata() or {}).get("ref2va4d_fixed_prompt")
    if (json.loads(saved_prompt) if saved_prompt else None) != prompt_identity:
        ap.error("The checkpoint's text conditioning must match --fixed-prompt-cache (omit for online Qwen)")
    direct_resize = args.direct_resize_640x352 or args.pi3x_warp_reference or args.ablate_warp_video
    save_video = args.save_video or args.pi3x_warp_reference or args.ablate_warp_video
    width, height = (640, 352) if direct_resize else (832, 480)
    settings = dict(checkpoint=str(checkpoint), checkpoint_mtime_ns=checkpoint.stat().st_mtime_ns,
                    model_root=str(args.model_root.resolve()), width=width, height=height, frames=args.first_frames,
                    seed=args.seed, steps=args.steps, cfg=args.reference_cfg, flow_shift=12, audio_flow_shift=3,
                    prompt=" ", ref_image_short_edge=height)
    if fixed_prompt is not None:
        settings["prompt"] = prompt_identity["text"]
        settings["fixed_prompt"] = prompt_identity
    if args.ablate_warp_video:
        settings["ablate_warp_video"] = True
    if args.reference_cfg != 1.0:
        settings["unconditional"] = dict(prompt=" ", vae_references=0, qwen_image_tokens=0,
                                         target_cameras="same_as_conditional")
    if direct_resize:
        settings["preprocessing"] = "direct_resize_no_crop"
    dit_device, encoder_device = map(torch.device, (args.dit_device, args.encoder_device))
    if args.single_gpu:
        encoder_device = dit_device
    root = args.model_root / "Ref2VA"
    sizes = model_weight_bytes(root, checkpoint, online_text=fixed_prompt is None)
    dit_bytes = sizes["dit"] + sizes["adapter"]
    if args.single_gpu:
        reservation = {dit_device: max(dit_bytes, sizes["text_encoder"], sizes["video_vae"])}
    else:
        if dit_device == encoder_device:
            ap.error("Use --single-gpu to run the encoders and denoiser on the same CUDA device")
        reservation = {dit_device: dit_bytes, encoder_device: sizes["text_encoder"] + sizes["video_vae"]}
    guard = GpuGuard(reservation)
    samples = {}
    scene_names = args.scenes
    try:
        if args.pi3x_warp_reference:
            from ref2va4d.pi3x_warp import DEFAULT_PI3X_CHECKPOINT, DEFAULT_PI3X_REPO, Pi3XWarpRenderer
            from ref2va4d.warp_reference import PI3X_CONDITIONING, add_warp_reference
            repo = Path(args.pi3x_repo or DEFAULT_PI3X_REPO).resolve(strict=True)
            weights = Path(args.pi3x_weights or DEFAULT_PI3X_CHECKPOINT).resolve(strict=True)
            settings["pi3x_warp"] = dict(conditioning=PI3X_CONDITIONING, repo=str(repo),
                                         weights=str(weights), mtime_ns=weights.stat().st_mtime_ns,
                                         inputs="six_reference_images", track="target", order="images_then_video")
            # Complete geometry first; only CPU images survive into the H3 denoising stage.
            if args.pi3x_alignment != "calibrated_depth":
                settings["pi3x_warp"]["alignment"] = args.pi3x_alignment
            renderer = Pi3XWarpRenderer(repo=repo, checkpoint=weights, device=encoder_device, alignment=args.pi3x_alignment)
            for name in scene_names:
                sample = load_mip360_prefix(name, (width, height), args.first_frames, camera_only=True)
                if outputs_complete(args.output_dir / name, scene_manifest(name, sample, settings), save_video):
                    print(f"{name}: already complete", flush=True)
                    continue
                enriched = add_warp_reference(sample, renderer)
                samples[name] = dict(enriched, pi3x_warp_stats=renderer.last_stats)
                print(f"{name}: prepared Pi3X warp, mean pixel coverage "
                      f"{renderer.last_stats['mean_coverage']:.1%}", flush=True)
            del renderer
            torch.cuda.empty_cache()
            scene_names = list(samples)
            if not scene_names:
                return
        pipe = load_pipeline(args.model_root, checkpoint, dit_device, encoder_device, guard, sizes,
                             single_gpu=args.single_gpu, fixed_prompt=fixed_prompt)
        pipe.ablate_warp_video = args.ablate_warp_video
        for scene in scene_names:
            infer_scene(pipe, scene, args.output_dir, settings, save_video=save_video, sample=samples.pop(scene, None))
    except torch.OutOfMemoryError:
        # If another job entered between the check and this allocation, yield the card.
        for device in guard.ids:
            guard.check(device, 0, "CUDA allocation failure")
        raise


if __name__ == "__main__":
    try:
        main()
    except GpuUnavailable as exc:
        print(f"GPU unavailable: {exc}", file=sys.stderr, flush=True)
        sys.exit(75)
