"""Frozen Ref2VA encoding, 4D flow matching and adapter-only checkpoints."""
import json
import os
import tempfile
from pathlib import Path

import torch
from peft import LoraConfig, inject_adapter_in_model
from safetensors import safe_open
from safetensors.torch import save_file

from diffsynth.diffusion.loss import FlowMatchSFTMiniMaxH3AudioVideoLoss
from diffsynth.pipelines.minimax_h3_audio_video import (
    MiniMaxH3Unit_PackedSequenceBuilder, MiniMaxH3Unit_PromptEmbedder,
)

from .adapter import install_camera_control
from .fixed_prompt import fixed_prompt_tensors

LORA_LAYERS = ["attn.qkv_proj", "attn.out_proj", "mlp.fc1", "mlp.fc2"]


def attach_trainable_layers(pipe, lora_rank=128, **camera_options):
    pipe.requires_grad_(False)
    if any(type(module).__name__.endswith("Linear4bit") for module in pipe.dit.modules()):
        pipe.dit.is_loaded_in_4bit = True
    config = LoraConfig(r=lora_rank, lora_alpha=lora_rank, target_modules=LORA_LAYERS)
    inject_adapter_in_model(config, pipe.dit)
    install_camera_control(pipe, **camera_options)
    # Small AdamW updates must accumulate even when the backbone runs in BF16.
    for param in pipe.dit.parameters():
        if param.requires_grad:
            param.data = param.data.float()


@torch.no_grad()
def encode_sample(pipe, sample, *, seed, ref_image_short_edge, ref_video_short_edge, ref_video_max_pixels,
                  fixed_prompt=None, output_device="cpu"):
    frames = sample["video"]
    width, height = frames[0].size
    if len(frames) % 17 != 5:
        raise ValueError("Ref2VA video training expects 17n+5 real frames")
    shared = dict(input_video=frames, references=sample["references"], num_frames=len(frames),
                  height=height, width=width, ref_image_short_edge=ref_image_short_edge,
                  ref_video_short_edge=ref_video_short_edge, ref_video_max_pixels=ref_video_max_pixels,
                  cfg_scale=1.0, seed=seed, rand_device="cpu")
    positive, negative = {"prompt": sample["prompt"]}, {}
    vae_device = pipe.device
    for unit in pipe.units:
        # Units allocate their inputs on pipe.device. The two frozen encoders
        # can live on separate GPUs; each unit uses its model's own device.
        if isinstance(unit, MiniMaxH3Unit_PromptEmbedder):
            if fixed_prompt is not None:
                positive.update(fixed_prompt_tensors(fixed_prompt, sample["references"],
                                                     negative=not sample["references"], device=vae_device))
                continue
            pipe.device = next(pipe.text_encoder.parameters()).device
        try:
            shared, positive, negative = pipe.unit_runner(unit, pipe, shared, positive, negative)
        finally:
            pipe.device = vae_device

    # The prompt encoder consumes the prepared PIL frames. The DiT only needs block shapes.
    block_keys = ("kind", "latent_t", "latent_h", "latent_w", "ref_audio_t")
    blocks = [{key: block[key] for key in block_keys if key in block} for block in shared.get("ref_blocks", [])]
    anchor = shared.get("ref_visual_anchor")
    # The native packer constructs the integer layout on CPU. The large floating
    # tensors can pass straight from the online encoder to the training device.
    return dict(input_latents=shared["input_latents"].to(output_device),
                ref_visual_anchor=anchor.to(output_device) if anchor is not None else None,
                prompt_embeds=positive["prompt_embeds"].to(output_device), text_token_tags=positive["text_token_tags"].cpu(),
                ref_blocks=blocks, audio_shape=list(shared["audio_latents"].shape),
                scene_geometry=sample["scene_geometry"])


def training_loss(pipe, item, checkpointing=True, checkpoint_offload=False):
    video = item["input_latents"].to(pipe.device, pipe.torch_dtype)
    prompt = item["prompt_embeds"].to(pipe.device, pipe.torch_dtype)
    anchor = item["ref_visual_anchor"]
    # Visual-only task. The audio stream uses a zero clean latent and the native H3 noise
    # schedule. It has no camera rows and contributes no supervision.
    audio = video.new_zeros(item["audio_shape"])
    packed = MiniMaxH3Unit_PackedSequenceBuilder().process(
        pipe, prompt, video, audio, text_token_tags=item["text_token_tags"], ref_blocks=item["ref_blocks"]
    )["packed"]
    return FlowMatchSFTMiniMaxH3AudioVideoLoss(
        pipe, input_latents=video, audio_input_latents=audio, audio_loss_weight=0.0,
        packed=packed, ref_blocks=item["ref_blocks"], scene_geometry=item["scene_geometry"], prompt_embeds=prompt,
        ref_visual_anchor=anchor.to(pipe.device, pipe.torch_dtype) if anchor is not None else None,
        imgvid_cond_noise_aug=pipe.imgvid_cond_noise_aug, use_gradient_checkpointing=checkpointing,
        use_gradient_checkpointing_offload=checkpoint_offload,
    )


def adapter_metadata(pipe, options):
    metadata = {"ref2va4d_v1": json.dumps(options)}
    conditioning = getattr(pipe, "ref2va4d_reference_conditioning", None)
    if conditioning is not None:
        metadata["ref2va4d_reference_conditioning"] = conditioning
    fixed = getattr(pipe, "ref2va4d_fixed_prompt", None)
    if fixed is not None:
        metadata["ref2va4d_fixed_prompt"] = json.dumps(fixed, sort_keys=True)
    return metadata


def save_adapter(pipe, path, options):
    path = Path(path)
    tensors = {k: p.detach().cpu().contiguous() for k, p in pipe.dit.named_parameters() if p.requires_grad}
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".safetensors", delete=False) as stream:
        temp = Path(stream.name)
    try:
        save_file(tensors, str(temp), metadata=adapter_metadata(pipe, options))
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def _copy_adapter_tensors(pipe, reader, *, drop_legacy_time=False):
    destination = {k: p for k, p in pipe.dit.named_parameters() if p.requires_grad}
    keys = set(reader.keys())
    if drop_legacy_time:
        keys = {k for k in keys if not k.endswith((".camera_branch.time_q.weight", ".camera_branch.time_k.weight"))}
    if keys != destination.keys():
        raise ValueError("Checkpoint parameter names do not match the installed LoRA and camera branch")
    for name, param in destination.items():
        if tuple(reader.get_slice(name).get_shape()) != tuple(param.shape):
            raise ValueError(f"Shape mismatch for {name}")
    with torch.no_grad():
        for name, param in destination.items():
            param.copy_(reader.get_tensor(name))


def initialize_rice_from_adapter(pipe, path, options):
    """Warm start compatible projections and LoRA from a trained ViewNeXt adapter."""
    if pipe.ref2va4d_geometry_options["camera_encoding"] != "rice":
        raise ValueError("A RICE branch must be installed before warm-starting")
    with safe_open(str(path), framework="pt", device="cpu") as reader:
        source = json.loads(reader.metadata()["ref2va4d_v1"])
        if source.get("camera_encoding", "viewnext") != "viewnext":
            raise ValueError("RICE warm start expects a legacy ViewNeXt adapter")
        for name in ("lora_rank", "heads", "head_dim", "rank"):
            if source[name] != options[name]:
                raise ValueError(f"Warm start requires matching {name}: saved {source[name]}, requested {options[name]}")
        _copy_adapter_tensors(pipe, reader, drop_legacy_time=True)


def load_adapter(pipe, path):
    """Install the checkpoint's encoding, LoRA and camera weights on a fresh pipeline."""
    with safe_open(str(path), framework="pt", device="cpu") as reader:
        options = json.loads(reader.metadata()["ref2va4d_v1"])
        attach_trainable_layers(pipe, **options)
        pipe.ref2va4d_reference_conditioning = reader.metadata().get("ref2va4d_reference_conditioning")
        pipe.ref2va4d_fixed_prompt = json.loads(reader.metadata().get("ref2va4d_fixed_prompt", "null"))
        _copy_adapter_tensors(pipe, reader)
    return pipe
