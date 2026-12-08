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
from diffsynth.pipelines.minimax_h3_audio_video import MiniMaxH3Unit_PackedSequenceBuilder

from .adapter import install_camera_control
from .geometry import build_geometry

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
def encode_sample(pipe, sample, *, seed, ref_image_short_edge, ref_video_short_edge, ref_video_max_pixels):
    frames = sample["video"]
    width, height = frames[0].size
    shared = dict(input_video=frames, references=sample["references"], num_frames=len(frames),
                  height=height, width=width, ref_image_short_edge=ref_image_short_edge,
                  ref_video_short_edge=ref_video_short_edge, ref_video_max_pixels=ref_video_max_pixels,
                  cfg_scale=1.0, seed=seed, rand_device="cpu")
    positive, negative = {"prompt": sample["prompt"]}, {}
    for unit in pipe.units:
        shared, positive, negative = pipe.unit_runner(unit, pipe, shared, positive, negative)

    # The prompt encoder consumes the prepared PIL frames. The DiT only needs block shapes.
    block_keys = ("kind", "latent_t", "latent_h", "latent_w", "ref_audio_t")
    blocks = [{key: block[key] for key in block_keys if key in block} for block in shared["ref_blocks"]]
    return dict(input_latents=shared["input_latents"].cpu(), ref_visual_anchor=shared["ref_visual_anchor"].cpu(),
                prompt_embeds=positive["prompt_embeds"].cpu(), text_token_tags=positive["text_token_tags"].cpu(),
                ref_blocks=blocks, audio_shape=list(shared["audio_latents"].shape),
                scene_geometry=sample["scene_geometry"])


def training_loss(pipe, item, checkpointing=True):
    video = item["input_latents"].to(pipe.device, pipe.torch_dtype)
    prompt = item["prompt_embeds"].to(pipe.device, pipe.torch_dtype)
    # Visual-only task. The audio stream uses a zero clean latent and the native H3 noise
    # schedule. It has no camera rows and contributes no supervision.
    audio = video.new_zeros(item["audio_shape"])
    packed = MiniMaxH3Unit_PackedSequenceBuilder().process(
        pipe, prompt, video, audio, text_token_tags=item["text_token_tags"], ref_blocks=item["ref_blocks"]
    )["packed"]
    geometry = build_geometry(packed, item["ref_blocks"], video.shape[2:], item["scene_geometry"])
    return FlowMatchSFTMiniMaxH3AudioVideoLoss(
        pipe, input_latents=video, audio_input_latents=audio, audio_loss_weight=0.0,
        packed=packed, scene_geometry=geometry, prompt_embeds=prompt,
        ref_visual_anchor=item["ref_visual_anchor"].to(pipe.device, pipe.torch_dtype),
        imgvid_cond_noise_aug=pipe.imgvid_cond_noise_aug, use_gradient_checkpointing=checkpointing,
    )


def save_adapter(pipe, path, options):
    path = Path(path)
    tensors = {k: p.detach().cpu().contiguous() for k, p in pipe.dit.named_parameters() if p.requires_grad}
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".safetensors", delete=False) as stream:
        temp = Path(stream.name)
    try:
        save_file(tensors, str(temp), metadata={"ref2va4d_v1": json.dumps(options)})
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def load_adapter(pipe, path):
    """Install the saved LoRA and camera branch on a fresh, matching Ref2VA pipeline."""
    with safe_open(str(path), framework="pt", device="cpu") as handle:
        options = json.loads(handle.metadata()["ref2va4d_v1"])
        attach_trainable_layers(pipe, **options)
        destination = {k: p for k, p in pipe.dit.named_parameters() if p.requires_grad}
        if destination.keys() != set(handle.keys()):
            raise ValueError("Checkpoint parameter names do not match the installed LoRA and camera branch")
        with torch.no_grad():
            for name, param in destination.items():
                value = handle.get_tensor(name)
                if param.shape != value.shape:
                    raise ValueError(f"Shape mismatch for {name}")
                param.copy_(value)
    return pipe
