"""Bind Ref2VA's native visual rows to the ViewNeXt camera branch and a scene clock."""
from contextlib import contextmanager
from contextvars import ContextVar
from functools import partial

import torch

from .geometry import Geometry, build_geometry


# A scoped inference call can cache the (possibly different) positive and negative
# packings. The checkpointed blocks receive all conditioning as explicit arguments.
_active_controls = ContextVar("ref2va4d_active_controls", default=None)


@contextmanager
def camera_controls(pipe, scene_geometry):
    """Supply sampled camera tracks while calling the regular pipe(prompt, references=...)."""
    token = _active_controls.set((pipe, scene_geometry, {}))
    try:
        yield pipe
    finally:
        _active_controls.reset(token)


def _branch_inputs(geometry, layer):
    if getattr(layer, "position_encoding", None) == "atlas_rice":
        from .rice import rice_branch_inputs
        return rice_branch_inputs(geometry)

    from diffsynth.nvs.camera_branch import camera_branch_inputs, time_inverse_frequencies

    packed = geometry.packed
    index = geometry.camera_pos
    projection, inverse = geometry.ray_matrices.unbind(1)
    transforms = dict(index=index, query=projection.transpose(-1, -2), key_value=inverse, output=projection)
    branch = camera_branch_inputs(transforms, index, packed["img_position_ids"],
                                  packed["cu_seqlens"], layer.rope_dim, index.device)
    # The original helper's optional frame_times must equal the H3 packing
    # clock. Here only the NEW time Q/K channels read the shared scene clock.
    frequency = time_inverse_frequencies(layer.time_dims, index.device)
    phase = geometry.scene_times.float()[:, None, None] * frequency
    branch["time_freqs"] = torch.cat((phase, phase), dim=-1)
    return branch


def _call_camera_dit(dit, geometry, branch, *, x, inverse_indices, img_pos_info, **kwargs):
    registers = geometry.register_pos
    if registers.numel():
        sources = geometry.register_source
        valid = sources >= 0
        # The video patch projection is linear. Pooling its 96 input channels
        # first gives the same cell means without replicating a 5376-wide feature.
        gathered = x[0, sources.clamp_min(0)]
        pooled = (gathered.float() * valid.unsqueeze(-1)).sum(1) / valid.sum(1, keepdim=True)
        x = x.index_copy(1, registers, pooled.to(x.dtype).unsqueeze(0))
        # A reference register inherits its reference noise level, a target
        # register its target's. Registers are embedded as video but never decoded.
        inverse_indices = inverse_indices.index_copy(0, registers, inverse_indices[sources[:, 0]])
        img_pos_info = {"position_ids": torch.cat((img_pos_info["position_ids"], registers))}
    return dit(x=x, inverse_indices=inverse_indices, img_pos_info=img_pos_info,
               camera_prope=branch, **kwargs)


def _conditioned_model_fn(base_model_fn, pipe, *, dit, packed, video_latents, scene_geometry=None, **kwargs):
    cache = None
    if scene_geometry is None:
        active = _active_controls.get()
        if active is None or active[0] is not pipe:
            raise ValueError("Supply scene_geometry to the training loss or use camera_controls(pipe, tracks)")
        _, scene_geometry, cache = active
    if kwargs.get("control_rows") is not None:
        raise ValueError("This Ref2VA camera model expects visual references, without additional ControlNet inputs")
    key = id(packed)
    if cache is not None and key in cache:
        _, geometry, branch = cache[key]
    else:
        if isinstance(scene_geometry, Geometry):
            geometry = scene_geometry
            # Ref2VA can repack at a different prompt length for negative CFG.
            # A prebuilt geometry is valid only for its originating token layout.
            if geometry.packed["img_pos"] is not packed["img_pos"]:
                raise ValueError("Prebuilt geometry belongs to another packing; pass camera tracks for CFG")
        else:
            geometry = build_geometry(packed, kwargs["ref_blocks"], video_latents.shape[-3:], scene_geometry,
                                      **pipe.ref2va4d_geometry_options)
        branch = _branch_inputs(geometry, dit.blocks[0].camera_branch)
        if cache is not None:
            cache[key] = (packed, geometry, branch)
    # Ref2VA maps anchors and targets to the original img_pos. Only inside the
    # DiT are the additional register rows embedded. infer_output_info is native.
    call_dit = partial(_call_camera_dit, dit, geometry, branch)
    return base_model_fn(dit=call_dit, packed=geometry.packed, video_latents=video_latents, **kwargs)


def install_camera_control(pipe, *, heads=8, head_dim=128, rank=128, time_dim=None,
                           camera_encoding="viewnext", rice_dense_registers=False):
    """Attach trainable spatial and temporal parameters after installing LoRA, before the optimizer."""
    from diffsynth.nvs.camera_branch import enable_camera_branch

    if isinstance(pipe.model_fn, partial) and pipe.model_fn.func is _conditioned_model_fn:
        raise ValueError("Camera conditioning is already installed on this pipeline")
    if camera_encoding not in ("viewnext", "rice"):
        raise ValueError(f"Unknown camera encoding {camera_encoding!r}")
    if rice_dense_registers and camera_encoding != "rice":
        raise ValueError("Dense per-frame registers require camera_encoding='rice'")
    if time_dim is None:
        time_dim = 28 if camera_encoding == "rice" else 16
    if camera_encoding == "rice" and (head_dim != 128 or time_dim != 28):
        raise ValueError("RICE uses 128-channel heads with 28 timestamp channels")
    if time_dim < 2 or time_dim % 2:
        raise ValueError("time_dim must be a positive even number")
    # NF4 linear weights may have an integer storage dtype. RMSNorm parameters
    # stay floating point and indicate the native compute location.
    parameter = pipe.dit.blocks[0].norm1.weight
    options = dict(heads=heads, head_dim=head_dim, rank=rank, dtype=parameter.dtype, device=parameter.device)
    if camera_encoding == "rice":
        from .rice import enable_rice_branch
        branches, _ = enable_rice_branch(pipe.dit, **options)
    else:
        branches, _ = enable_camera_branch(pipe.dit, rope_dim=head_dim // 2, time_dims=time_dim, **options)
    pipe.ref2va4d_geometry_options = dict(camera_encoding=camera_encoding, rice_dense_registers=rice_dense_registers)
    for branch in branches:
        branch.requires_grad_(True)
    pipe.model_fn = partial(_conditioned_model_fn, pipe.model_fn, pipe)
    return pipe


@torch.no_grad()
def load_viewnext_camera(dit, path):
    """Initialize only the spatial camera weights from the released static adapter."""
    from safetensors import safe_open

    parameters = {f"blocks.{index}.camera_branch.{name}": param
                  for index, block in enumerate(dit.blocks)
                  for name, param in block.camera_branch.named_parameters()
                  if not name.startswith(("time_q.", "time_k."))}
    with safe_open(str(path), framework="pt", device="cpu") as weights:
        keys = set(weights.keys())
        for name, param in parameters.items():
            if name not in keys or tuple(weights.get_slice(name).get_shape()) != tuple(param.shape):
                raise ValueError(f"ViewNeXt checkpoint does not match camera parameter {name}")
        for name, param in parameters.items():
            param.copy_(weights.get_tensor(name))
