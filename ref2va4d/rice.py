"""Atlas-14B's posed-token Q/K encoding inside the H3 parallel camera branch.

Atlas Appendix A.3 specifies 28 time, 40 row, 40 column and 20 RICE channels.
Here H3 still determines the camera rows, residual branch, projections and backbone
attention mask. This module implements the positional operator for those rows.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F


SPATIAL_THETA = 10_000.0
# A.3.5 specifies theta for the spatial axes; use the same default for seconds.
DEFAULT_TIME_THETA = 10_000.0
ROPE_WIDTH = 108
HEAD_DIM = 128


def _angles(position, pairs, theta):
    frequency = theta ** (-torch.arange(pairs, device=position.device, dtype=torch.float32) / pairs)
    return position[:, None] * frequency


def rice_branch_inputs(geometry, *, time_theta=DEFAULT_TIME_THETA):
    """Prepare one set of angles and ray frames shared by every H3 block.

    Geometry supplies sorted packed camera row IDs, per-row scene seconds, centered
    (row, column) in patch units and [world-to-ray, ray-to-world] 4x4 matrices.
    Native H3 token indices and native H3 RoPE addresses have different units.
    """
    if not math.isfinite(time_theta) or time_theta <= 1:
        raise ValueError("time_theta must be finite and greater than one")
    index = geometry.camera_pos
    if index.ndim != 1 or index.dtype != torch.long or not index.numel():
        raise ValueError("camera_pos must be a nonempty vector of packed row IDs")
    count = index.numel()
    cu = geometry.packed["cu_seqlens"].to(device=index.device, dtype=index.dtype)
    if (cu.ndim != 1 or cu.numel() < 2 or int(cu[0]) != 0 or not bool((cu[1:] >= cu[:-1]).all())
            or int(index[0]) < 0 or int(index[-1]) >= int(cu[-1]) or not bool((index[1:] > index[:-1]).all())):
        raise ValueError("Expected increasing camera rows inside packed sequence boundaries")
    coords, times, rays = geometry.patch_coords, geometry.scene_times, geometry.ray_matrices
    if (coords is None or coords.shape != (count, 2) or times.shape != (count,)
            or rays.shape != (count, 2, 4, 4)):
        raise ValueError("RICE requires a centered patch coordinate, timestamp and pair of ray frames per camera row")

    # Empty pack segments (e.g. H3's alignment tail) contain no camera queries or keys.
    bounds = torch.searchsorted(index, cu).unique_consecutive().to(torch.int32)
    stops = bounds.tolist()
    lengths = [end - start for start, end in zip(stops, stops[1:])]
    scene_times = times.to(device=index.device).split(lengths)
    elapsed = torch.cat([seconds - seconds.amin() for seconds in scene_times]).float()
    row, col = coords.to(device=index.device, dtype=torch.float32).unbind(-1)
    angles = torch.cat((_angles(elapsed, 14, time_theta), _angles(row, 20, SPATIAL_THETA),
                        _angles(col, 20, SPATIAL_THETA)), dim=-1)
    world_to_ray, ray_to_world = rays.to(device=index.device, dtype=torch.float32).unbind(1)
    first = int(index[0])
    span = (first, count) if int(index[-1]) - first + 1 == count else None
    return dict(prepared=True, index=index, span=span, cu_seqlens=bounds,
                max_seqlen=max(lengths),
                cos=angles.cos()[:, None], sin=angles.sin()[:, None],
                query=world_to_ray.transpose(-1, -2).contiguous(), key=ray_to_world.contiguous())


def _encode(features, matrix, cos, sin):
    """Rotate adjacent feature pairs, then left-multiply each of the five column 4-vectors."""
    pairs = features[..., :ROPE_WIDTH].unflatten(-1, (-1, 2))
    a, b = pairs.unbind(-1)
    cos, sin = cos.to(features.dtype), sin.to(features.dtype)
    rotated = torch.stack((a * cos - b * sin, b * cos + a * sin), dim=-1).flatten(-2)
    blocks = features[..., ROPE_WIDTH:].unflatten(-1, (5, 4))
    # Geometry is FP32 even inside autocast; cast the encoded features back before SDPA.
    with torch.autocast(device_type=features.device.type, enabled=False):
        dtype = torch.promote_types(blocks.dtype, matrix.dtype)
        camera = torch.einsum("nij,nhgj->nhgi", matrix.to(dtype), blocks.to(dtype))
    return torch.cat((rotated, camera.flatten(-2).to(features.dtype)), dim=-1)


def _attend(q, k, v, bounds, max_seqlen):
    scale = HEAD_DIM ** -0.5
    if q.is_cuda:
        from diffsynth.models.minimax_h3_dit import _sdpa_varlen_attention, _sdpa_varlen_attention_qk

        if bounds.numel() == 2:
            return _sdpa_varlen_attention(q, k, v, bounds, scale, max_seqlen)
        # The native single-sequence fast path interprets a short second scene as
        # alignment padding. The general Q/K kernel respects every actual boundary.
        return _sdpa_varlen_attention_qk(q, k, v, bounds, bounds, scale, max_seqlen, max_seqlen)
    stops = bounds.tolist()
    parts = []
    for start, end in zip(stops, stops[1:]):
        qs, ks, vs = (x[start:end].transpose(0, 1).unsqueeze(0) for x in (q, k, v))
        out = F.scaled_dot_product_attention(qs, ks, vs, scale=scale)
        parts.append(out.squeeze(0).transpose(0, 1))
    return torch.cat(parts)


class RiceCameraBranch(nn.Module):
    """Reuse H3 camera projection and normalization modules under their original state keys."""

    position_encoding = "atlas_rice"
    head_dim, rope_dim, time_dims = HEAD_DIM, ROPE_WIDTH, 0
    order, frame_slots, key_phases = 1, 1, "slot"

    def __init__(self, original):
        super().__init__()
        self.heads, self.rank = original.heads, original.rank
        projections = ("qkv_down", "qkv_up", "out_down", "out_up") if self.rank else ("qkv", "out")
        for name in (*projections, "q_norm", "k_norm"):
            self.add_module(name, getattr(original, name))

    def forward(self, h, branch):
        rows = h.index_select(0, branch["index"]) if branch["span"] is None else h.narrow(0, *branch["span"])
        weight_dtype = (self.qkv_down if self.rank else self.qkv).weight.dtype
        source = rows.to(weight_dtype)
        qkv = self.qkv_up(self.qkv_down(source)) if self.rank else self.qkv(source)
        q, k, v = qkv.reshape(len(rows), self.heads, 3, HEAD_DIM).unbind(2)
        cos, sin = branch["cos"], branch["sin"]
        q = _encode(self.q_norm(q).to(h.dtype), branch["query"], cos, sin)
        k = _encode(self.k_norm(k).to(h.dtype), branch["key"], cos, sin)
        out = _attend(q, k, v.to(h.dtype), branch["cu_seqlens"], branch["max_seqlen"])
        out = out.flatten(1).to(weight_dtype)
        out = self.out_up(self.out_down(out)) if self.rank else self.out(out)
        out = out.to(h.dtype)
        if branch.get("gate") is not None:
            out = out * branch["gate"]
        return torch.zeros_like(h).index_copy(0, branch["index"], out)


def enable_rice_branch(dit, *, heads=8, head_dim=HEAD_DIM, rank=128, device=None, dtype=None):
    """Install before sharding/optimizer setup. Returns (branches, any_created).

    Existing compatible camera projections and norms keep their parameter identities.
    Fresh branches use ViewNeXt's block-specific initialization and zero output.
    """
    from diffsynth.nvs.camera_branch import CameraBranch

    if head_dim != HEAD_DIM:
        raise ValueError("Atlas RICE requires 128 channels per head")
    branches = []
    created = False
    for i, block in enumerate(dit.blocks):
        original = getattr(block, "camera_branch", None)
        if original is None:
            param = block.norm1.weight
            original = CameraBranch(dit.hidden_size, heads, head_dim, ROPE_WIDTH, block.attn.q_norm.eps,
                                    seed=i, rank=rank, device=device or param.device, dtype=dtype or param.dtype)
        elif ((original.heads, original.head_dim, original.rank) != (heads, head_dim, rank)
              or original.key_phases == "tokens"):
            raise ValueError(f"Incompatible camera projection shape in block {i}")
        if not isinstance(original, RiceCameraBranch):
            block.camera_branch = RiceCameraBranch(original)
            created = True
        branches.append(block.camera_branch)
    return branches, created
