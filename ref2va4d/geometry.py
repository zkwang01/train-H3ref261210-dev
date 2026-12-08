"""Map sampled OpenCV cameras onto the native H3 Ref2VA sequence and ViewNeXt registers."""
from dataclasses import dataclass
import math

import torch
import torch.nn.functional as F


@dataclass
class Geometry:
    packed: dict
    register_pos: torch.Tensor
    register_source: torch.Tensor  # packed row IDs inside each cell, padded with -1
    camera_pos: torch.Tensor       # packed row IDs, sorted, including registers
    ray_matrices: torch.Tensor     # [row, 2, 4, 4]: world-to-ray and ray-to-world
    scene_times: torch.Tensor      # seconds from a single origin shared by refs and target


def _track_arrays(track, frame_count, device):
    cameras = torch.as_tensor(track['c2w'], device=device, dtype=torch.float64)
    intrinsics = torch.as_tensor(track['K'], device=device, dtype=torch.float64)
    times = torch.as_tensor(track['scene_time'], device=device, dtype=torch.float64)
    if (cameras.shape != (frame_count, 4, 4) or intrinsics.shape != (frame_count, 3, 3)
            or times.shape != (frame_count,)):
        raise ValueError(f'Expected exactly {frame_count} aligned K, c2w and scene_time entries per stream')
    if not (torch.isfinite(cameras).all() and torch.isfinite(intrinsics).all() and torch.isfinite(times).all()):
        raise ValueError('Nonfinite camera or time')
    height, width = map(int, track['size'])
    if min(height, width) <= 0:
        raise ValueError('Track size must be a positive (height, width)')
    return cameras, intrinsics.float(), times, (height, width)


def _normalize_poses(tracks, near_depth):
    """ViewNeXt's first-reference coordinates, depth scale (or camera-baseline fallback)."""
    poses = torch.cat([track[0] for track in tracks])
    reference = poses[0]
    centers = (poses[:, :3, 3] - reference[:3, 3]) @ reference[:3, :3]
    distances = torch.linalg.vector_norm(centers, dim=-1)
    num_ref_frames = sum(len(track[0]) for track in tracks[:-1])
    if near_depth is not None:
        if not math.isfinite(float(near_depth)) or float(near_depth) <= 0:
            raise ValueError('near_depth must be finite and positive')
        scale = 2.0 * float(near_depth)
    elif num_ref_frames <= 1:
        scale = distances.mean().clamp_min(1e-12)
    else:
        scale = torch.maximum(1.35 * distances[:num_ref_frames].max(), distances.max() / 4).clamp_min(1e-12)
    # These are the released ViewNeXt ray branch's camera_scale and max_translation.
    centers = centers * (0.25 / scale)
    centers = centers * (8.0 / centers.norm(dim=-1, keepdim=True).clamp_min(8.0))
    result = poses.float()
    result[:, :3, :3] = (reference[:3, :3].T @ poses[:, :3, :3]).float()
    result[:, :3, 3] = centers.float()
    return result.split([len(track[0]) for track in tracks])


def _ray_frames(poses, intrinsics, size, grid):
    """Calibrated UCPE frames through cell centers, in row-major order."""
    height, width = size
    rows, cols = grid
    # Using fractional pixel coordinates on the K canvas is equivalent to resizing
    # K to the VAE canvas. The dataset already applied any nontrivial crop to K.
    y = (torch.arange(rows, device=poses.device, dtype=poses.dtype) + 0.5) * (height / rows)
    x = (torch.arange(cols, device=poses.device, dtype=poses.dtype) + 0.5) * (width / cols)
    v, u = torch.meshgrid(y, x, indexing='ij')
    uv1 = torch.stack([u.flatten(), v.flatten(), torch.ones_like(u).flatten()])
    camera_rays = torch.linalg.solve(intrinsics, uv1.expand(len(poses), -1, -1))
    z = F.normalize((poses[:, :3, :3] @ camera_rays).transpose(1, 2), dim=-1)
    down = poses[:, None, :3, 1].expand_as(z)
    x = F.normalize(torch.linalg.cross(down, z, dim=-1), dim=-1)
    y = torch.linalg.cross(z, x, dim=-1)
    rotation = torch.stack([x, y, z], dim=-1)
    center = poses[:, None, :3, 3:4]
    out = poses.new_zeros(len(poses), rows * cols, 2, 4, 4)
    out[..., 1, :3, :3] = rotation
    out[..., 1, :3, 3:4] = center
    out[..., 0, :3, :3] = rotation.transpose(-1, -2)
    out[..., 0, :3, 3:4] = -rotation.transpose(-1, -2) @ center
    out[..., 3, 3] = 1
    return out.flatten(0, 1)


def _register_cells(rows, cols, device):
    if min(rows, cols) < 2:
        raise ValueError('A video latent needs at least 2 x 2 patch tokens for 2 x 2 camera registers')
    raster = torch.arange(rows * cols, device=device).reshape(rows, cols)
    cells = []
    for y in range(2):
        for x in range(2):
            # Adaptive average pool bins, including the shared middle row/column for odd grids.
            cells.append(raster[y * rows // 2:((y + 1) * rows + 1) // 2,
                                x * cols // 2:((x + 1) * cols + 1) // 2].flatten())
    return torch.stack(cells)


def _register_positions(native, rows, cols):
    """One 2 x 2 grid per frame of each four-frame latent, with native H3 RoPE addresses."""
    lattice = native.reshape(-1, rows, cols, 3)
    h0, w0 = lattice[0, 0, 0, 1:]
    dh = lattice[0, 1, 0, 1] - h0
    dw = lattice[0, 0, 1, 2] - w0
    fractions = native.new_tensor([0.25, 0.75])
    y, x = torch.meshgrid(h0 + dh * (rows * fractions - 0.5),
                          w0 + dw * (cols * fractions - 0.5), indexing='ij')
    offsets = torch.arange(4, device=native.device, dtype=native.dtype) * (5.0 / 3.0)
    pos = native.new_empty(len(lattice), 4, 4, 3)
    pos[..., 0] = lattice[:, :1, :1, 0] + offsets[None, :, None]
    pos[..., 1:] = torch.stack([y.flatten(), x.flatten()], dim=-1)
    return pos.reshape(-1, 3)


def build_geometry(packed, ref_blocks, target_shape, scene_geometry):
    """Extend one packed Ref2VA scene. Original modalities and output indices stay intact.

    target_shape is the target VAE latent's (T,H,W). Tracks contain K and c2w per
    sampled raw frame, shared-clock seconds and the pixel size to which K applies.
    Camera conditioning is confined to single-frame visual tokens and registers.
    """
    img = packed['img_pos'].flatten()
    device = img.device
    with torch.autocast(device_type=device.type, enabled=False):
        return _build_geometry(packed, ref_blocks, target_shape, scene_geometry, img)


def _build_geometry(packed, ref_blocks, target_shape, scene_geometry, img):
    device = img.device
    positions = packed['img_position_ids']
    if positions.ndim != 3 or positions.shape[0] != 1 or positions.shape[-1] != 3:
        raise ValueError('Expected one H3 packed sequence with three native positional axes')
    cu = packed['cu_seqlens']
    used = int(cu[1])
    if cu.numel() not in (2, 3) or int(cu[0]) != 0 or int(cu[-1]) != positions.shape[1]:
        raise ValueError('Geometry accepts a single Ref2VA sample per packed sequence')
    blocks = [b for b in ref_blocks if b['kind'] in ('image', 'video', 'video_audio')]
    refs = scene_geometry['references']
    if not blocks or len(blocks) != len(refs):
        raise ValueError('Supply one aligned camera track for each visual reference in Ref2VA order')
    shapes = [tuple(int(b[k]) for k in ('latent_t', 'latent_h', 'latent_w')) for b in blocks]
    shapes.append(tuple(map(int, target_shape)))
    tracks, frame_counts = [], []
    for shape, track in zip(shapes, [*refs, scene_geometry['target']]):
        latent_t, h, w = shape
        if latent_t < 1 or min(h, w) < 2 or h % 2 or w % 2:
            raise ValueError(f'Invalid H3 latent shape {shape}')
        counts = [1 if index % 5 == 0 else 4 for index in range(latent_t)]
        frame_counts.append(counts)
        tracks.append(_track_arrays(track, sum(counts), device))
    if img.numel() != sum(t * (h // 2) * (w // 2) for t, h, w in shapes):
        raise ValueError('Ref2VA visual row count disagrees with reference/target VAE shapes')
    poses = _normalize_poses(tracks, scene_geometry.get('near_depth'))
    time_origin = tracks[0][2][0]
    reg_sources, reg_coords = [], []
    cam_rows, rays, cam_times = [], [], []
    cursor = 0
    next_register = used
    for (t, h, w), counts, track, pose in zip(shapes, frame_counts, tracks, poses):
        rows, cols = h // 2, w // 2
        length = t * rows * cols
        visual = img[cursor:cursor + length].reshape(t, rows * cols)
        cursor += length
        _, K, times, size = track
        times = (times - time_origin).float()
        starts = torch.tensor([0, *counts[:-1]], device=device).cumsum(0)
        singles = torch.arange(0, t, 5, device=device)
        single_frames = starts[singles]
        cam_rows.append(visual[singles].flatten())
        rays.append(_ray_frames(pose[single_frames], K[single_frames], size, (rows, cols)))
        cam_times.append(times[single_frames].repeat_interleave(rows * cols))
        if t == 1:
            continue
        fours = torch.arange(t, device=device)[torch.arange(t, device=device) % 5 != 0]
        frame_ids = (starts[fours, None] + torch.arange(4, device=device)).flatten()
        source_rows = visual[fours]
        cells = _register_cells(rows, cols, device)
        sources = source_rows[:, cells][:, None].expand(-1, 4, -1, -1).reshape(-1, cells.shape[1])
        reg_sources.append(sources)
        reg_coords.append(_register_positions(positions[0, source_rows], rows, cols))
        cam_rows.append(torch.arange(next_register, next_register + len(sources), device=device))
        next_register += len(sources)
        rays.append(_ray_frames(pose[frame_ids], K[frame_ids], size, (2, 2)))
        cam_times.append(times[frame_ids].repeat_interleave(4))

    register_pos = torch.arange(used, next_register, device=device)
    extended = packed
    register_source = img.new_empty((0, 0))
    if reg_sources:
        width = max(s.shape[1] for s in reg_sources)
        register_source = torch.cat([F.pad(s, (0, width - s.shape[1]), value=-1) for s in reg_sources])
        padded = ((next_register + 63) // 64) * 64
        coords = positions.new_zeros(1, padded, 3)
        coords[:, :used] = positions[:, :used]
        coords[0, used:next_register] = torch.cat(reg_coords)
        tags = packed['token_tags'].new_full((padded,), -1)
        tags[:used] = packed['token_tags'][:used]
        tags[register_pos] = 0
        boundaries = [0, next_register] + ([padded] if padded != next_register else [])
        extended = dict(packed, seq_len=padded, max_seqlen=next_register, token_tags=tags,
                        img_position_ids=coords, cu_seqlens=cu.new_tensor(boundaries))
    index, order = torch.cat(cam_rows).sort()
    return Geometry(extended, register_pos, register_source, index,
                    torch.cat(rays)[order], torch.cat(cam_times)[order])
