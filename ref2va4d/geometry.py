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
    patch_coords: torch.Tensor | None = None  # [row, 2], centered native patch coordinates (row, col)


def _track_arrays(track, frame_count, device):
    cameras = torch.as_tensor(track['c2w'], device=device, dtype=torch.float64)
    if 'K' not in track and str(track.get('camera_model')).lower() == 'ray_lut':
        intrinsics = torch.eye(3, device=device, dtype=torch.float64).expand(frame_count, 3, 3)
    else:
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
    size = (height, width)
    return cameras, intrinsics.float(), times, size, _lens(track, frame_count, device, size)


def _camera_centers_and_scale(poses, num_ref_frames, near_depth):
    reference = poses[0]
    centers = (poses[:, :3, 3] - reference[:3, 3]) @ reference[:3, :3]
    distances = torch.linalg.vector_norm(centers, dim=-1)
    if near_depth is not None:
        if not math.isfinite(float(near_depth)) or float(near_depth) <= 0:
            raise ValueError('near_depth must be finite and positive')
        scale = 2.0 * float(near_depth)
    elif num_ref_frames <= 1:
        scale = distances.mean().clamp_min(1e-12)
    else:
        scale = torch.maximum(1.35 * distances[:num_ref_frames].max(), distances.max() / 4).clamp_min(1e-12)
    return centers, scale


def reference_normalization_depth(scene_geometry):
    """Keep the image-only camera scale when adding a synthetic reference trajectory."""
    if scene_geometry.get('near_depth') is not None:
        return scene_geometry['near_depth']
    cameras = [torch.as_tensor(track['c2w'], dtype=torch.float64) for track in
               [*scene_geometry['references'], scene_geometry['target']]]
    _, scale = _camera_centers_and_scale(torch.cat(cameras), sum(len(t) for t in cameras[:-1]), None)
    return float(scale) / 2


def _normalize_poses(pose_tracks, near_depth):
    """ViewNeXt's first-reference coordinates, depth scale (or camera-baseline fallback)."""
    poses = torch.cat(pose_tracks)
    reference = poses[0]
    centers, scale = _camera_centers_and_scale(poses, sum(len(t) for t in pose_tracks[:-1]), near_depth)
    # These are the released ViewNeXt ray branch's camera_scale and max_translation.
    centers = centers * (0.25 / scale)
    centers = centers * (8.0 / centers.norm(dim=-1, keepdim=True).clamp_min(8.0))
    result = poses.float()
    result[:, :3, :3] = (reference[:3, :3].T @ poses[:, :3, :3]).float()
    result[:, :3, 3] = centers.float()
    return result.split([len(stream) for stream in pose_tracks])


def _lens(track, frames, device, size):
    model = str(track.get('camera_model', 'pinhole')).lower()
    if model == 'pinhole':
        if any(k in track for k in ('distortion', 'ray_lut', 'ray_lut_from_canvas')):
            raise ValueError('Set camera_model explicitly for calibrated non-pinhole rays')
        return None
    if model == 'opencv_fisheye':
        coeffs = torch.as_tensor(track['distortion'], dtype=torch.float64, device=device)
        if coeffs.shape == (4,):
            coeffs = coeffs.expand(frames, 4)
        if coeffs.shape != (frames, 4) or not torch.isfinite(coeffs).all():
            raise ValueError('opencv_fisheye requires four finite distortion coefficients per frame')
        return model, coeffs
    if model != 'ray_lut':
        raise ValueError(f'Unsupported camera_model {model!r}')
    # Keep a CPU LUT on the host. Gather just the queried directions before transfer.
    table = torch.as_tensor(track['ray_lut'])
    if not table.is_floating_point() or table.ndim not in (3, 4) or table.shape[-1] != 3:
        raise ValueError('ray_lut must be floating point [H,W,3] or [frames,H,W,3]')
    if table.ndim == 4 and table.shape[0] != frames:
        raise ValueError('Per-frame ray_lut must match the number of camera frames')
    if min(table.shape[-3:-1]) < 1:
        raise ValueError('Empty ray_lut')
    transform = track.get('ray_lut_from_canvas')
    if transform is None:
        if tuple(table.shape[-3:-1]) != size:
            raise ValueError('ray_lut size differs from the canvas without ray_lut_from_canvas')
        transform = torch.eye(3)
    transform = torch.as_tensor(transform, device=table.device, dtype=torch.float32)
    if (transform.shape != (3, 3) or not torch.isfinite(transform).all()
            or not torch.allclose(transform[2], transform.new_tensor([0., 0., 1.]))
            or torch.linalg.det(transform[:2, :2]) == 0):
        raise ValueError('ray_lut_from_canvas must be a finite nonsingular affine 3x3 matrix')
    return model, (table, transform)


def _fisheye_rays(xy, coefficients):
    """Invert the OpenCV fisheye angular polynomial on its front-facing branch."""
    output_dtype = xy.dtype
    xy = xy.double()
    radius = torch.linalg.vector_norm(xy, dim=1)
    k1, k2, k3, k4 = coefficients.unbind(1)
    k1, k2, k3, k4 = (k[:, None] for k in (k1, k2, k3, k4))

    def distort(theta):
        s = theta.square()
        return theta * (1 + s * (k1 + s * (k2 + s * (k3 + s * k4))))

    def derivative(theta):
        s = theta.square()
        return 1 + s * (3*k1 + s * (5*k2 + s * (7*k3 + s * 9*k4)))

    # Stay on the central monotone branch if the calibration folds at the periphery.
    angles = torch.linspace(0, math.pi / 2, 129, dtype=xy.dtype, device=xy.device)
    prefix = (derivative(angles) > 0).long().cumprod(1).sum(1)
    edge = angles[prefix.clamp_max(128), None]
    if (prefix < 129).any():
        lower = angles[(prefix-1).clamp(0, 128), None]
        for _ in range(24):
            mid = (lower + edge) / 2
            increasing = derivative(mid) > 0
            lower, edge = torch.where(increasing, mid, lower), torch.where(increasing, edge, mid)
    hi = edge.expand_as(radius)
    if (radius > distort(hi) + 1e-10).any():
        raise ValueError('A requested pixel lies outside the invertible OpenCV fisheye field of view')
    lo = torch.zeros_like(radius)
    for _ in range(32):
        mid = (lo + hi) / 2
        upper = distort(mid) >= radius
        lo, hi = torch.where(upper, lo, mid), torch.where(upper, mid, hi)
    theta = (lo + hi) / 2
    scale = torch.where(radius > 0, theta.sin() / radius.clamp_min(1e-30), 1.)
    return torch.cat((xy * scale[:, None], theta.cos()[:, None]), dim=1).to(output_dtype)


def _lut_rays(calibration, uv1, frames):
    table, transform = calibration
    height, width = table.shape[-3:-1]
    xy = (transform @ uv1.to(transform))[:2]
    limits = xy.new_tensor([width, height])[:, None]
    if (xy < -0.50001).any() or (xy > limits - 0.49999).any():
        raise ValueError('Token center maps outside the calibrated ray_lut image')
    # Pixel-center lookup with half a texel of border replication.
    u, v = xy[0].clamp(0, width-1), xy[1].clamp(0, height-1)
    x0, y0 = u.floor().long(), v.floor().long()
    x1, y1 = (x0 + 1).clamp_max(width-1), (y0 + 1).clamp_max(height-1)
    index = frames.to(table.device)[:, None] if table.ndim == 4 else None

    def gather(y, x):
        values = table[index, y, x] if index is not None else table[y, x].unsqueeze(0)
        values = values.float()
        norm = torch.linalg.vector_norm(values, dim=-1, keepdim=True)
        if not torch.isfinite(norm).all() or (norm < 1e-8).any():
            raise ValueError('Queried ray_lut pixels must contain finite nonzero directions')
        return values / norm

    fx, fy = (u-x0)[:, None], (v-y0)[:, None]
    dirs = torch.lerp(torch.lerp(gather(y0, x0), gather(y0, x1), fx),
                      torch.lerp(gather(y1, x0), gather(y1, x1), fx), fy)
    if (torch.linalg.vector_norm(dirs, dim=-1) < 1e-6).any():
        raise ValueError('Opposite ray_lut directions cancel at a sampled point')
    return dirs.transpose(1, 2).to(uv1)


def _ray_frames(poses, intrinsics, size, grid, lens=None, frames=None):
    """Calibrated UCPE frames through cell centers, in row-major order."""
    height, width = size
    rows, cols = grid
    # Using fractional pixel coordinates on the K canvas is equivalent to resizing
    # K to the VAE canvas. The dataset already applied any nontrivial crop to K.
    y = (torch.arange(rows, device=poses.device, dtype=poses.dtype) + 0.5) * (height / rows)
    x = (torch.arange(cols, device=poses.device, dtype=poses.dtype) + 0.5) * (width / cols)
    v, u = torch.meshgrid(y, x, indexing='ij')
    uv1 = torch.stack([u.flatten(), v.flatten(), torch.ones_like(u).flatten()])
    if lens is not None and lens[0] == 'ray_lut':
        camera_rays = _lut_rays(lens[1], uv1, frames)
    else:
        camera_rays = torch.linalg.solve(intrinsics, uv1.expand(len(poses), -1, -1))
        if lens is not None:
            camera_rays = _fisheye_rays(camera_rays[:, :2] / camera_rays[:, 2:3], lens[1][frames])
    z = F.normalize((poses[:, :3, :3] @ camera_rays).transpose(1, 2), dim=-1)
    down = poses[:, None, :3, 1].expand_as(z)
    right = torch.linalg.cross(down, z, dim=-1)
    if lens is not None:
        # At an up/down pole choose the camera's right axis as the tangent instead.
        right = torch.where(torch.linalg.vector_norm(right, dim=-1, keepdim=True) < 1e-6,
                            torch.linalg.cross(z, poses[:, None, :3, 2].expand_as(z), dim=-1), right)
    x = F.normalize(right, dim=-1)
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


def _centered_coords(native_grid, sample_grid, device):
    rows, cols = native_grid
    nr, nc = sample_grid
    r = (torch.arange(nr, device=device) + 0.5) * (rows / nr) - rows / 2
    c = (torch.arange(nc, device=device) + 0.5) * (cols / nc) - cols / 2
    return torch.stack(torch.meshgrid(r, c, indexing='ij'), dim=-1).reshape(-1, 2)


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


def build_geometry(packed, ref_blocks, target_shape, scene_geometry, *, camera_encoding='viewnext',
                   rice_dense_registers=False):
    """Extend one packed Ref2VA scene. Original modalities and output indices stay intact.

    target_shape is the target VAE latent's (T,H,W). Tracks contain K and c2w per
    sampled raw frame, shared-clock seconds and the pixel size to which K applies.
    camera_model defaults to pinhole. opencv_fisheye uses four angular distortion
    coefficients and the transformed K. ray_lut looks up camera-local directions
    at source pixel centers using the optional canvas-to-LUT affine.
    With no visual reference blocks, normalization_references supplies the original
    reference extrinsics and clock for a target-only CFG pass without reference tokens.
    RICE adds centered patch coordinates. Its optional dense registers represent
    every native spatial patch in each of the four compressed source frames.
    """
    if camera_encoding not in ('viewnext', 'rice') or (rice_dense_registers and camera_encoding != 'rice'):
        raise ValueError("Choose viewnext or rice; dense registers require rice")
    img = packed['img_pos'].flatten()
    device = img.device
    with torch.autocast(device_type=device.type, enabled=False):
        return _build_geometry(packed, ref_blocks, target_shape, scene_geometry, img, camera_encoding, rice_dense_registers)


def _build_geometry(packed, ref_blocks, target_shape, scene_geometry, img, camera_encoding, rice_dense_registers):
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
    normalization_refs = scene_geometry.get('normalization_references', [])
    if normalization_refs and blocks:
        raise ValueError('Use normalization_references only with a target-only layout')
    if (not blocks and not normalization_refs) or len(blocks) != len(refs):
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
    pose_tracks = [track[0] for track in tracks]
    time_origin = tracks[0][2][0]
    if normalization_refs:
        # Reproduce the conditional branch's reference origin and baseline. The
        # extra poses participate only in normalization, never in the token layout.
        extra_poses = [torch.as_tensor(ref['c2w'], dtype=torch.float64, device=device)
                       for ref in normalization_refs]
        if any(p.ndim != 3 or p.shape[1:] != (4, 4) or not len(p) or not torch.isfinite(p).all()
               for p in extra_poses):
            raise ValueError('normalization_references needs finite per-frame c2w matrices')
        ref_time = torch.as_tensor(normalization_refs[0]['scene_time'], dtype=torch.float64, device=device)
        if ref_time.ndim != 1 or ref_time.numel() != len(extra_poses[0]) or not torch.isfinite(ref_time[0]):
            raise ValueError('Expected the original first-reference scene clock')
        time_origin = ref_time[0]
        pose_tracks = extra_poses + pose_tracks
    poses = _normalize_poses(pose_tracks, scene_geometry.get('near_depth'))[len(normalization_refs):]
    reg_sources, reg_coords, patch_coords = [], [], []
    cam_rows, rays, cam_times = [], [], []
    cursor = 0
    next_register = used
    for (t, h, w), counts, track, pose in zip(shapes, frame_counts, tracks, poses):
        rows, cols = h // 2, w // 2
        length = t * rows * cols
        visual = img[cursor:cursor + length].reshape(t, rows * cols)
        cursor += length
        _, K, times, size, lens = track
        times = (times - time_origin).float()
        starts = torch.tensor([0, *counts[:-1]], device=device).cumsum(0)
        singles = torch.arange(0, t, 5, device=device)
        single_frames = starts[singles]
        cam_rows.append(visual[singles].flatten())
        rays.append(_ray_frames(pose[single_frames], K[single_frames], size, (rows, cols), lens, single_frames))
        cam_times.append(times[single_frames].repeat_interleave(rows * cols))
        if camera_encoding == 'rice':
            patch_coords.append(_centered_coords((rows, cols), (rows, cols), device).repeat(len(single_frames), 1))
        if t == 1:
            continue
        fours = torch.arange(t, device=device)[torch.arange(t, device=device) % 5 != 0]
        frame_ids = (starts[fours, None] + torch.arange(4, device=device)).flatten()
        source_rows = visual[fours]
        if rice_dense_registers:
            grid = (rows, cols)
            sources = source_rows[:, None, :].expand(-1, 4, -1).reshape(-1, 1)
            native = positions[0, source_rows]
            coords = native[:, None].expand(-1, 4, -1, -1).clone()
            offsets = torch.arange(4, device=device, dtype=coords.dtype) * (5.0 / 3.0)
            coords[..., 0] += offsets[None, :, None]
            reg_coords.append(coords.reshape(-1, 3))
        else:
            grid = (2, 2)
            cells = _register_cells(rows, cols, device)
            sources = source_rows[:, cells][:, None].expand(-1, 4, -1, -1).reshape(-1, cells.shape[1])
            reg_coords.append(_register_positions(positions[0, source_rows], rows, cols))
        reg_sources.append(sources)
        if camera_encoding == 'rice':
            patch_coords.append(_centered_coords((rows, cols), grid, device).repeat(len(frame_ids), 1))
        cam_rows.append(torch.arange(next_register, next_register + len(sources), device=device))
        next_register += len(sources)
        rays.append(_ray_frames(pose[frame_ids], K[frame_ids], size, grid, lens, frame_ids))
        cam_times.append(times[frame_ids].repeat_interleave(grid[0] * grid[1]))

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
                    torch.cat(rays)[order], torch.cat(cam_times)[order],
                    torch.cat(patch_coords)[order] if patch_coords else None)
