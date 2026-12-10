"""Calibrated Pi3X reference-only reconstruction and forward warping onto target cameras."""
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F


_PRIOR = Path(__file__).resolve().parents[2] / "worldgen/experiments/pi3x_360_2_20261125"
DEFAULT_PI3X_REPO = _PRIOR / "vendor/Pi3"
DEFAULT_PI3X_CHECKPOINT = _PRIOR / "weights/model.safetensors"


def _depth_scale(predicted_c2w, reference_c2w):
    """Convert Pi3X depth units to the known camera gauge with reference baselines only."""
    predicted = torch.pdist(predicted_c2w[:, :3, 3].contiguous())
    reference = torch.pdist(reference_c2w[:, :3, 3].contiguous())
    # Short baselines are especially sensitive to pose error.
    if reference.numel():
        usable = (reference > reference.max() * 1e-3) & (predicted > 1e-8) & torch.isfinite(predicted)
        if usable.any():
            return (reference[usable] / predicted[usable]).median(), "reference_baselines"
    # A single view or pure rotation provides no metric-to-SfM scale constraint.
    return reference_c2w.new_tensor(1.), "native_pi3x_units"


ALIGNMENT_MODES = ("calibrated_depth", "sim3_centers", "sim3_oriented")


def _proper_rotation(matrix):
    left, _, right = torch.linalg.svd(matrix)
    signs = matrix.new_ones(3)
    signs[-1] = torch.linalg.det(left @ right).sign()
    return (left * signs) @ right


def _fit_camera_similarity(predicted_c2w, reference_c2w, use_orientations=False):
    """Fit Pi3X world to calibrated world, with an orientation fallback on a line."""
    pred, ref = predicted_c2w.double(), reference_c2w.double()
    a, b = pred[:, :3, 3], ref[:, :3, 3]
    ac, bc = a - a.mean(0), b - b.mean(0)
    mode = "sim3_centers"
    if use_orientations or min(torch.linalg.matrix_rank(ac), torch.linalg.matrix_rank(bc)) < 2:
        rotation = _proper_rotation((ref[:, :3, :3] @ pred[:, :3, :3].mT).sum(0))
        mode = "sim3_oriented" if use_orientations else "sim3_oriented_fallback"
    else:
        rotation = _proper_rotation(bc.T @ ac)
    rotated = ac @ rotation.T
    variance = ac.square().sum()
    scale = (rotated * bc).sum() / variance.clamp_min(1e-16)
    if not torch.isfinite(scale) or scale <= 1e-8:
        scale = scale.new_tensor(1.)
        mode += "_native_scale"
    translation = b.mean(0) - scale * (rotation @ a.mean(0))
    return scale, rotation, translation, mode


def _relative_pose_errors(predicted_c2w, reference_c2w, scale, scale_source):
    """Score non-anchor cameras in their respective first camera's coordinate frame."""
    metrics = dict(relative_rotation_mean_deg=None, relative_rotation_max_deg=None,
                   center_vector_relative_rms=None)
    if len(reference_c2w) < 2 or not torch.isfinite(predicted_c2w).all():
        return metrics
    pred, ref = predicted_c2w.double(), reference_c2w.double()
    pred_rot = pred[0, :3, :3].T @ pred[1:, :3, :3]
    ref_rot = ref[0, :3, :3].T @ ref[1:, :3, :3]
    delta = pred_rot.transpose(-2, -1) @ ref_rot
    skew = delta - delta.transpose(-2, -1)
    sin_twice = torch.linalg.vector_norm(skew[:, [2, 0, 1], [1, 2, 0]], dim=-1)
    cos_twice = delta.diagonal(dim1=-2, dim2=-1).sum(-1) - 1
    angles = torch.atan2(sin_twice, cos_twice).rad2deg()
    metrics.update(relative_rotation_mean_deg=float(angles.mean()), relative_rotation_max_deg=float(angles.max()))
    if scale_source == "reference_baselines":
        # Both RMS quantities use the same N-1 vectors, so their ratio equals the norm ratio.
        pred_centers = (pred[1:, :3, 3] - pred[0, :3, 3]) @ pred[0, :3, :3]
        ref_centers = (ref[1:, :3, 3] - ref[0, :3, 3]) @ ref[0, :3, :3]
        metrics["center_vector_relative_rms"] = float(torch.linalg.vector_norm(scale * pred_centers - ref_centers)
                                                      / torch.linalg.vector_norm(ref_centers))
    return metrics


def _unproject(depth, intrinsics, c2w):
    """Unproject per-reference Z with the supplied K and camera-to-world transforms."""
    h, w = depth.shape[-2:]
    y, x = torch.meshgrid(torch.arange(h, device=depth.device, dtype=depth.dtype) + .5,
                          torch.arange(w, device=depth.device, dtype=depth.dtype) + .5, indexing="ij")
    pixels = torch.stack((x, y, torch.ones_like(x))).reshape(3, -1)
    rays = torch.linalg.solve(intrinsics, pixels.expand(len(depth), -1, -1))
    world = c2w[:, :3, :3] @ (rays * depth.reshape(len(depth), 1, -1)) + c2w[:, :3, 3:4]
    return world.transpose(1, 2).reshape(len(depth), h, w, 3)


def _render_frame(points, colors, c2w, K, height, width):
    """Nearest-depth 3x3 point splats, deterministic at equal depths, with gray holes."""
    camera = (points - c2w[:3, 3]) @ c2w[:3, :3]
    projected = camera @ K.T
    z = camera[:, 2]
    uv = projected[:, :2] / projected[:, 2:]
    # One extra pixel of border allows an off-screen splat to cover the first/last pixel.
    visible = (z > 1e-6) & (uv[:, 0] >= -1) & (uv[:, 0] < width + 1)
    visible &= (uv[:, 1] >= -1) & (uv[:, 1] < height + 1)
    ids = visible.nonzero(as_tuple=True)[0]
    xy = uv[ids].floor().long() + 1
    ph, pw = height + 2, width + 2
    bins = xy[:, 1] * pw + xy[:, 0]
    zbuf = points.new_full((ph * pw,), float("inf"))
    zbuf.scatter_reduce_(0, bins, z[ids], reduce="amin")
    nearest = z[ids] == zbuf[bins]
    source = torch.full((ph * pw,), len(points), dtype=torch.long, device=points.device)
    source.scatter_reduce_(0, bins[nearest], ids[nearest], reduce="amin")

    # The nearest of a 3x3 set of per-pixel minima is the exact splat z-buffer.
    center_z = zbuf.reshape(ph, pw)[1:-1, 1:-1]
    neg_z, locations = F.max_pool2d(-zbuf.reshape(1, ph, pw), 3, stride=1, return_indices=True)
    center_source = source.reshape(ph, pw)[1:-1, 1:-1]
    winner = torch.where(center_z == -neg_z[0], center_source, source[locations[0]])
    covered = winner != len(points)
    pixels = colors.new_full((height, width, 3), 128)
    pixels[covered] = colors[winner[covered]]
    return pixels, covered


def _camera(track, device):
    if track.get("camera_model", "pinhole") not in ("pinhole", "simple_pinhole"):
        raise ValueError("Pi3X reference warping requires rectified pinhole images and calibrations")
    K = torch.as_tensor(track["K"], device=device, dtype=torch.float32)
    c2w = torch.as_tensor(track["c2w"], device=device, dtype=torch.float64)
    if (K.ndim != 3 or K.shape != (len(c2w), 3, 3) or c2w.shape[1:] != (4, 4)
            or not len(c2w) or not torch.isfinite(K).all() or not torch.isfinite(c2w).all()):
        raise ValueError("Expected one finite pixel K and OpenCV c2w per frame")
    return K, c2w


class Pi3XWarpRenderer:
    """Frozen, lazily loaded reference point predictor shared across samples."""
    def __init__(self, repo=DEFAULT_PI3X_REPO, checkpoint=DEFAULT_PI3X_CHECKPOINT, device="cuda",
                 alignment="calibrated_depth"):
        self.repo = Path(repo)
        self.checkpoint = Path(checkpoint)
        self.device = torch.device(device)
        if alignment not in ALIGNMENT_MODES:
            raise ValueError(f"Unknown Pi3X alignment: {alignment}")
        self.alignment = alignment
        self.model = None
        self.last_stats = {}

    def _load(self):
        if self.model is None:
            if not (self.repo / "pi3/models/pi3x.py").is_file() or not self.checkpoint.is_file():
                raise FileNotFoundError(f"Pi3X repository or weights unavailable: {self.repo}, {self.checkpoint}")
            if str(self.repo.resolve()) not in sys.path:
                sys.path.insert(0, str(self.repo.resolve()))
            from pi3.models.pi3x import Pi3X
            from safetensors.torch import load_file

            # Initializing a frozen auxiliary model must not consume the trainer's noise stream.
            with torch.random.fork_rng(devices=[]):
                model = Pi3X(use_multimodal=True)
            model.load_state_dict(load_file(str(self.checkpoint), device="cpu"), strict=True, assign=True)
            self.model = model.eval().requires_grad_(False)
        return self.model.to(self.device)

    def offload(self):
        if self.model is not None:
            self.model.to("cpu")

    @torch.inference_mode()
    def render(self, images, reference_tracks, target_track):
        """Return one PIL RGB image for each supplied target pose. No target RGB is accepted."""
        if not images or len(images) != len(reference_tracks):
            raise ValueError("Expected at least one reference image and one matching track per image")
        model = self._load()
        from pi3.utils.geometry import depth_normal_edge

        h0, w0 = reference_tracks[0]["size"]
        # Pi3X embeds 14x14 patches. Bound the joint attention size for high-res sources.
        shrink = min(1., (672 * 378 / (w0 * h0)) ** .5)
        width = max(14, 14 * round(w0 * shrink / 14))
        height = max(14, 14 * round(h0 * shrink / 14))
        rgb, ref_K, ref_poses = [], [], []
        for image, track in zip(images, reference_tracks):
            K, pose = _camera(track, self.device)
            h, w = track["size"]
            if image.size != (w, h) or len(pose) != 1:
                raise ValueError("Reference RGB must match its single-frame camera calibration")
            resized = image.convert("RGB").resize((width, height), Image.Resampling.LANCZOS)
            rgb.append(np.asarray(resized))
            K = K[0].clone()
            K[0] *= width / w
            K[1] *= height / h
            ref_K.append(K)
            ref_poses.append(pose[0])

        K = torch.stack(ref_K)
        poses = torch.stack(ref_poses)
        target_K, target_poses = _camera(target_track, self.device)
        # Subtract in double precision before sending coordinates through the FP32 predictor.
        origin = poses[0, :3, 3].clone()
        poses[:, :3, 3] -= origin
        target_poses = target_poses.clone()
        target_poses[:, :3, 3] -= origin
        poses, target_poses = poses.float(), target_poses.float()

        colors = torch.from_numpy(np.stack(rgb)).to(self.device)
        x = colors.permute(0, 3, 1, 2).float().div_(255).unsqueeze(0)
        enabled = torch.ones((1, len(images)), dtype=torch.bool, device=self.device)
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
            pred = model(x, poses=poses[None], intrinsics=K[None], with_prior=True,
                         mask_add_pose=enabled.clone(), mask_add_ray=enabled, mask_add_depth=~enabled)
        with torch.autocast(self.device.type, enabled=False):
            local = pred["local_points"][0].float()
            depth = local[..., 2]
            valid = torch.isfinite(local).all(-1) & (depth > 0) & (pred["conf"][0, ..., 0].sigmoid() > .1)
            valid = valid & ~depth_normal_edge(local, rtol=.03, mask=valid)
            predicted_poses = pred["camera_poses"][0].float()
            scale, scale_source = _depth_scale(predicted_poses, poses)
            pose_errors = _relative_pose_errors(predicted_poses, poses, scale, scale_source)
            baseline_relative_rms = None
            alignment_stats = dict(alignment=self.alignment)
            if self.alignment == "calibrated_depth":
                points = _unproject(depth * scale, K, poses)[valid]
            else:
                if not torch.isfinite(predicted_poses).all():
                    raise ValueError("Nonfinite Pi3X camera poses prevent similarity alignment")
                scale, rotation, translation, scale_source = _fit_camera_similarity(
                    predicted_poses, poses, use_orientations=self.alignment == "sim3_oriented")
                world = pred["points"][0].float()
                valid = valid & torch.isfinite(world).all(-1)
                points = scale.float() * (world[valid] @ rotation.float().T) + translation.float()
                aligned = predicted_poses.double().clone()
                aligned[:, :3, :3] = rotation @ aligned[:, :3, :3]
                aligned[:, :3, 3] = scale * (aligned[:, :3, 3] @ rotation.T) + translation
                relative = aligned[:, :3, :3].mT @ poses[:, :3, :3].double()
                angles = ((relative.diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2).clamp(-1, 1).acos().rad2deg()
                centers = poses[:, :3, 3].double()
                spread = torch.linalg.vector_norm(centers - centers.mean(0))
                residual = torch.linalg.vector_norm(aligned[:, :3, 3] - centers)
                alignment_stats.update(applied_alignment=scale_source,
                                       aligned_rotation_mean_deg=float(angles.mean()),
                                       aligned_rotation_max_deg=float(angles.max()),
                                       aligned_center_relative_rms=float(residual / spread) if spread > 0 else None)
            if len(poses) > 1:
                observed = torch.pdist(poses[:, :3, 3].contiguous())
                if observed.norm() > 0:
                    estimated = torch.pdist(predicted_poses[:, :3, 3].contiguous()) * scale
                    baseline_relative_rms = float(torch.linalg.vector_norm(estimated - observed) / observed.norm())
            colors = colors[valid]
            del pred, local, x
            th, tw = target_track["size"]
            frames, counts = [], []
            for pose, intrinsics in zip(target_poses, target_K):
                pixels, covered = _render_frame(points, colors, pose, intrinsics, th, tw)
                frames.append(Image.fromarray(pixels.cpu().numpy()))
                counts.append(covered.sum())
        coverage = (torch.stack(counts).float() / (th * tw)).cpu().tolist()
        self.last_stats = dict(source_images=len(images), valid_points=len(points),
                               depth_scale=float(scale), scale_source=scale_source,
                               frame_coverage=coverage, mean_coverage=sum(coverage) / len(coverage),
                               valid_points_per_reference=valid.flatten(1).sum(1).cpu().tolist(),
                               baseline_relative_rms=baseline_relative_rms, **pose_errors, **alignment_stats)
        return frames
