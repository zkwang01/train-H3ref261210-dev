"""LoopMap reference depth reprojected with calibrated training cameras."""
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import torch

from .pi3x_warp import DEFAULT_PI3X_REPO, _camera, _depth_scale, _render_frame, _unproject


class LoopMapWarpRenderer:
    """Frozen reconstruction from reference RGB, followed by calibrated point splatting."""

    def __init__(self, repo, checkpoint, device="cuda"):
        self.repo = Path(repo)
        self.checkpoint = Path(checkpoint)
        self.device = torch.device(device)
        self.mapper = None
        self.last_stats = {}

    def _load(self):
        if self.mapper is None:
            if not (self.repo / "loopmap/inference.py").is_file() or not self.checkpoint.is_file():
                raise FileNotFoundError(f"LoopMap repository or weights unavailable: {self.repo}, {self.checkpoint}")
            sys.path[:0] = [str(self.repo.resolve()), str(DEFAULT_PI3X_REPO.resolve())]
            from loopmap import LoopMapper

            with torch.random.fork_rng(devices=[]):
                self.mapper = LoopMapper.from_checkpoint(self.checkpoint, device=self.device)
        self.mapper.model.to(self.device)
        return self.mapper

    def offload(self):
        if self.mapper is not None:
            self.mapper.model.to("cpu")

    @torch.inference_mode()
    def render(self, images, reference_tracks, target_track):
        if not images or len(images) != len(reference_tracks):
            raise ValueError("Expected at least one posed reference image")
        mapper = self._load()
        from loopmap.inference import inference_size_hw
        from pi3.utils.geometry import depth_normal_edge

        height, width = inference_size_hw(*reference_tracks[0]["size"])
        colors, intrinsics, poses = [], [], []
        for image, track in zip(images, reference_tracks, strict=True):
            k, c2w = _camera(track, self.device)
            source_h, source_w = track["size"]
            if image.size != (source_w, source_h) or len(c2w) != 1:
                raise ValueError("Reference RGB must match its single-frame camera calibration")
            colors.append(np.asarray(image.convert("RGB").resize((width, height), Image.Resampling.BICUBIC)))
            k = k[0].clone()
            k[0] *= width / source_w
            k[1] *= height / source_h
            intrinsics.append(k)
            poses.append(c2w[0])

        rgb = torch.from_numpy(np.stack(colors)).to(self.device)
        k = torch.stack(intrinsics)
        reference = torch.stack(poses)
        target_k, target = _camera(target_track, self.device)
        origin = reference[0, :3, 3].clone()
        reference[:, :3, 3] -= origin
        target = target.clone()
        target[:, :3, 3] -= origin
        reference, target = reference.float(), target.float()

        result = mapper.loop(rgb.permute(0, 3, 1, 2).contiguous().float().div_(255))
        prediction = result.primary
        if prediction is None or prediction.depth.shape != (len(images), height, width):
            raise RuntimeError("LoopMap returned no depth at the expected reference resolution")
        depth = prediction.depth.float()
        scale, scale_source = _depth_scale(prediction.camera_to_world.float(), reference)
        if scale_source == "native_pi3x_units":
            scale_source = "native_loopmap_units"
        points = _unproject(depth * scale, k, reference)
        local = ((points - reference[:, None, None, :3, 3]).reshape(len(images), -1, 3)
                 @ reference[:, :3, :3]).reshape_as(points)
        valid = torch.isfinite(local).all(-1) & (depth > 0)
        valid &= ~depth_normal_edge(local, rtol=.03, mask=valid)
        points, rgb = points[valid], rgb[valid]

        th, tw = target_track["size"]
        frames, coverage = [], []
        for pose, k in zip(target, target_k, strict=True):
            pixels, covered = _render_frame(points, rgb, pose, k, th, tw)
            frames.append(Image.fromarray(pixels.cpu().numpy()))
            coverage.append(covered.sum())
        mean_coverage = float(torch.stack(coverage).float().mean() / (th * tw))
        self.last_stats = dict(mean_coverage=mean_coverage, scale_source=scale_source,
                               loop_steps=result.executed_steps)
        return frames
