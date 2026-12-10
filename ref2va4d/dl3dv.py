"""Static DL3DV JPEG shards with posed, disjoint reference and target views."""

import io
import json
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from .data import _canvas, load_camera_track


def _view_indices(length, frames, references, rng):
    """Use the L4G video sampler's strided clip, 40-frame margin and stratified contexts."""
    strides = [s for s in (1, 2, 3) if (frames - 1) * s < length]
    stride = rng.choice(strides)
    start = rng.randrange(length - (frames - 1) * stride)
    targets = list(range(start, start + frames * stride, stride))
    window = range(max(0, start - 40), min(length, targets[-1] + 41))
    pool = sorted(set(window).difference(targets))
    refs = [pool[rng.randrange(i * len(pool) // references, (i + 1) * len(pool) // references)]
            for i in range(references)]
    return refs, targets


def _load_cpu_images(images, indices, canvas, key):
    visuals = {}
    source_size = None
    for i in indices:
        with Image.open(io.BytesIO(images[i].numpy().tobytes())) as image:
            if source_size is None:
                source_size = image.size
                size, crop, _ = _canvas(source_size, canvas)
            if image.size != source_size:
                raise ValueError(f"{key}: frame sizes vary")
            visuals[i] = image.convert("RGB").resize(size, Image.Resampling.LANCZOS).crop(crop)

    return visuals, source_size


def _load_cuda_images(images, indices, canvas, key, device):
    """Batch nvJPEG and antialiased bicubic cover resize; hand PIL RGB to Ref2VA."""
    from torchvision.io import ImageReadMode, decode_jpeg

    visuals = {}
    source_size = None
    # Eight full HD frames require ~190 MiB in float32 before resampling.
    for start in range(0, len(indices), 8):
        chunk = indices[start:start + 8]
        decoded = decode_jpeg([images[i] for i in chunk], mode=ImageReadMode.RGB, device=device)
        for frame in decoded:
            frame_size = (frame.shape[-1], frame.shape[-2])
            if source_size is None:
                source_size = frame_size
                size, box, _ = _canvas(source_size, canvas)
            if frame_size != source_size:
                raise ValueError(f"{key}: frame sizes vary")
        batch = torch.stack(decoded).float()
        resized = torch.nn.functional.interpolate(batch, size=(size[1], size[0]), mode="bicubic",
                                                  align_corners=False, antialias=True)
        left, top, right, bottom = box
        resized = resized[:, :, top:bottom, left:right].round().clamp_(0, 255).to(torch.uint8)
        rgb = resized.permute(0, 2, 3, 1).contiguous().cpu().numpy()
        visuals.update((i, Image.fromarray(array)) for i, array in zip(chunk, rgb))
    return visuals, source_size


class StaticDL3DVDataset(Dataset):
    """Read the training split. Each epoch shuffles scenes and draws new views."""

    def __init__(self, root, *, height=352, width=640, num_frames=73, seed=0, samples_per_epoch=None,
                 image_device="cpu", max_image_refs=6):
        if max_image_refs < 1:
            raise ValueError("max_image_refs must be positive")
        self.max_image_refs = max_image_refs
        self.root = Path(root) / "train"
        with (self.root / "index.json").open() as f:
            self.entries = list(json.load(f).items())
        self.canvas = (width, height)
        self.image_device = torch.device(image_device)
        if self.image_device.type not in ("cuda", "cpu"):
            raise ValueError("image_device must be cpu or a CUDA device")
        if num_frames < 22 or num_frames % 17 != 5:
            raise ValueError("DL3DV target length must be 17n+5 with n>=1")
        self.num_frames = num_frames
        self.seed = seed
        self.count = len(self.entries) if samples_per_epoch is None else samples_per_epoch
        if min(width, height) < 64 or height % 32 or width % 32:
            raise ValueError("height and width must be multiples of 32 and at least 64")
        if self.count < 1 or num_frames < 2 or not self.entries:
            raise ValueError("expected a nonempty training split, positive sample count, and at least two frames")
        self.set_epoch(0)

    def set_epoch(self, epoch):
        self.epoch = epoch
        self.order = list(range(len(self.entries)))
        random.Random(f"dl3dv/{self.seed}/{epoch}").shuffle(self.order)

    def __len__(self):
        return self.count

    def __getitem__(self, index):
        if not 0 <= index < self.count:
            raise IndexError(index)
        rng = random.Random(f"dl3dv/{self.seed}/{self.epoch}/{index}")
        for offset in range(len(self.entries)):
            key, shard = self.entries[self.order[(index + offset) % len(self.entries)]]
            entries = torch.load(self.root / shard, map_location="cpu", weights_only=True, mmap=True)
            scene = next((entry for entry in entries if entry["key"] == key), None)
            if scene is None:
                raise ValueError(f"{shard}: index points to missing scene {key}")
            n = len(scene["images"])
            timestamps = scene["timestamps"].numpy()
            if timestamps.shape != (n,) or not np.isfinite(timestamps).all():
                raise ValueError(f"{key}: expected one finite source timestamp per image")
            # Sorted unique times preserve a single original JPEG/camera pair per timestamp.
            _, source_indices = np.unique(timestamps, return_index=True)
            available_refs = min(self.max_image_refs, len(source_indices) - self.num_frames)
            if available_refs >= 1:
                break
        else:
            raise ValueError(f"no scene has {self.num_frames + 1} distinct source timestamps")
        cameras = scene["cameras"].double().numpy()
        if cameras.shape != (n, 18):
            raise ValueError(f"{key}: expected [N,18] cameras for N images")
        num_refs = rng.randint(1, available_refs)
        refs, targets = _view_indices(len(source_indices), self.num_frames, num_refs, rng)
        refs = source_indices[refs].tolist()
        targets = source_indices[targets].tolist()
        if self.image_device.type == "cpu":
            visuals, source_size = _load_cpu_images(scene["images"], refs + targets, self.canvas, key)
        else:
            visuals, source_size = _load_cuda_images(scene["images"], refs + targets, self.canvas, key, self.image_device)

        width, height = source_size
        intrinsics = np.tile(np.eye(3), (n, 1, 1))
        intrinsics[:, 0, 0] = cameras[:, 0] * width
        intrinsics[:, 1, 1] = cameras[:, 1] * height
        intrinsics[:, 0, 2] = cameras[:, 2] * width
        intrinsics[:, 1, 2] = cameras[:, 3] * height
        w2c = np.tile(np.eye(4), (n, 1, 1))
        w2c[:, :3] = cameras[:, 6:].reshape(n, 3, 4)
        camera = dict(K=intrinsics, c2w=np.linalg.inv(w2c), scene_time=np.zeros(n))
        # The released 18-column packer filled columns 4:6 with zeros without saving
        # the source lens model. Only explicitly annotated shards carry calibration.
        for field in ("camera_model", "distortion", "ray_lut", "ray_lut_from_canvas", "undistorted"):
            if field in scene:
                camera[field] = scene[field]

        def track(indices):
            return load_camera_track(camera, self.root, indices, source_size, self.canvas, key, False)

        return dict(scene=key, prompt="A camera moves through a static scene.", video=[visuals[i] for i in targets],
                    references=[dict(type="image", image=visuals[i]) for i in refs],
                    scene_geometry=dict(references=[track([i]) for i in refs], target=track(targets)))
