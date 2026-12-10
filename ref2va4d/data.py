"""Load posed Ref2VA observations. Camera tracks are indexed by decoded source frame."""

import json
from pathlib import Path

import av
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


def _json(path):
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def _canvas(source_size, target_size):
    """Cover resize followed by an integer center crop, using ViewNeXt's pixel convention."""
    width, height = source_size
    if target_size is None:
        return source_size, (0, 0, width, height), np.eye(3)
    out_w, out_h = target_size
    scale = max(out_w / width, out_h / height)
    new_w = max(out_w, round(width * scale))
    new_h = max(out_h, round(height * scale))
    left, top = (new_w - out_w) // 2, (new_h - out_h) // 2
    transform = np.array([[new_w / width, 0, -left], [0, new_h / height, -top], [0, 0, 1]])
    return (new_w, new_h), (left, top, left + out_w, top + out_h), transform


def _read_video(path, limit, target_size, requested):
    """Decode in presentation order. Sample the nearest frame on a 24 Hz media clock.

    Explicit indices override media-clock sampling; scene_time always comes from annotations.
    """
    if requested is not None:
        if not isinstance(requested, list) or not requested or any(type(i) is not int or i < 0 for i in requested):
            raise ValueError(f"{path}: frame_indices must be a nonempty list of zero-based source frame indices")
        requested = requested[:limit]
        wanted = set(requested)

    output, indices = [], []
    source_size = None
    with av.open(str(path)) as container:
        stream = next(iter(container.streams.video), None)
        if stream is None:
            raise ValueError(f"{path}: missing video stream")
        if requested is None and stream.average_rate:
            last_duration = 1 / float(stream.average_rate)
        else:
            last_duration = 1 / 24

        def convert(frame):
            image = frame.to_image().convert("RGB")
            if target_size is not None and target_size != image.size:
                size, box, _ = _canvas(image.size, target_size)
                image = image.resize(size, Image.Resampling.LANCZOS).crop(box)
            return image

        selected = {}
        prev = None
        for i, frame in enumerate(container.decode(stream)):
            size = (frame.width, frame.height)
            if source_size is None:
                source_size = size
            if size != source_size:
                raise ValueError(f"{path}: variable source dimensions require separate calibration tracks")
            if requested is not None:
                if i in wanted:
                    selected[i] = convert(frame)
                if len(selected) == len(wanted):
                    break
                continue

            if frame.pts is None:
                raise ValueError(f"{path}: missing media PTS; provide explicit frame_indices")
            timestamp = float(frame.pts * stream.time_base)
            if prev is None:
                origin = timestamp
            else:
                if timestamp <= prev_time:
                    raise ValueError(f"{path}: non-increasing media PTS; provide explicit frame_indices")
                last_duration = timestamp - prev_time
                boundary = (prev_time + timestamp) / 2 - origin
                if len(output) / 24 < boundary - 1e-9:
                    image = convert(prev)
                    while len(output) < limit and len(output) / 24 < boundary - 1e-9:
                        indices.append(i - 1)
                        output.append(image)
                    if len(output) == limit:
                        break
            prev, prev_time = frame, timestamp

        if requested is not None:
            missing = wanted.difference(selected)
            if missing:
                raise ValueError(f"{path}: source frame {min(missing)} was not decoded")
            output, indices = [selected[i] for i in requested], requested
        elif prev is not None and len(output) < limit:
            if getattr(prev, "duration", 0):
                last_duration = float(prev.duration * stream.time_base)
            end = prev_time + last_duration - origin
            image = convert(prev)
            while len(output) < limit and len(output) / 24 < end - 1e-9:
                output.append(image)
                indices.append(i)

    # Both target and reference video VAEs consume 17n+5 RGB frames.
    length = 5 + 17 * ((len(output) - 5) // 17)
    if length < 22:
        raise ValueError(f"{path}: need at least 22 sampled frames for Ref2VA video, got {len(output)}")
    return output[:length], indices[:length], source_size


def _camera_model(camera, label):
    # K and lens parameters must describe the RGB that is actually decoded.
    # A rectified RGB uses its rectified K, irrespective of the original lens.
    model = str(camera.get("camera_model", "pinhole")).lower()
    if "undistorted" in camera and type(camera["undistorted"]) is not bool:
        raise ValueError(f"{label}: undistorted must be a boolean")
    if camera.get("undistorted") or model in ("pinhole", "simple_pinhole"):
        if not camera.get("undistorted") and (
                "ray_lut" in camera or np.any(np.asarray(camera.get("distortion", [])) != 0)):
            raise ValueError(f"{label}: specify camera_model for calibrated distorted RGB")
        return "pinhole"
    if model not in ("opencv_fisheye", "ray_lut"):
        raise ValueError(f"{label}: unsupported camera_model {model!r}")
    return model


def _lens_fields(camera, model, root, indices, nframes, source_size, pixel_transform, label):
    if model == "pinhole":
        return {}
    if model == "opencv_fisheye":
        coeff = np.asarray(camera.get("distortion"), dtype=np.float64)
        if coeff.shape == (4,):
            coeff = np.broadcast_to(coeff, (nframes, 4))
        if coeff.shape != (nframes, 4) or not np.isfinite(coeff).all():
            raise ValueError(f"{label}: opencv_fisheye needs finite [k1,k2,k3,k4] or one row per frame")
        # Coefficients operate in normalized camera coordinates and survive resize/crop unchanged.
        return {"camera_model": model, "distortion": torch.from_numpy(coeff[indices])}

    lut = camera.get("ray_lut")
    if isinstance(lut, str):
        if Path(lut).suffix.lower() != ".npy":
            raise ValueError(f"{label}: ray_lut file must be a numeric .npy array")
        lut = np.load(root / lut, mmap_mode="c", allow_pickle=False)
    lut = np.asarray(lut)
    if lut.ndim not in (3, 4) or lut.shape[-1] != 3 or not np.issubdtype(lut.dtype, np.floating):
        raise ValueError(f"{label}: ray_lut must be floating [H,W,3] or [frames,H,W,3]")
    if lut.ndim == 4:
        if lut.shape[0] != nframes:
            raise ValueError(f"{label}: ray_lut needs one map per source frame")
        lut = lut[indices]
    source_from_canvas = np.linalg.inv(pixel_transform)
    if "ray_lut_from_canvas" in camera:
        # On a source camera annotation this maps decoded source pixels into LUT pixels.
        lut_from_source = np.asarray(camera["ray_lut_from_canvas"], dtype=np.float64)
        if (lut_from_source.shape != (3, 3) or not np.isfinite(lut_from_source).all()
                or not np.allclose(lut_from_source[2], [0, 0, 1])
                or abs(np.linalg.det(lut_from_source[:2, :2])) < 1e-12):
            raise ValueError(f"{label}: ray_lut_from_canvas must be a finite, nonsingular pixel affine")
        lut_from_canvas = lut_from_source @ source_from_canvas
    else:
        if lut.shape[-3:-1] != source_size[::-1]:
            raise ValueError(f"{label}: a differently sized ray_lut needs an explicit ray_lut_from_canvas")
        lut_from_canvas = source_from_canvas
    return {"camera_model": model, "ray_lut": torch.from_numpy(np.asarray(lut, dtype=np.float32)),
            "ray_lut_from_canvas": torch.from_numpy(lut_from_canvas)}


def load_camera_track(camera, root=".", indices=None, source_size=None, canvas_size=None,
                      label="camera", is_image=False):
    """Read a target or reference camera for inference without opening any RGB.

    Relative JSON/.npy paths use root; sizes here are (width, height). If no
    indices are supplied, keep all source timestamps in their original order.
    Supply canvas_size when applying the training cover-resize and center crop.
    """
    root = Path(root)
    if isinstance(camera, (str, Path)):
        camera = _json(root / camera)
    if not isinstance(camera, dict):
        raise ValueError(f"{label}: camera must be an object or a path to a camera JSON")
    times = np.atleast_1d(np.asarray(camera["scene_time"], dtype=np.float64))
    if times.ndim != 1 or not np.isfinite(times).all() or (is_image and len(times) != 1):
        raise ValueError(f"{label}: scene_time must contain one finite timestamp per source frame")
    if source_size is None:
        source_size = camera.get("size")
        if source_size is None:
            raise ValueError(f"{label}: provide camera.size or source_size in (width,height) order")
    source_size = tuple(source_size)
    if len(source_size) != 2 or min(source_size) <= 0:
        raise ValueError(f"{label}: expected positive source image dimensions")
    if indices is None:
        indices = np.arange(len(times))
    indices = np.asarray(indices)
    if indices.ndim != 1 or not indices.size or not np.issubdtype(indices.dtype, np.integer) or indices.min() < 0:
        raise ValueError(f"{label}: indices must contain nonnegative integer source frame indices")
    indices = indices.tolist()
    if max(indices) >= len(times):
        raise ValueError(f"{label}: missing timestamp for decoded frame {max(indices)}")
    if "size" in camera and tuple(camera["size"]) != source_size:
        raise ValueError(f"{label}: camera size must equal decoded source (width, height) {source_size}")
    model = _camera_model(camera, label)
    matrices = {}
    for name, dim in (("K", 3), ("c2w", 4)):
        raw = np.eye(3) if model == "ray_lut" and name == "K" and name not in camera else camera[name]
        value = np.asarray(raw, dtype=np.float64)
        if value.shape == (dim, dim):
            value = np.broadcast_to(value, (len(times), dim, dim))
        if value.shape != (len(times), dim, dim):
            raise ValueError(f"{label}: {name} must be {dim}x{dim} or one matrix per source timestamp")
        matrices[name] = value[indices]
        if not np.isfinite(matrices[name]).all():
            raise ValueError(f"{label}: nonfinite {name}")
    K, c2w = matrices["K"], matrices["c2w"]
    if np.any(K[:, 0, 0] <= 0) or np.any(K[:, 1, 1] <= 0) or not np.allclose(K[:, 2], [0, 0, 1]):
        raise ValueError(f"{label}: expected positive focal lengths and pixel-space OpenCV intrinsics")
    rotation = c2w[:, :3, :3]
    if (not np.allclose(c2w[:, 3], [0, 0, 0, 1])
            or not np.allclose(rotation.transpose(0, 2, 1) @ rotation, np.eye(3), atol=2e-3)
            or not np.allclose(np.linalg.det(rotation), 1, atol=2e-3)):
        raise ValueError(f"{label}: expected rigid OpenCV camera-to-world transforms")
    width, height = canvas_size or source_size
    _, _, pixel_transform = _canvas(source_size, canvas_size)
    track = {
        "K": torch.from_numpy(pixel_transform @ K),
        "c2w": torch.from_numpy(c2w),
        "scene_time": torch.from_numpy(times[indices]),
        "size": (height, width),
        "frame_indices": torch.tensor(indices, dtype=torch.long),
    }
    track.update(_lens_fields(camera, model, root, indices, len(times), source_size, pixel_transform, label))
    return track


# Preserve the original loader name for code that imported it directly.
_track = load_camera_track


class Ref2VA4DDataset(Dataset):
    """Return target/reference RGB plus aligned camera tracks in shared scene units.

    Camera JSON fields: K (3x3), c2w (4x4), scene_time (seconds). Matrices may
    be fixed or per source frame. Relative paths use the dataset root. Optional
    camera.size is [source_width, source_height]. Time may be equal across views.

    Omit camera_model for a pinhole camera. For raw OpenCV fisheye RGB use
    camera_model="opencv_fisheye" and distortion=[k1,k2,k3,k4] (or [T,4]).
    For other central cameras, camera_model="ray_lut" reads ray_lut as an array
    or a dataset-root-relative .npy of camera-local directions (x right, y down,
    z forward) at integer pixel centers. A fixed [H,W,3] table is shared across
    the stream; [T,H,W,3] follows decoded frame indices. K is optional with a LUT.
    ray_lut_from_canvas optionally maps decoded source pixels into LUT pixels.
    For rectified RGB, set undistorted=true and supply the rectified K.
    """

    def __init__(self, metadata_path, *, root=None, height=480, width=832, num_frames=124):
        self.metadata_path = Path(metadata_path)
        self.root = Path(root) if root is not None else self.metadata_path.parent
        if min(height, width) < 64 or height % 32 or width % 32:
            raise ValueError("target height and width must be multiples of 32 and at least 64 for the 2x2 register grid")
        if num_frames < 22 or num_frames % 17 != 5:
            raise ValueError("num_frames must be 17n+5 with n>=1 (22, 39, 56, ...)")
        self.canvas = (width, height)
        self.num_frames = num_frames
        self.rows = _json(self.metadata_path)
        if not isinstance(self.rows, list) or not self.rows:
            raise ValueError(f"{self.metadata_path}: expected a nonempty list of training samples")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        if not isinstance(row.get("prompt"), str):
            raise ValueError(f"sample {index}: prompt must be a string")
        path = self.root / row["video"]
        video, indices, size = _read_video(path, self.num_frames, self.canvas, row.get("frame_indices"))
        target = load_camera_track(row["camera"], self.root, indices, size, self.canvas, path, False)
        references, ref_tracks = [], []
        if not isinstance(row.get("references"), list) or not row["references"]:
            raise ValueError(f"sample {index}: expected at least one posed reference")
        for ref in row["references"]:
            kind = ref["type"]
            if kind not in ("image", "video"):
                raise ValueError(f"sample {index}: expected an image or video reference; got {kind!r}")
            path = self.root / ref[kind]
            if kind == "image":
                with Image.open(path) as image:
                    visual = image.convert("RGB")
                    size = visual.size
                indices = [0]
            else:
                visual, indices, size = _read_video(path, len(video), None, ref.get("frame_indices"))
            references.append({"type": kind, kind: visual})
            ref_tracks.append(load_camera_track(ref["camera"], self.root, indices, size, None, path, kind == "image"))
        geometry = {"references": ref_tracks, "target": target}
        if "near_depth" in row:
            near_depth = float(row["near_depth"])
            if not np.isfinite(near_depth) or near_depth <= 0:
                raise ValueError(f"sample {index}: near_depth must be finite and positive")
            geometry["near_depth"] = near_depth
        return {
            "prompt": row["prompt"],
            "video": video,
            "references": references,
            "scene_geometry": geometry,
        }
