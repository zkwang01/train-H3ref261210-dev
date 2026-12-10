"""Fixed RI3D Mip-NeRF 360 six-view inputs for the 124-frame v2 evaluation."""
import hashlib
import importlib.util
import json
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from PIL import Image


WORLDGEN = Path(os.environ.get("WORLDGEN_ROOT", Path(__file__).resolve().parents[1] / "worldgen"))
SPLIT = WORLDGEN / "evaluation_protocols/static_nvs_wide832_center480_v2/splits/mip360_6view.json"
BASELINES = WORLDGEN / "experiments/static_baselines_480_20261115"
SCORE_CROP = (176, 0, 656, 480)
SCENES = ("bicycle", "bonsai", "counter", "flowers", "garden", "kitchen", "room", "stump", "treehill")


@lru_cache(maxsize=None)
def _module(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _trajectory(case, registered, ordered_names, original):
    frames = np.arange(case["output_frames"])
    positions = np.asarray(case["keyframe_indices"])
    ids = case["keyframe_image_ids"]
    if positions[0] != 0 or positions[-1] != len(frames)-1 or np.any(np.diff(positions) <= 0):
        raise ValueError("Invalid frozen keyframe positions")
    key = [registered[ordered_names[i]] for i in ids]
    poses = np.stack([row["c2w"] for row in key])
    archive = Path(case["frozen_cameras_source"])
    if os.access(archive, os.R_OK):
        if hashlib.sha256(archive.read_bytes()).hexdigest() != case["frozen_cameras_sha256"]:
            raise ValueError("Frozen camera archive failed its checksum")
        with np.load(archive, allow_pickle=False) as arrays:
            np.testing.assert_array_equal(arrays["keyframe_indices"], positions)
            np.testing.assert_array_equal(arrays["keyframe_image_ids"], ids)
            result = arrays["target_c2w"]
        provenance = "frozen camera archive"
    else:
        # Reproduce the original Wan interpolation (including its small-angle branch).
        result = np.tile(np.eye(4), (len(frames), 1, 1))
        for j, (start, stop) in enumerate(zip(positions[:-1], positions[1:])):
            for frame in range(start, stop):
                weight = (frame-start)/(stop-start)
                q = original.quaternion_slerp(key[j]["c2w_quaternion"], key[j+1]["c2w_quaternion"], weight)
                result[frame, :3, :3] = original.quaternion_rotation(q)
        for axis in range(3):
            result[:, axis, 3] = np.interp(frames, positions, poses[:, axis, 3])
        result[positions] = poses
        # Archived conditioning includes independent checksums of the latent camera rows.
        latent = np.asarray([i for i in frames if i % 17 in (0, 1, 5, 9, 13)])
        cam = _module(WORLDGEN / "SolarWM-code/src/solarwm/backends/minimax_h3/camera.py")
        viewmats = cam.first_frame_relative_w2c(result[latent]).astype(np.float32)
        reuse = json.loads(archive.with_name("conditions_reuse.json").read_text())
        if hashlib.sha256(viewmats.tobytes()).hexdigest() != reuse["replaced_tensors"]["camera_viewmats"]["sha256"]:
            raise ValueError("Reconstructed camera path differs from archived Wan conditioning")
        provenance = "original Wan interpolation checked against archived camera_viewmats SHA256"
    np.testing.assert_allclose(result[positions], poses, rtol=0, atol=1e-9)
    return result, provenance


def _track(c2w, K, indices, size_wh):
    return dict(c2w=torch.from_numpy(c2w), K=torch.from_numpy(K), size=(size_wh[1], size_wh[0]),
                scene_time=torch.zeros(len(indices), dtype=torch.float64),
                frame_indices=torch.as_tensor(indices, dtype=torch.long))


def _pixel_map(source_wh, direct_resize_wh):
    """Return the source-pixel transform, resize size and final crop (if any)."""
    w, h = source_wh
    if direct_resize_wh is None:
        wide = _module(BASELINES / "common_inputs.py")
        transform, meta = wide.cover_transform(w, h)
        return transform, tuple(reversed(meta["resize_resolution_hw"])), tuple(meta["crop_xyxy"])
    ow, oh = direct_resize_wh
    if not all(isinstance(n, int) and n > 0 for n in (ow, oh)):
        raise ValueError("direct_resize_wh must contain positive integer width and height")
    return np.diag([ow / w, oh / h, 1.]), (ow, oh), None


def _rgb(img, resize_wh, crop):
    rgb = img.convert("RGB")
    if rgb.size != resize_wh:
        rgb = rgb.resize(resize_wh, Image.Resampling.LANCZOS)
    return rgb if crop is None else rgb.crop(crop)


def load_scene(scene, *, direct_resize_wh=None, target_camera_only=False):
    """Return six PIL context views and the fixed 124-frame track. GT remains paths only."""
    split = json.loads(SPLIT.read_text())
    if split["protocol_id"] != "l4g-static-nvs-wide832-center480-v2.0" or scene not in SCENES:
        raise ValueError(f"Expected the v2 Mip360 split and a scene in {SCENES}")
    case = next(c for c in split["cases"] if c["scene"] == scene)
    size_wh = direct_resize_wh if direct_resize_wh is not None else (832, 480)
    original = _module(WORLDGEN / "experiments/solarwm_lrm/prepare_mip360_conditions_6view.py")
    root = Path(case["source_scene_root"])
    cameras, registered = original.read_colmap(root / "sparse/0")
    names = sorted(registered)
    refs = case["context_ids_in_model_order"]
    targets = case["score_records"]
    positions = dict(zip(case["keyframe_image_ids"], case["keyframe_indices"]))
    if (len(set(refs)) != 6 or set(refs).intersection(case["target_ids"]) or case["output_frames"] != 124
            or positions[refs[0]] != 0 or [r["image_id"] for r in targets] != list(range(0, len(names), 8))
            or any(positions[r["image_id"]] != r["frame_index"] for r in targets)):
        raise ValueError("Invalid context or holdout mapping")
    source_K = {}
    images, tracks = {}, {}
    for record in case["reference_records"] + targets:
        i = record["image_id"]
        if names[i] != record["image_name"]:
            raise ValueError("Registered camera and split disagree")
        pose = registered[names[i]]
        calibration = cameras[pose["camera_id"]]
        fx, fy, cx, cy = calibration["k4"]
        K = np.array([[fx, 0., cx], [0., fy, cy], [0., 0., 1.]])
        path = root / "images_4" / names[i]
        if i not in refs and target_camera_only:
            if direct_resize_wh is None:
                raise ValueError("Camera-only target loading needs a specified full-frame output size")
            if str(path) != record["gt_path"] or pose["colmap_image_id"] != record["colmap_image_id"]:
                raise ValueError("Held-out COLMAP identity differs from v2 split")
            # Under direct resize the intermediate images_4 dimensions cancel.
            w, h = direct_resize_wh
            source_K[i] = np.diag([w / calibration["width"], h / calibration["height"], 1.]) @ K
            continue
        with Image.open(path) as img:
            width, height = img.size
            raw_K = np.diag([width/calibration["width"], height/calibration["height"], 1.]) @ K
            transform, resize_wh, crop = _pixel_map(img.size, direct_resize_wh)
            source_K[i] = transform @ raw_K
            if i in refs:
                images[i] = dict(type="image", image=_rgb(img, resize_wh, crop))
                tracks[i] = _track(pose["c2w"][None], source_K[i][None], [i], size_wh)
            elif str(path) != record["gt_path"] or pose["colmap_image_id"] != record["colmap_image_id"]:
                raise ValueError("Held-out COLMAP or RGB source identity differs from v2 split")
    trajectory, provenance = _trajectory(case, registered, names, original)
    key_K = np.stack([source_K[i] for i in case["keyframe_image_ids"]])
    frames = np.arange(len(trajectory))
    trajectory_K = np.stack([np.interp(frames, case["keyframe_indices"], key_K[:, r, c])
                             for r in range(3) for c in range(3)], axis=-1).reshape(-1, 3, 3)
    trajectory_K[case["keyframe_indices"]] = key_K
    return dict(scene=scene, prompt="", references=[images[i] for i in refs], context_ids=refs,
                scene_geometry=dict(references=[tracks[i] for i in refs],
                                    target=_track(trajectory, trajectory_K, frames, size_wh)),
                targets=targets, score_crop=SCORE_CROP if direct_resize_wh is None else (0, 0, *size_wh),
                trajectory_source=provenance)


def load_gt(record, *, direct_resize_wh=None):
    """Read one held-out RGB using the same source-pixel transform as the references."""
    with Image.open(record["gt_path"]) as img:
        _, resize_wh, crop = _pixel_map(img.size, direct_resize_wh)
        return _rgb(img, resize_wh, crop)
