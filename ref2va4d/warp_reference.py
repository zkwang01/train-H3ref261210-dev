"""Append a point-cloud rendering as a camera-aligned native video reference."""
from .geometry import reference_normalization_depth


PI3X_CONDITIONING = "pi3x_warp_video_v1"
LOOPMAP_CONDITIONING = "loopmap_warp_video_v1"


def add_warp_reference(sample, renderer):
    """Render using only reference images and calibrated cameras; keep all original inputs."""
    references = sample["references"]
    geometry = sample["scene_geometry"]
    reference_tracks = geometry["references"]
    if len(references) != len(reference_tracks):
        raise ValueError("Reference RGB and camera tracks must align before point-cloud rendering")
    image_inputs = [(ref["image"], track) for ref, track in zip(references, reference_tracks)
                    if ref["type"] == "image"]
    if not image_inputs:
        raise ValueError("Point-cloud warp conditioning needs at least one posed reference image")
    images, cameras = zip(*image_inputs)
    target = geometry["target"]
    frames = renderer.render(list(images), list(cameras), target)
    if (len(frames) != len(target["c2w"]) or not frames
            or any(frame.size != tuple(reversed(target["size"])) for frame in frames)):
        raise ValueError("Point-cloud render must contain one target-canvas RGB frame per target pose")
    # The synthetic video duplicates the target cameras. Its poses must not
    # expand the baseline used to normalize the original image and target rays.
    aligned = dict(geometry, near_depth=reference_normalization_depth(geometry),
                   references=[*reference_tracks, target])
    return dict(sample, references=[*references, {"type": "video", "video": frames}],
                scene_geometry=aligned)
