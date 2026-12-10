"""Cached H3 text-only conditioning for image references followed by a projected video."""
import hashlib
import json
from pathlib import Path

import torch
from safetensors import safe_open


MODE = "meridian_text_only_v1"
TASK = ("Preserve the events and visual content of the source video and reference images. "
        "Use the point-cloud projection to guide the target view and fill in its gray holes.")


def text_layout(tokenizer, text, image_count, video_frames):
    """Use the native H3 textual reference labels/timestamps, omitting all pixel slots."""
    from diffsynth.models.minimax_h3_text_encoder import presentation_t2va, sample_qwen_video_frames

    # H3 tokenizes these fragments separately, including trailing spaces on each label.
    _, timestamps = sample_qwen_video_frames(range(video_frames))
    parts = [f"<Picture {i}>: " for i in range(1, image_count + 1)]
    parts += ["<Video 1>: ", *(f"<{t:.1f} seconds>" for t in timestamps), text]
    return torch.cat([presentation_t2va(tokenizer, part)[0] for part in parts])


def layout_key(image_count, video_frames):
    return f"images_{image_count}_frames_{video_frames}"


def load_fixed_prompt(path):
    """Load once per worker and identify the exact cache in checkpoints."""
    path = Path(path)
    with safe_open(path, framework="pt", device="cpu") as file:
        metadata = file.metadata() or {}
        if metadata.get("mode") != MODE or not metadata.get("text", "").strip():
            raise ValueError(f"Unrecognized fixed prompt cache: {path}")
        shapes = json.loads(metadata["layouts"])
        keys = [layout_key(n, f) for n, f in shapes] + ["negative"]
        if set(keys) != set(file.keys()):
            raise ValueError(f"Incomplete fixed prompt cache: {path}")
        layouts = {}
        for key in keys:
            hidden = file.get_tensor(key)
            if (hidden.ndim != 2 or hidden.shape[0] < 1 or hidden.shape[1] != 5120
                    or hidden.dtype != torch.bfloat16 or not torch.isfinite(hidden).all()):
                raise ValueError(f"Invalid H3 text embedding for {key} in {path}")
            if key == "negative" and len(hidden) != 1:
                raise ValueError("The H3 neutral CFG prompt must contain one whitespace token")
            layouts[key] = dict(prompt_embeds=hidden, text_token_tags=torch.ones(len(hidden), dtype=torch.long))
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return dict(layouts=layouts, identity=dict(mode=MODE, text=metadata["text"], sha256=digest))


def fixed_prompt_tensors(bundle, references, *, negative=False, device="cpu", image_only_layout_frames=None):
    """Look up only the layout. No reference pixels or target frames go into text encoding."""
    if negative:
        key = "negative"
    elif image_only_layout_frames is not None:
        if not references or any(reference["type"] != "image" for reference in references):
            raise ValueError("Image-only ablation expects only image references")
        key = layout_key(len(references), image_only_layout_frames)
    else:
        if (len(references) < 2 or references[-1]["type"] != "video"
                or any(reference["type"] != "image" for reference in references[:-1])):
            raise ValueError("Fixed conditioning expects reference images followed by the warp video")
        key = layout_key(len(references) - 1, len(references[-1]["video"]))
    if key not in bundle["layouts"]:
        raise ValueError(f"Fixed prompt cache does not contain the reference layout {key}")
    return {name: tensor.to(device) for name, tensor in bundle["layouts"][key].items()}
