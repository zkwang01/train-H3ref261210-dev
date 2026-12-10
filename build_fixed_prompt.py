"""Build the fixed text-only Qwen3-VL conditioning for the Pi3X warp experiment once."""
import argparse
import json
import os
import tempfile
from pathlib import Path

import torch
from safetensors.torch import save_file

from diffsynth.models.minimax_h3_text_encoder import presentation_t2va
from diffsynth.pipelines.minimax_h3_audio_video import MiniMaxH3Pipeline, ModelConfig
from ref2va4d.fixed_prompt import MODE, TASK, layout_key, text_layout


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-root", type=Path, required=True, help="Directory containing Ref2VA")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--text", default=TASK)
    parser.add_argument("--frames", nargs="+", type=int, default=[73, 124])
    parser.add_argument("--max-images", type=int, default=6)
    args = parser.parse_args()
    if not args.text.strip() or args.max_images < 1 or any(f < 5 or f % 17 != 5 for f in args.frames):
        parser.error("Expected a nonempty task, at least one image, and video lengths of 17n+5")
    if args.output.exists():
        raise FileExistsError(f"Use the existing cache or choose a new output: {args.output}")

    model = args.model_root / "Ref2VA"
    shards = sorted((model / "text_encoder").glob("model*.safetensors"))
    if not shards or not (model / "processor").is_dir():
        raise FileNotFoundError(f"Missing H3 text encoder or processor at {model}")
    pipe = MiniMaxH3Pipeline.from_pretrained(
        device=args.device, torch_dtype=torch.bfloat16,
        model_configs=[ModelConfig(path=list(map(str, shards)))],
        processor_config=ModelConfig(path=str(model / "processor")),
    )
    pipe.text_encoder.eval().requires_grad_(False)
    layouts = [(n, f) for f in dict.fromkeys(args.frames) for n in range(1, args.max_images + 1)]
    tokens = {layout_key(n, f): text_layout(pipe.tokenizer, args.text, n, f) for n, f in layouts}
    tokens["negative"] = presentation_t2va(pipe.tokenizer, " ")[0]
    tensors = {}
    for key, token_ids in tokens.items():
        ids = token_ids[None].to(args.device)
        hidden = pipe.text_encoder(input_ids=ids, attention_mask=torch.ones_like(ids))
        tensors[key] = hidden.detach().to("cpu", torch.bfloat16).contiguous()
        print(f"Encoded {key}: {len(token_ids)} pure text tokens", flush=True)

    args.output.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.NamedTemporaryFile(dir=args.output.parent, delete=False) as stream:
        tmp = Path(stream.name)
    try:
        save_file(tensors, tmp, metadata=dict(mode=MODE, text=args.text, layouts=json.dumps(layouts)))
        # Publish without replacing a second process's completed cache.
        os.link(tmp, args.output)
    finally:
        tmp.unlink(missing_ok=True)
    print(f"Saved {args.output}", flush=True)


if __name__ == "__main__":
    main()
