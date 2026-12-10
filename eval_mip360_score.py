"""Score Ref2VA predictions against the frozen six-view Mip-NeRF360 split."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image


FULL_SIZE = (640, 352)
FULL_PROTOCOL_ID = "mip360-6view-direct-resize-640x352-full-frame-v1"


def measure_full_frame(engine, basic_metrics, prediction, gt):
    """Score native predictions and directly resized GT, preserving the whole image."""
    with Image.open(prediction) as image:
        if image.format != "PNG" or image.mode != "RGB" or image.size != FULL_SIZE:
            raise ValueError(f"Expected a lossless RGB 640x352 PNG: {prediction}")
        pred = np.array(image)
    with Image.open(gt) as image:
        truth = np.array(image.convert("RGB").resize(FULL_SIZE, Image.Resampling.LANCZOS))
    values = basic_metrics(pred, truth)
    torch = engine.torch

    def as_input(rgb):
        return torch.from_numpy(rgb).permute(2, 0, 1)[None].to(engine.device, torch.float32) / 255.

    with torch.inference_mode(), torch.autocast(device_type=engine.device.type, enabled=False):
        values["lpips_alex"] = engine.model(as_input(pred), as_input(truth), normalize=True).item()
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Root with SCENE/target_NNN.png, indexed by frozen trajectory frame")
    parser.add_argument("--worldgen", type=Path, default=Path(__file__).resolve().parent.parent / "worldgen",
                        help="Checkout containing the static NVS v2 protocol and original score_predictions.py")
    parser.add_argument("--alex-weights", type=Path, help="Official alexnet-owt-7be5be79.pth for LPIPS")
    parser.add_argument("--output", type=Path, help="Defaults to RUN/mip360_scores.json")
    parser.add_argument("--allow-partial", action="store_true", help="Return success with provisional scores for an unfinished run")
    parser.add_argument("--direct-resize-640x352", action="store_true",
                        help="Score full 640x352 predictions against images_4 GT directly resized with LANCZOS")
    args = parser.parse_args()
    run = args.run.resolve()
    if not run.is_dir():
        parser.error(f"Prediction directory does not exist: {run}")
    baseline = args.worldgen / "experiments/static_baselines_480_20261115"
    sys.path.insert(0, str(baseline.resolve()))
    from common_inputs import canonical_rgb_and_intrinsics, sha256
    from score_predictions import (PROTOCOL_ID, SCORE_CROP_BOX, MetricEngine, atomic_json,
                                  load_rgb_png, metric_mean, validate_metrics)

    split = args.worldgen / "evaluation_protocols/static_nvs_wide832_center480_v2/splits/mip360_6view.json"
    frozen = json.loads(split.read_text())
    if frozen["protocol_id"] != PROTOCOL_ID or frozen["scene_count"] != 9 or frozen["scored_targets"] != 246:
        raise ValueError(f"Unexpected Mip360 split at {split}")
    records = {case["scene"]: case["score_records"] for case in frozen["cases"]}
    if len(records) != 9 or sum(map(len, records.values())) != 246:
        raise ValueError("Incomplete six-view Mip360 split")

    alex = args.alex_weights
    archived = Path("/tmp/meridian_eval_20261203/alexnet-owt-7be5be79.pth")
    if alex is None and archived.is_file():
        alex = archived
    engine = MetricEngine(device="cpu", alex_weights=alex)
    protocol_id = PROTOCOL_ID
    score_crop = SCORE_CROP_BOX
    if args.direct_resize_640x352:
        # The static basic_metrics enforces a 480x480 shape. The full-image scorer uses
        # the same float64 RGB PSNR and Gaussian/population/valid SSIM for arbitrary H,W.
        full_metrics_dir = args.worldgen / "experiments/a14b_dynamic6_eval_20261116"
        sys.path.insert(0, str(full_metrics_dir.resolve()))
        from metrics import basic_metrics

        protocol_id = FULL_PROTOCOL_ID
        score_crop = None
        engine.metadata["full_frame_basic_metrics_sha256"] = sha256(full_metrics_dir / "metrics.py")
        old_spec = engine.metadata["specification"]
        engine.metadata["specification"] = dict(
            old_spec, protocol_id=protocol_id,
            image="native RGB uint8 PNG 640x352, ground truth images_4 RGB directly resized with Pillow LANCZOS",
            score_region=dict(output_resolution_hw=[352, 640], crop_xyxy=None, operation="full_frame"),
            ssim=dict(old_spec["ssim"], effective_hw=[342, 630]))
    x0, y0, x1, y1 = SCORE_CROP_BOX
    scenes = {}
    complete_means = []
    for scene, targets in records.items():
        frames, missing = [], []
        for row in targets:
            index = row["frame_index"]
            prediction = run / scene / f"target_{index:03d}.png"
            if not prediction.is_file():
                missing.append(index)
                continue
            prediction_hash = sha256(prediction)
            gt = Path(row["gt_path"])
            if args.direct_resize_640x352:
                metrics = measure_full_frame(engine, basic_metrics, prediction, gt)
                validate_metrics(metrics, with_lpips=True)
            else:
                pred_crop = load_rgb_png(prediction, prediction_hash)
                with Image.open(gt) as image:
                    truth, _, _ = canonical_rgb_and_intrinsics(image, np.eye(3))
                metrics = engine.measure(pred_crop, truth[y0:y1, x0:x1])
            frames.append(dict(frame_index=index, image_id=row["image_id"], image_name=row["image_name"],
                               prediction_sha256=prediction_hash, gt_sha256=sha256(gt), metrics=metrics))
        scene_mean = metric_mean([frame["metrics"] for frame in frames])
        result = dict(scored_targets=len(frames), expected_targets=len(targets),
                      missing_frames=missing, per_frame=frames)
        if missing:
            result["provisional_metrics"] = scene_mean
        else:
            result["metrics"] = scene_mean
            complete_means.append(scene_mean)
        scenes[scene] = result
        print(f"{scene}: {len(frames)}/{len(targets)} {scene_mean}", flush=True)
    coverage = dict(scored_targets=sum(s["scored_targets"] for s in scenes.values()), expected_targets=246,
                    complete_scenes=len(complete_means), expected_scenes=9)
    summary = dict(protocol_id=protocol_id, split_protocol_id=PROTOCOL_ID, split=str(split.resolve()), split_sha256=sha256(split),
                   run=str(run), score_crop_xyxy=score_crop, coverage=coverage, scenes=scenes,
                   aggregation="average all held-out views per complete scene, then weight scenes equally",
                   metric_engine=engine.metadata)
    label = "metrics" if len(complete_means) == 9 else "provisional_metrics"
    summary[label] = metric_mean(complete_means)
    output = args.output or run / "mip360_scores.json"
    atomic_json(output, summary)
    print(f"Saved {output} | {label} {summary[label]} | {coverage}", flush=True)
    if len(complete_means) != 9 and not args.allow_partial:
        raise SystemExit("Incomplete Mip360 coverage; see missing_frames in the saved report.")


if __name__ == "__main__":
    main()
