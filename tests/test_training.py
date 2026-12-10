"""Exercise the real Ref2VA packer, DiT, and flow loss with small, pre-encoded latents."""
import copy
import os
from pathlib import Path
import tempfile
import unittest

import torch
from diffsynth.models.minimax_h3_dit import MiniMaxH3DiT
from diffsynth.pipelines.minimax_h3_audio_video import MiniMaxH3Pipeline

from ref2va4d.adapter import camera_controls
from ref2va4d.training import (attach_trainable_layers, initialize_rice_from_adapter, load_adapter,
                               save_adapter, training_loss)


def tiny_pipeline(device):
    torch.manual_seed(13)
    pipe = MiniMaxH3Pipeline(device=device, torch_dtype=torch.float32)
    pipe.dit = MiniMaxH3DiT(
        num_layers=2, token_refiner_num_layers=1, hidden_size=32, num_attention_heads=2,
        attention_head_dim=16, ffn_hidden_size=64, text_dim=16, timestep_input_dim=16,
        time_embed_hidden_size=32, time_embed_dim=16, adaln_out_features=18 * 32,
        final_adaln_out_features=2 * 32, rope_inv_freq_len=2,
    ).to(device)
    pipe.scheduler.set_timesteps(1000, training=True, shift=12)
    pipe.scheduler_audio.set_timesteps(1000, training=True, shift=3)
    return pipe


def track(n, offset):
    poses = torch.eye(4, dtype=torch.float64).repeat(n, 1, 1)
    poses[:, 0, 3] = torch.linspace(offset, offset + 0.4, n)
    K = torch.tensor([[60., 0., 32.], [0., 60., 32.], [0., 0., 1.]], dtype=torch.float64)
    return dict(K=K.repeat(n, 1, 1), c2w=poses, scene_time=torch.arange(n).double() / 24, size=(64, 64))


def encoded_sample():
    # Each 22-frame video compresses to seven latents: 1+4+4+4+4+1+4.
    torch.manual_seed(17)
    return dict(
        input_latents=torch.randn(1, 24, 7, 4, 4), audio_shape=[2, 32, 4],
        ref_visual_anchor=torch.randn((1 + 7) * 4, 96),
        prompt_embeds=torch.randn(3, 16), text_token_tags=torch.ones(3, dtype=torch.long),
        ref_blocks=[
            dict(kind="image", latent_t=1, latent_h=4, latent_w=4, ref_audio_t=0),
            dict(kind="video", latent_t=7, latent_h=4, latent_w=4, ref_audio_t=0),
        ],
        scene_geometry=dict(references=[track(1, 0.), track(22, .3)], target=track(22, .7), near_depth=1.),
    )


@torch.no_grad()
def fixed_noise_prediction(pipe, sample):
    # Capture the predicted velocity before MSE reduction, keeping the production loss call intact.
    model_fn = pipe.model_fn
    result = []

    def capture(**kwargs):
        output = model_fn(**kwargs)
        result.append(output[0].detach().clone())
        return output

    pipe.model_fn = capture
    try:
        torch.manual_seed(131)
        training_loss(pipe, sample, checkpointing=False)
    finally:
        pipe.model_fn = model_fn
    return result[0]


class Ref2VA4DTrainingTest(unittest.TestCase):
    def test_mixed_references_backward_and_checkpoint(self):
        device = os.environ.get("REF2VA_TEST_DEVICE", "cpu")
        options = dict(lora_rank=2, heads=2, head_dim=16, rank=8, time_dim=4)
        sample = encoded_sample()
        pipe = tiny_pipeline(device)
        attach_trainable_layers(pipe, **options)
        parameters = {k: p for k, p in pipe.dit.named_parameters() if p.requires_grad}
        self.assertTrue(all("lora_" in k or "camera_branch" in k for k in parameters))
        optimizer = torch.optim.AdamW(parameters.values(), lr=1e-2)
        for step in range(2):
            torch.manual_seed(30 + step)
            optimizer.zero_grad(set_to_none=True)
            loss = training_loss(pipe, sample, checkpointing=True)
            self.assertTrue(torch.isfinite(loss).all())
            loss.backward()
            for group in ("lora_", "camera_branch"):
                gradients = [p.grad for k, p in parameters.items() if group in k and p.grad is not None]
                self.assertTrue(all(torch.isfinite(g).all() for g in gradients))
                self.assertTrue(any(torch.count_nonzero(g) > 0 for g in gradients), group)
            optimizer.step()

        prediction = fixed_noise_prediction(pipe, sample)
        self.assertEqual(tuple(prediction.shape), tuple(sample["input_latents"].shape))
        for field in ("scene_time", "c2w"):
            for stream in ("image", "video", "target"):
                with self.subTest(field=field, stream=stream):
                    changed = copy.deepcopy(sample)
                    geom = changed["scene_geometry"]
                    tracks = dict(image=geom["references"][0], video=geom["references"][1], target=geom["target"])
                    # In both videos, frame 2 is inside a four-frame compressed latent.
                    frame = 0 if stream == "image" else 2
                    if field == "scene_time":
                        tracks[stream][field][frame] += 4.0
                    else:
                        tracks[stream][field][frame, 1, 3] += 1.0
                    other = fixed_noise_prediction(pipe, changed)
                    self.assertGreater(float((prediction - other).abs().max()), 1e-7)

        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "adapter.safetensors"
            save_adapter(pipe, path, options)
            restored = load_adapter(tiny_pipeline(device), path)
            torch.testing.assert_close(fixed_noise_prediction(restored, sample), prediction)

    def test_rice_warm_start_training_and_inference(self):
        device = os.environ.get("REF2VA_TEST_DEVICE", "cpu")
        common = dict(lora_rank=2, heads=2, head_dim=128, rank=8)
        old_options = dict(common, time_dim=16)
        old = tiny_pipeline(device)
        attach_trainable_layers(old, **old_options)
        # Mark learned weights so a no-op warm start cannot reproduce the checkpoint.
        with torch.no_grad():
            for param in old.dit.parameters():
                if param.requires_grad:
                    param.add_(0.01)
        sample = encoded_sample()
        sample["input_latents"] = torch.randn(1, 24, 7, 6, 8)  # 3 x 4 target patches
        with tempfile.TemporaryDirectory() as temp:
            legacy = Path(temp) / "legacy.safetensors"
            save_adapter(old, legacy, old_options)
            for dense in (False, True):
                with self.subTest(dense=dense):
                    options = dict(common, camera_encoding="rice", rice_dense_registers=dense, time_dim=28)
                    pipe = tiny_pipeline(device)
                    attach_trainable_layers(pipe, **options)
                    initialize_rice_from_adapter(pipe, legacy, options)
                    old_params = dict(old.dit.named_parameters())
                    trainable = {k: v for k, v in pipe.dit.named_parameters() if v.requires_grad}
                    for name, param in trainable.items():
                        torch.testing.assert_close(param, old_params[name], rtol=0, atol=0)
                    optimizer = torch.optim.AdamW(trainable.values(), lr=1e-2)
                    loss = training_loss(pipe, sample, checkpointing=True, checkpoint_offload=dense)
                    loss.backward()
                    camera_gradients = [p.grad for k, p in trainable.items() if "camera_branch" in k]
                    self.assertTrue(all(g is not None and torch.isfinite(g).all() for g in camera_gradients))
                    self.assertTrue(any(torch.count_nonzero(g) for g in camera_gradients))
                    optimizer.step()

                    prediction = fixed_noise_prediction(pipe, sample)
                    path = Path(temp) / f"rice-{dense}.safetensors"
                    save_adapter(pipe, path, options)
                    restored = load_adapter(tiny_pipeline(device), path)
                    self.assertEqual(restored.ref2va4d_geometry_options["rice_dense_registers"], dense)
                    # Exercise the public inference context on the same fixed noisy latent.
                    conditioned = restored.model_fn

                    def use_context(**kwargs):
                        kwargs.pop("scene_geometry")
                        return conditioned(**kwargs)

                    restored.model_fn = use_context
                    with camera_controls(restored, sample["scene_geometry"]):
                        torch.testing.assert_close(fixed_noise_prediction(restored, sample), prediction)


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main()
