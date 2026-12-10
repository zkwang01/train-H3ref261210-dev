"""Exercise the frozen prompt with H3's real encoder units and sequence packer on CPU."""
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from PIL import Image
from safetensors.torch import save_file
from diffsynth.pipelines.minimax_h3_audio_video import (
    MiniMaxH3Pipeline, MiniMaxH3Unit_PackedSequenceBuilder, MiniMaxH3Unit_PromptEmbedder,
)

from eval_mip360_infer import prepare_reference_cfg
from ref2va4d.fixed_prompt import MODE, load_fixed_prompt
from ref2va4d.sharded import load_sharded_adapter
from ref2va4d.training import adapter_metadata, encode_sample


class FixedPromptTest(unittest.TestCase):
    def test_fixed_text_with_image_and_warp_anchors(self):
        # A one-patch canvas and solid colors expose the source of every reference row.
        class ColorVAE(torch.nn.Module):
            def encode_video(self, pixels, dtype, process_image=False):
                latent_frames = 1 if process_image else 7  # 22 RGB frames
                return pixels.mean().to(dtype).expand(1, 24, latent_frames, 2, 2)

        text = torch.full((4, 5120), 0.5, dtype=torch.bfloat16)
        neutral = torch.zeros(1, 5120, dtype=torch.bfloat16)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "prompt.safetensors"
            save_file({"images_1_frames_22": text, "negative": neutral}, str(path),
                      metadata={"mode": MODE, "text": "Fill the gray holes.", "layouts": "[[1, 22]]"})
            bundle = load_fixed_prompt(path)
        self.assertEqual(bundle["identity"]["mode"], MODE)
        self.assertEqual(bundle["identity"]["text"], "Fill the gray holes.")
        self.assertEqual(len(bundle["identity"]["sha256"]), 64)

        pipe = MiniMaxH3Pipeline(device="cpu", torch_dtype=torch.bfloat16)
        pipe.video_vae = ColorVAE()
        pipe.imgvid_cond_noise_aug = 1.0
        pipe.fixed_prompt_bundle = bundle
        pipe.scheduler.set_timesteps(10, training=True)
        black = Image.new("RGB", (32, 32))
        white = Image.new("RGB", (32, 32), "white")
        refs = [dict(type="image", image=black), dict(type="video", video=[white] * 22)]
        sample = dict(video=[black] * 22, references=refs, prompt="unused", scene_geometry={})
        with patch.object(MiniMaxH3Unit_PromptEmbedder, "process", side_effect=AssertionError("online Qwen called")):
            item = encode_sample(pipe, sample, seed=42, ref_image_short_edge=32, ref_video_short_edge=32,
                                 ref_video_max_pixels=1024, fixed_prompt=bundle)
            torch.testing.assert_close(item["prompt_embeds"], text)
            torch.testing.assert_close(item["text_token_tags"], torch.ones(4, dtype=torch.long))
            self.assertEqual([b["kind"] for b in item["ref_blocks"]], ["image", "video"])
            expected = torch.ones(8, 96, dtype=torch.bfloat16)
            expected[0].zero_()
            torch.testing.assert_close(item["ref_visual_anchor"], expected)

            shared = dict(references=refs, ref_blocks=item["ref_blocks"], ref_visual_anchor=item["ref_visual_anchor"],
                          ref_audio_anchor=None, video_latents=item["input_latents"],
                          audio_latents=torch.zeros(item["audio_shape"]))
            positive = MiniMaxH3Unit_PackedSequenceBuilder().process(
                pipe, text, shared["video_latents"], shared["audio_latents"], text_token_tags=item["text_token_tags"],
                ref_blocks=item["ref_blocks"])
            negative = prepare_reference_cfg(pipe, shared, positive, dict(references=[{}, {}], target={}))
            self.assertEqual(positive["packed"]["img_pos"].numel(), 8 + 7)
            self.assertEqual(negative["packed"]["img_pos"].numel(), 7)
            self.assertEqual(negative["ref_blocks"], [])
            torch.testing.assert_close(negative["prompt_embeds"], neutral)

    def test_sharded_adapter_restores_text_conditioning_metadata(self):
        # An empty module exercises the portable header without requiring a distributed mesh.
        pipe = SimpleNamespace(dit=torch.nn.Identity(),
                               ref2va4d_geometry_options=dict(camera_encoding="viewnext", rice_dense_registers=False))
        fixed = dict(mode=MODE, text="Fill the gray holes.", sha256="test")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "adapter.safetensors"
            for identity in (fixed, None):
                pipe.ref2va4d_fixed_prompt = identity
                save_file({}, str(path), metadata=adapter_metadata(pipe, {}))
                del pipe.ref2va4d_fixed_prompt
                load_sharded_adapter(pipe, path)
                self.assertEqual(pipe.ref2va4d_fixed_prompt, identity)
