"""Reference-only warp input and raw-frame camera alignment on the production H3 grid."""
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from PIL import Image
import torch
from diffsynth.pipelines.minimax_h3_audio_video import MiniMaxH3Unit_PackedSequenceBuilder

from ref2va4d.geometry import build_geometry
from ref2va4d.warp_reference import add_warp_reference


class WarpReferenceTest(unittest.TestCase):
    def test_target_and_warp_keep_original_camera_and_clock(self):
        shape = (22, 22, 40)  # H3 VAE grid for 73 RGB frames at 352 x 640
        image_block = dict(kind="image", latent_t=1, latent_h=22, latent_w=40)
        video_block = dict(kind="video", latent_t=22, latent_h=22, latent_w=40)

        def track(n, start):
            poses = torch.eye(4, dtype=torch.float64).repeat(n, 1, 1)
            poses[:, 0, 3] = start + torch.arange(n) * 0.05
            k = torch.tensor([[400., 0., 320.], [0., 400., 176.], [0., 0., 1.]]).repeat(n, 1, 1)
            return dict(K=k, c2w=poses, size=(352, 640), scene_time=start + torch.arange(n).double()/24)

        def geometry(blocks, tracks):
            packed = MiniMaxH3Unit_PackedSequenceBuilder().process(
                SimpleNamespace(device="cpu"), torch.zeros(1, 16), torch.zeros(1, 24, *shape),
                torch.zeros(2, 32, 4), text_token_tags=torch.ones(1, dtype=torch.long),
                ref_blocks=blocks)["packed"]
            return build_geometry(packed, blocks, shape, tracks)

        frame = Image.new("RGB", (640, 352))
        target = track(73, 10.)
        for count in (1, 6):
            with self.subTest(count=count):
                sources = [track(1, i / 10.) for i in range(count)]
                sample = dict(references=[dict(type="image", image=frame) for _ in sources],
                              scene_geometry=dict(references=sources, target=target))
                renderer = Mock()
                renderer.render.return_value = [frame] * 73
                added = add_warp_reference(sample, renderer)
                renderer.render.assert_called_once_with([frame] * count, sources, target)
                self.assertEqual(len(sample["references"]), count)
                self.assertEqual(added["references"][-1]["type"], "video")
                self.assertIs(added["scene_geometry"]["references"][-1], target)
                original = geometry([image_block]*count, sample["scene_geometry"])
                extended = geometry([image_block]*count + [video_block], added["scene_geometry"])
                # Sorted camera rows: source images, native single-frame patches (warp then
                # target), then four 2x2 registers per compressed frame (warp then target).
                images, native, register = count*220, 5*220, 68*4
                sizes = [images, native, native, register, register]
                self.assertEqual(len(extended.register_pos), 2*register)
                for field in ("ray_matrices", "scene_times"):
                    src, warp_native, tgt_native, warp_reg, tgt_reg = getattr(extended, field).split(sizes)
                    torch.testing.assert_close(warp_native, tgt_native, rtol=0, atol=0)
                    torch.testing.assert_close(warp_reg, tgt_reg, rtol=0, atol=0)
                    torch.testing.assert_close(torch.cat([src, tgt_native, tgt_reg]), getattr(original, field),
                                               rtol=0, atol=0)
