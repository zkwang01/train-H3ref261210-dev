"""The reference-free CFG branch must preserve the conditional target camera geometry."""
from types import SimpleNamespace
import unittest

import torch

from diffsynth.pipelines.minimax_h3_audio_video import MiniMaxH3Unit_PackedSequenceBuilder
from ref2va4d.geometry import build_geometry


class TargetOnlyGeometryTest(unittest.TestCase):
    def test_shared_camera_frame_without_reference_rows(self):
        def track(frames, start):
            poses = torch.eye(4, dtype=torch.float64).repeat(frames, 1, 1)
            poses[:, 0, 3] = start + torch.arange(frames) / 3
            K = torch.tensor([[60., 0., 32.], [0., 60., 32.], [0., 0., 1.]])
            return dict(K=K.repeat(frames, 1, 1), c2w=poses, size=(64, 64),
                        scene_time=start + torch.arange(frames, dtype=torch.float64) / 8)

        shape = (2, 4, 4)
        def packed(blocks, text_length):
            return MiniMaxH3Unit_PackedSequenceBuilder().process(
                SimpleNamespace(device="cpu"), torch.zeros(text_length, 16),
                torch.zeros(1, 24, *shape), torch.zeros(2, 32, 4),
                text_token_tags=torch.ones(text_length, dtype=torch.long), ref_blocks=blocks)["packed"]

        target = track(5, 7.)
        references = [track(1, 2.), track(1, 4.)]
        references[0]["c2w"][0, :2, :2] = torch.tensor([[0., -1.], [1., 0.]])
        image = dict(kind="image", latent_t=1, latent_h=4, latent_w=4)
        for count, near in ((1, None), (2, None), (2, 1.3)):
            with self.subTest(reference_count=count, near_depth=near):
                refs, blocks = references[:count], [image] * count
                positive = build_geometry(packed(blocks, 5), blocks, shape,
                                          dict(references=refs, target=target, near_depth=near))
                # Only camera metadata is supplied to preserve the origin and scale.
                origin_tracks = [dict(c2w=r["c2w"], scene_time=r["scene_time"]) for r in refs]
                negative = build_geometry(packed([], 1), [], shape, dict(
                    references=[], target=target, near_depth=near, normalization_references=origin_tracks))
                first_target_row = positive.packed["img_pos"][4 * count]
                relevant = positive.camera_pos >= first_target_row
                self.assertEqual(negative.packed["img_pos"].numel(), 8)
                self.assertEqual(negative.register_pos.numel(), 16)
                self.assertEqual(negative.camera_pos.numel(), 20)
                torch.testing.assert_close(negative.ray_matrices, positive.ray_matrices[relevant], rtol=0, atol=0)
                torch.testing.assert_close(negative.scene_times, positive.scene_times[relevant], rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
