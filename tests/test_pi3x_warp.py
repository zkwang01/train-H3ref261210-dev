import unittest

import torch

from ref2va4d.pi3x_warp import _depth_scale, _relative_pose_errors, _render_frame, _unproject


class CalibratedPi3XWarp(unittest.TestCase):
    def test_depth_scale_and_target_projection(self):
        # Three true cameras across a baseline; the predicted camera gauge is scaled and translated.
        poses = torch.eye(4).repeat(3, 1, 1)
        poses[:, 0, 3] = torch.tensor([0., 1., 3.])
        predicted = poses.clone()
        predicted[:, :3, 3] = predicted[:, :3, 3] / 2 + 7
        scale, source = _depth_scale(predicted, poses)
        self.assertEqual(source, "reference_baselines")
        self.assertAlmostEqual(float(scale), 2)
        for pair in [(predicted[:1], poses[:1]), (poses[:1].expand_as(poses), poses[:1].expand_as(poses))]:
            scale_one, source_one = _depth_scale(*pair)
            self.assertEqual(float(scale_one), 1)
            self.assertEqual(source_one, "native_pi3x_units")

        # True depth four, fx four. Moving the target camera one unit right
        # shifts a stationary landmark exactly one column left.
        K = torch.tensor([[4., 0., 2.5], [0., 4., 2.5], [0., 0., 1.]])
        depth = torch.full((1, 5, 5), 2.) * scale
        world = _unproject(depth, K[None], poses[:1])
        torch.testing.assert_close(world[0, 2, 2], torch.tensor([0., 0., 4.]))
        h, w = torch.meshgrid(torch.arange(5), torch.arange(5), indexing="ij")
        colors = torch.stack([w, h, torch.ones_like(w) * 20], dim=-1).reshape(-1, 3).byte()
        rgb, _ = _render_frame(world.reshape(-1, 3), colors, poses[1], K, 5, 5)
        torch.testing.assert_close(rgb[2, 1], colors.reshape(5, 5, 3)[2, 2])


    def test_relative_pose_errors_under_known_similarity(self):
        poses = torch.eye(4, dtype=torch.float64).repeat(3, 1, 1)
        poses[:, :3, 3] = torch.tensor([[0, 0, 0], [2, 0, 0], [0, 3, 0]])
        r = torch.tensor([[0., -1, 0], [1., 0, 0], [0, 0, 1]], dtype=poses.dtype)
        poses[1, :3, :3] = r.T
        predicted = poses.clone()
        predicted[:, :3, :3] = r @ poses[:, :3, :3]
        predicted[:, :3, 3] = poses[:, :3, 3] @ r.T * 4 + 13
        scale, source = _depth_scale(predicted, poses)
        stats = _relative_pose_errors(predicted, poses, scale, source)
        for value in stats.values():
            self.assertAlmostEqual(value, 0.)

        # Reversing all predicted baselines preserves every pairwise distance,
        # yet violates the directions in the known first camera's coordinate frame.
        predicted[:, :3, 3] = 26 - predicted[:, :3, 3]
        predicted[1, :3, :3] = predicted[1, :3, :3] @ r
        stats = _relative_pose_errors(predicted, poses, scale, source)
        self.assertAlmostEqual(stats["center_vector_relative_rms"], 2.)
        self.assertAlmostEqual(stats["relative_rotation_mean_deg"], 45.)
        self.assertAlmostEqual(stats["relative_rotation_max_deg"], 90.)
        single = _relative_pose_errors(predicted[:1], poses[:1], scale, "native_pi3x_units")
        self.assertTrue(all(v is None for v in single.values()))

    def test_nearest_depth_and_background(self):
        # Both points project onto the same pixel. The front one wins every splat.
        points = torch.tensor([[0., 0., 4.], [0., 0., 2.], [0., 0., -1.]])
        colors = torch.tensor([[0, 255, 0], [255, 0, 0], [0, 0, 255]], dtype=torch.uint8)
        K = torch.tensor([[1., 0., 2.5], [0., 1., 2.5], [0., 0., 1.]])
        rgb, coverage = _render_frame(points, colors, torch.eye(4), K, 5, 5)
        self.assertEqual(int(coverage.sum()), 9)
        self.assertTrue((rgb[coverage] == colors[1]).all())
        self.assertTrue((rgb[~coverage] == 128).all())
        empty, mask = _render_frame(points[:0], colors[:0], torch.eye(4), K, 5, 5)
        self.assertTrue((empty == 128).all())
        self.assertFalse(mask.any())
