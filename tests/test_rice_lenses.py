"""CPU geometry regressions for calibrated RICE rays and dense register layout."""
import unittest

import torch
import torch.nn.functional as F

from ref2va4d.geometry import build_geometry


def geometry(target_fields=None, **options):
    # One image reference, then two target latents encoding one and four frames.
    K = torch.tensor([[8., 0., 5.5], [0., 9., 3.5], [0., 0., 1.]])
    def track(n):
        return dict(K=K.repeat(n, 1, 1), c2w=torch.eye(4).repeat(n, 1, 1),
                    size=(8, 12), scene_time=torch.arange(n) / 8)
    target = track(5)
    target.update(target_fields or {})
    positions = torch.cartesian_prod(torch.arange(3), torch.arange(2), torch.arange(3)).float()
    packed = dict(img_pos=torch.arange(18), img_position_ids=positions[None],
                  token_tags=torch.zeros(18, dtype=torch.long), cu_seqlens=torch.tensor([0, 18]))
    return build_geometry(packed, [dict(kind="image", latent_t=1, latent_h=4, latent_w=6)],
                          (2, 4, 6), dict(references=[track(1)], target=target), **options)


def target_rays(g):
    # The first six target visual rows represent one original frame on a 2x3 patch grid.
    return g.ray_matrices[torch.searchsorted(g.camera_pos, torch.arange(6, 12)), 1, :3, 2]


class RiceLensTest(unittest.TestCase):
    def test_calibrated_fisheye_projects_back_to_patch_centers(self):
        d = torch.tensor([-.04, .015, -.002, .0005])
        rays = target_rays(geometry(dict(camera_model="opencv_fisheye", distortion=d)))
        radial = rays[:, :2].norm(dim=1)
        theta = torch.atan2(radial, rays[:, 2])
        powers = torch.arange(1, 10, 2)
        distorted_radius = (theta[:, None].pow(powers) * torch.cat([torch.ones(1), d])).sum(1)
        xy = rays[:, :2] * (distorted_radius / radial)[:, None]
        pixels = xy * torch.tensor([8., 9.]) + torch.tensor([5.5, 3.5])
        expected = torch.cartesian_prod(torch.tensor([2., 6.]), torch.tensor([2., 6., 10.])).flip(1)
        torch.testing.assert_close(pixels, expected, atol=2e-6, rtol=0)
        old_rays = target_rays(geometry())
        pinhole = torch.cat([(expected - torch.tensor([5.5, 3.5])) / torch.tensor([8., 9.]),
                             torch.ones(6, 1)], dim=1)
        torch.testing.assert_close(old_rays, F.normalize(pinhole, dim=1))

    def test_lut_inverse_crop_and_bilinear_sampling(self):
        v, u = torch.meshgrid(torch.arange(8), torch.arange(9), indexing="ij")
        table = F.normalize(torch.stack([u-4, v-3, torch.full_like(v, 5)], dim=-1).float(), dim=-1)
        affine = torch.tensor([[.5, 0., 1.5], [0., .5, 2.], [0., 0., 1.]])
        fields = dict(camera_model="ray_lut", ray_lut=table, ray_lut_from_canvas=affine)
        rays = target_rays(geometry(fields))
        # The six virtual centers land halfway between adjacent columns of the source LUT.
        expected = torch.stack([table[y, x] + table[y, x+1] for y in (3, 5) for x in (2, 4, 6)])
        torch.testing.assert_close(rays, F.normalize(expected, dim=1))
        affine[0, 2] += 100
        with self.assertRaisesRegex(ValueError, "outside"):
            geometry(fields)

    def test_dense_registers_use_parent_patch_and_original_frame_time(self):
        g = geometry(camera_encoding="rice", rice_dense_registers=True)
        torch.testing.assert_close(g.register_source, torch.arange(12, 18).repeat(4)[:, None])
        slots = torch.searchsorted(g.camera_pos, g.register_pos)
        coordinates = torch.cartesian_prod(torch.tensor([-.5, .5]), torch.tensor([-1., 0., 1.]))
        torch.testing.assert_close(g.patch_coords[slots], coordinates.repeat(4, 1))
        torch.testing.assert_close(g.scene_times[slots], (torch.arange(1, 5) / 8).repeat_interleave(6))
        positions = g.packed["img_position_ids"][0]
        torch.testing.assert_close(positions[g.register_pos, 1:], positions[g.register_source[:, 0], 1:])


if __name__ == "__main__":
    unittest.main()
