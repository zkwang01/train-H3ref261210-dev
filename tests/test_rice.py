"""CPU comparison against relative Q/K scores and softmax-weighted, untransformed values."""
from types import SimpleNamespace
import unittest

import torch

from diffsynth.nvs.camera_branch import CameraBranch
from ref2va4d.rice import RiceCameraBranch, _encode, rice_branch_inputs


def relative_scores(q, k, positions, ray_to_world):
    """Compute pairwise scores directly from pose and position differences in FP64."""
    delta = positions[None, :, :] - positions[:, None, :]
    scores = 0
    start = 0
    for axis, pairs in enumerate((14, 20, 20)):
        end = start + 2 * pairs
        qa, qb = q[..., start:end].unflatten(-1, (pairs, 2)).unbind(-1)
        ka, kb = k[..., start:end].unflatten(-1, (pairs, 2)).unbind(-1)
        phase = delta[..., axis, None] * (10000.0 ** (-torch.arange(pairs).double() / pairs))
        dot = qa[:, None] * ka[None, :] + qb[:, None] * kb[None, :]
        cross = qb[:, None] * ka[None, :] - qa[:, None] * kb[None, :]
        scores += (dot * phase[:, :, None].cos() + cross * phase[:, :, None].sin()).sum(-1)
        start = end
    relative = torch.linalg.inv(ray_to_world)[:, None] @ ray_to_world[None, :]
    return scores + torch.einsum("ihga,ijab,jhgb->ijh", q[..., 108:].unflatten(-1, (5, 4)),
                                 relative, k[..., 108:].unflatten(-1, (5, 4)))


class RiceMathTest(unittest.TestCase):
    def test_relative_scores_and_untransformed_values(self):
        torch.manual_seed(137)
        n, heads = 6, 2
        frames = torch.eye(4).repeat(n, 1, 1)
        frames[:, :3, :3] = torch.linalg.qr(torch.randn(n, 3, 3)).Q
        frames[:, :3, 3] = torch.randn(n, 3)
        index = torch.tensor([1, 2, 4, 7, 8, 9])
        geom = SimpleNamespace(camera_pos=index, packed={"cu_seqlens": torch.tensor([0, 5, 10, 12])},
                               patch_coords=torch.randn(n, 2), scene_times=torch.tensor([9., 6., 7., 91., 87., 89.]),
                               ray_matrices=torch.stack((frames.inverse(), frames), dim=1))
        branch = rice_branch_inputs(geom)
        native = CameraBranch(32, heads, 128, 64, 1e-6, seed=21, rank=8, device="cpu")
        with torch.no_grad():
            native.out_up.weight.normal_(std=.2)
        layer = RiceCameraBranch(native)
        h = torch.randn(12, 32)
        q, k, v = native._project_in(h[index]).reshape(n, heads, 3, 128).unbind(2)
        q, k = native.q_norm(q), native.k_norm(k)
        positions = torch.column_stack((geom.scene_times, geom.patch_coords)).double()
        explicit = relative_scores(q.double(), k.double(), positions, frames.double())
        transformed = [_encode(x, branch[key], branch["cos"], branch["sin"])
                       for x, key in ((q, "query"), (k, "key"))]
        logits = torch.einsum("ihd,jhd->ijh", *transformed)
        scene = index >= 5
        mask = scene[:, None] == scene[None, :]
        torch.testing.assert_close(logits[mask].double(), explicit[mask], rtol=1e-5, atol=2e-5)

        # Direct use of projected V checks both absence of V/O transport and the two-scene mask.
        weights = (explicit / 128 ** .5).masked_fill(~mask[..., None], -torch.inf).softmax(1)
        mix = torch.einsum("ijh,jhd->ihd", weights, v.double()).flatten(1)
        expected = torch.zeros_like(h).index_copy(0, index, native._project_out(mix.float()))
        torch.testing.assert_close(layer(h, branch), expected, rtol=1e-5, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
