"""Calibration stays attached to the decoded pixels across temporal and spatial resampling."""
import json
from pathlib import Path
import tempfile
import unittest

import av
import numpy as np
from PIL import Image

from ref2va4d.data import Ref2VA4DDataset


def write_clip(path):
    with av.open(str(path), "w") as container:
        stream = container.add_stream("ffv1", rate=48)
        stream.width, stream.height, stream.pix_fmt = 96, 64, "bgr0"
        for i in range(48):
            pixels = np.full((64, 96, 3), 4 * i, dtype=np.uint8)
            frame = av.VideoFrame.from_ndarray(pixels, format="rgb24")
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


class Ref2VA4DDataTest(unittest.TestCase):
    def test_decoder_resampling_and_explicit_frame_order(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            write_clip(root / "clip.mkv")
            Image.new("RGB", (96, 64)).save(root / "image.png")
            K = [[90, 0, 48], [0, 90, 32], [0, 0, 1]]
            poses = np.eye(4)[None].repeat(48, axis=0)
            poses[:, 0, 3] = np.arange(48)
            times = 1000.0 + np.arange(48) / 48
            calib = dict(size=[96, 64], K=K, c2w=poses.tolist(), scene_time=times.tolist())
            (root / "camera.json").write_text(json.dumps(calib))
            image_calib = dict(K=K, c2w=poses[0].tolist(), scene_time=times[0])
            requested = [1, 40, 7, 7, *range(17, -1, -1)]
            metadata = [dict(
                video="clip.mkv", camera="camera.json", prompt="a moving camera",
                references=[
                    dict(type="image", image="image.png", camera=image_calib),
                    dict(type="video", video="clip.mkv", camera="camera.json", frame_indices=requested),
                ],
            )]
            path = root / "metadata.json"
            path.write_text(json.dumps(metadata))
            sample = Ref2VA4DDataset(path, height=128, width=128, num_frames=22)[0]
            scene = sample["scene_geometry"]

            target_ids = list(range(0, 44, 2))
            ref_ids = requested
            for track, frames, ids in [
                (scene["target"], sample["video"], target_ids),
                (scene["references"][1], sample["references"][1]["video"], ref_ids),
            ]:
                self.assertEqual(track["frame_indices"].tolist(), ids)
                np.testing.assert_array_equal(track["scene_time"], times[ids])
                np.testing.assert_array_equal(track["c2w"], poses[ids])
                self.assertEqual([im.getpixel((0, 0))[0] for im in frames], [4 * i for i in ids])

            # Scale 96x64 to 192x128 and center crop 32 columns at both sides.
            self.assertEqual(sample["video"][0].size, (128, 128))
            np.testing.assert_array_equal(scene["target"]["K"][0], [[180, 0, 64], [0, 180, 64], [0, 0, 1]])
            np.testing.assert_array_equal(scene["references"][1]["K"][0], K)
            self.assertEqual(scene["references"][0]["scene_time"].tolist(), [1000.])
            with self.assertRaisesRegex(ValueError, "at least 64"):
                Ref2VA4DDataset(path, height=32, width=64)


if __name__ == "__main__":
    unittest.main()
