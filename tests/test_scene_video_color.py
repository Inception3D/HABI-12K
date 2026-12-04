import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import av
import numpy as np

from habi12k import Scene


class SceneVideoColorTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        path = Path(temporary.name)
        metadata = {
            "frame_count": 1,
            "frames": [{"index": 0}],
            "settings": {"height": 8, "width": 16},
            "clip_end_scene_units": 10,
            "meters_per_blender_unit": 1,
        }
        (path / "transforms.json").write_text(json.dumps(metadata), encoding="utf-8")
        self.scene = Scene(path)

    def decode_pixel(self, ycbcr, matrix, color_range, name="rgb"):
        frame = av.VideoFrame(16, 8, "yuv444p10le")
        frame.colorspace = matrix
        frame.color_range = color_range
        for plane, value in zip(frame.planes, ycbcr):
            plane.update(np.full(plane.buffer_size // 2, value, dtype="<u2").tobytes())
        return self.scene._video_rgb(frame, name, 0)[0, 0]

    def test_legacy_matrix_for_both_video_modalities(self):
        for name in ("rgb", "normal"):
            with self.subTest(name=name):
                rgb = self.decode_pixel((326, 361, 960), matrix=2, color_range=0, name=name)
                np.testing.assert_allclose(rgb, [255, 0, 0], atol=1)

    def test_tagged_bt709_matrix(self):
        rgb = self.decode_pixel((326, 361, 960), matrix=1, color_range=1)
        np.testing.assert_allclose(rgb, [255, 25, 0], atol=1)

    def test_tagged_full_range(self):
        limited = self.decode_pixel((64, 512, 512), matrix=2, color_range=1)
        full = self.decode_pixel((64, 512, 512), matrix=2, color_range=2)
        np.testing.assert_array_equal(limited, [0, 0, 0])
        np.testing.assert_array_equal(full, [16, 16, 16])

    def test_unsupported_metadata_reports_video_and_frame(self):
        with self.assertRaisesRegex(
            ValueError, r"rgb\.mkv: unsupported color metadata at frame 0: matrix=10, range=1"
        ):
            self.decode_pixel((64, 512, 512), matrix=10, color_range=1)
