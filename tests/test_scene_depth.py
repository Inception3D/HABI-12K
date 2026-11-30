import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import h5py
import hdf5plugin
import numpy as np
import OpenEXR

from habi12k import Scene


class SceneDepthTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.path = Path(temporary.name)
        self.pixels = np.array([
            [[1, 2, 3], [4, 5, 6]],
            [[0, 0.125, 3.25], [10, np.nan, np.inf]],
        ], dtype=np.float16)
        metadata = {
            "frame_count": 2,
            "frames": [
                {
                    "index": index,
                    "timestamp_seconds": index * 0.5,
                    "camera_to_world_cv_m": np.eye(4).tolist(),
                }
                for index in range(2)
            ],
            "settings": {"height": 2, "width": 3},
            "clip_end_scene_units": 5,
            "meters_per_blender_unit": 2,
        }
        (self.path / "transforms.json").write_text(json.dumps(metadata), encoding="utf-8")

    def write_hdf5(self, pixels, **options):
        with h5py.File(self.path / "depth.h5", "w") as handle:
            handle.attrs["schema_version"] = "habi-depth-v1"
            depth = handle.create_dataset(
                "depth", data=pixels, dtype="<f2", chunks=(1, 2, 3), **options
            )
            depth.attrs["units"] = "m"

    def assert_second_frame(self):
        frame = Scene(self.path).read_frame(1, modalities=("depth",))
        self.assertEqual(frame["index"], 1)
        self.assertEqual(frame["timestamp_seconds"], 0.5)
        self.assertEqual(frame["depth_m"].dtype, np.float32)
        np.testing.assert_array_equal(frame["depth_m"], self.pixels[1])
        np.testing.assert_array_equal(frame["valid_mask"], [[False, True, True], [False, False, False]])

    def test_zstd_hdf5_takes_precedence_over_exr_directory(self):
        (self.path / "depth").mkdir()
        self.write_hdf5(
            self.pixels, shuffle=True, fletcher32=True, **hdf5plugin.Zstd(clevel=19)
        )
        self.assert_second_frame()

    def test_earlier_gzip_hdf5(self):
        self.write_hdf5(self.pixels, compression="gzip")
        self.assert_second_frame()

    def test_legacy_exr_frames(self):
        depth_dir = self.path / "depth"
        depth_dir.mkdir()
        for index, pixels in enumerate(self.pixels):
            OpenEXR.File({}, {"V": pixels}).write(str(depth_dir / f"{index:06d}.exr"))
        self.assert_second_frame()

    def test_rejects_hdf5_frame_count_mismatch(self):
        self.write_hdf5(self.pixels[:1], compression="gzip")
        with self.assertRaisesRegex(ValueError, "expected float16 depth in meters with shape"):
            Scene(self.path).read_frame(0, modalities=("depth",))
