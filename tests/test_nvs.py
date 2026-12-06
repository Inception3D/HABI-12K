import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import av
import numpy as np
from PIL import Image

from habi12k import nvs


def write_test_scene(directory: Path, frames: int = 6, width: int = 32, height: int = 16) -> str:
    directory.mkdir(parents=True, exist_ok=True)
    metadata = {
        "frame_count": frames,
        "frames": [
            {
                "index": i,
                "timestamp_seconds": float(i) * 0.5,
                "camera_to_world_cv_m": np.eye(4).tolist(),
            }
            for i in range(frames)
        ],
        "settings": {"height": height, "width": width},
        "clip_end_scene_units": 100.0,
        "meters_per_blender_unit": 1.0,
    }
    raw = json.dumps(metadata).encode("utf-8")
    (directory / "transforms.json").write_bytes(raw)
    with av.open(str(directory / "rgb.mkv"), mode="w") as container:
        stream = container.add_stream("libx265", rate=30)
        stream.width = width
        stream.height = height
        stream.pix_fmt = "yuv444p10le"
        stream.options = {"crf": "6"}
        for i in range(frames):
            img = np.full((height, width, 3), i * 40, dtype=np.uint8)
            frame = av.VideoFrame.from_ndarray(img, format="rgb24").reformat(format="yuv444p10le")
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    return hashlib.sha256(raw).hexdigest()


class NvsTests(unittest.TestCase):
    def test_manifest_integrity(self):
        manifest = nvs.read_json(nvs.MANIFEST)
        self.assertEqual(manifest["protocol"], "habi-bench-nvs-v1")
        self.assertEqual(manifest["image_size"], 512)
        self.assertEqual(len(manifest["dataset_revision"]), 40)
        scenes = manifest["scenes"]
        self.assertEqual(len(scenes), 113)
        for name, entry in scenes.items():
            with self.subTest(scene=name):
                self.assertEqual(len(entry["transforms_sha256"]), 64)
                self.assertEqual(len(entry["target"]), 4)
                self.assertEqual(len(set(entry["target"])), 4)
                previous = set()
                for count in nvs.VIEW_COUNTS:
                    context = entry["context"][str(count)]
                    self.assertEqual(len(context), count)
                    self.assertEqual(len(set(context)), count)
                    self.assertTrue(previous.issubset(context))
                    self.assertTrue(set(context).isdisjoint(entry["target"]))
                    previous = set(context)

    def test_perspective_maps_center_maps_to_panorama_center(self):
        size = 16
        c = (size - 1) / 2.0
        intrinsics = [[10.0, 0.0, c], [0.0, 10.0, c], [0.0, 0.0, 1.0]]
        mx, my = nvs.perspective_maps((64, 128), intrinsics, size)
        self.assertEqual(mx.shape, (size, size))
        self.assertEqual(my.shape, (size, size))
        self.assertAlmostEqual(float(mx.mean()), 128 / 2 - 0.5, places=4)
        self.assertAlmostEqual(float(my.mean()), 64 / 2 - 0.5, places=4)

    def test_prepare_scene_extracts_views_and_checks_sha256(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "scene_a"
            sha256 = write_test_scene(source, frames=6)
            entry = {
                "intrinsics": [[8.0, 0.0, 3.5], [0.0, 8.0, 3.5], [0.0, 0.0, 1.0]],
                "context": {"2": [0, 2], "4": [0, 1, 2, 3]},
                "target": [4, 5],
                "transforms_sha256": sha256,
            }
            out = root / "prepared" / "scene_a"
            nvs.prepare_scene(source, out, entry, views=2, size=8)
            cameras = nvs.read_json(out / "cameras.json")
            self.assertEqual(cameras["width"], 8)
            self.assertEqual([c["index"] for c in cameras["context"]], [0, 2])
            self.assertEqual([t["index"] for t in cameras["targets"]], [4, 5])
            for rel in ("context/000000.png", "context/000002.png", "targets/000004.png", "targets/000005.png"):
                with Image.open(out / rel) as image:
                    self.assertEqual(image.size, (8, 8))

            bad_entry = {**entry, "transforms_sha256": "0" * 64}
            with self.assertRaisesRegex(ValueError, "dataset revision"):
                nvs.prepare_scene(source, root / "bad", bad_entry, views=2, size=8)

    def test_score_png_and_npy_predictions(self):
        class DummyLPIPS:
            def to(self, device):
                return self

            def eval(self):
                return self

            def __call__(self, pred, gt):
                return SimpleNamespace(item=lambda: float((pred - gt).abs().mean().item()))

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            prepared = root / "prepared"
            scene_dir = prepared / "scene_a"
            (scene_dir / "targets").mkdir(parents=True)
            gt_img = np.full((16, 16, 3), 128, dtype=np.uint8)
            Image.fromarray(gt_img).save(scene_dir / "targets" / "000000.png")
            Image.fromarray(gt_img).save(scene_dir / "targets" / "000001.png")
            nvs.write_json(scene_dir / "cameras.json", {
                "width": 16,
                "height": 16,
                "intrinsic_matrix": [[8.0, 0.0, 7.5], [0.0, 8.0, 7.5], [0.0, 0.0, 1.0]],
                "context": [],
                "targets": [
                    {"index": 0, "rgb": "targets/000000.png"},
                    {"index": 1, "rgb": "targets/000001.png"},
                ],
            })
            nvs.write_json(prepared / "evaluation.json", {
                "protocol": "habi-bench-nvs-v1",
                "dataset_revision": "a" * 40,
                "context_views": 2,
                "scenes": ["scene_a"],
            })

            preds = root / "preds" / "scene_a"
            preds.mkdir(parents=True)
            Image.fromarray(gt_img).save(preds / "000000.png")
            np.save(preds / "000001.npy", gt_img.astype(np.float32) / 255.0)

            out_json = root / "scores.json"
            dummy_module = SimpleNamespace(LPIPS=lambda **kwargs: DummyLPIPS())
            with patch.dict("sys.modules", {"lpips": dummy_module}):
                nvs.score(prepared, root / "preds", out_json, device="cpu")

            result = nvs.read_json(out_json)
            self.assertEqual(result["scene_count"], 1)
            self.assertAlmostEqual(result["metrics"]["psnr"], 120.0, places=4)
            self.assertAlmostEqual(result["metrics"]["ssim"], 1.0, places=5)
            self.assertAlmostEqual(result["metrics"]["lpips_vgg"], 0.0, places=5)
