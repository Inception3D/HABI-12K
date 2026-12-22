import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import OpenEXR

from habi12k import geometry
from test_nvs import write_test_scene


class GeometryTests(unittest.TestCase):
    def test_manifest(self):
        manifest = geometry.read_json(geometry.MANIFEST)
        nvs = geometry.read_json(geometry.MANIFEST.with_name("nvs_views.json"))
        self.assertEqual(len(manifest["scenes"]), 115)
        self.assertEqual(list(manifest["scenes"]), list(nvs["scenes"]))
        self.assertEqual(manifest["dataset_revision"], nvs["dataset_revision"])
        self.assertEqual(manifest["seeds"], list(geometry.SEEDS))
        self.assertEqual(manifest["view_counts"], list(geometry.VIEW_COUNTS))
        for name, entry in manifest["scenes"].items():
            for field in ("transforms_sha256", "intrinsics"):
                self.assertEqual(entry[field], nvs["scenes"][name][field])
            self.assertEqual(set(map(int, entry["views"])), set(geometry.SEEDS))
            self.assertEqual(len(bytes.fromhex(entry["transforms_sha256"])), 32)
            for split in entry["views"].values():
                previous = set()
                for n in geometry.VIEW_COUNTS:
                    ids = split[str(n)]
                    self.assertEqual(ids, sorted(set(ids)))
                    self.assertEqual(len(ids), n)
                    self.assertGreaterEqual(min(ids), 0)
                    self.assertTrue(previous.issubset(ids))
                    previous = set(ids)

    def test_scale_and_directed_pose_errors(self):
        centers = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]])
        gt = np.tile(np.eye(4), (4, 1, 1))
        gt[:, :3, 3] = centers
        pred = gt.copy()
        rotation = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
        pred[:, :3, :3] = rotation
        pred[:, :3, 3] = 3 * centers @ rotation.T + [4, -2, 1]
        z = np.array([[[0., 2.]], [[np.inf, 4.]], [[1., 3.]], [[2., 4.]]])
        depths = np.where(np.isfinite(z) & (z > 0), 2 * z, 17)
        scores = geometry.score_views(depths, z, pred, gt)
        self.assertAlmostEqual(scores["abs_rel"], 0)
        self.assertAlmostEqual(scores["delta1_percent"], 100)
        self.assertAlmostEqual(scores["ate_m"], 0)
        self.assertAlmostEqual(scores["auc30_percent"], 100)
        pred[:, :3, 3] *= -1
        self.assertAlmostEqual(geometry.pose_metrics(pred, gt)["auc30_percent"], 0)
        pred[:, :3, 3] = 0
        with self.assertRaisesRegex(ValueError, "Degenerate"):
            geometry.pose_metrics(pred, gt)

    def test_one_depth_scale_for_the_whole_trial(self):
        gt = np.tile(np.eye(4), (2, 1, 1))
        gt[1, 0, 3] = 1
        z = np.ones((2, 2, 2))
        pred = z.copy()
        pred[1] *= 3
        scores = geometry.score_views(pred, z, gt, gt)
        self.assertAlmostEqual(scores["abs_rel"], .5)
        self.assertAlmostEqual(scores["delta1_percent"], 0)

    def test_published_auc_counts_a_coincident_pair_as_a_miss(self):
        poses = np.tile(np.eye(4), (3, 1, 1))
        poses[1, :3, :3] = np.diag([-1, -1, 1])
        poses[2, 0, 3] = 1
        scores = geometry.pose_metrics(poses, poses)
        self.assertAlmostEqual(scores["auc30_percent"], 100 * 2 / 3)

    def test_float32_predictions_at_published_thresholds(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            depth_dir = root / "ground_truth" / "depth"
            depth_dir.mkdir(parents=True)
            ids = ["000000", "000001"]
            gt = np.tile(np.eye(4), (2, 1, 1))
            gt[1, 0, 3] = 1
            for fid in ids:
                np.save(depth_dir / f"{fid}.npy", np.full((1, 3), 0.5, dtype=np.float32))
            depth = np.array([[[0.1, 0.1, 0.125]]] * 2, dtype=np.float32)
            np.save(root / "depth.npy", depth)
            pred = gt.astype(np.float32)
            theta = np.deg2rad(7)
            pred[1, :2, 3] = [np.cos(theta), np.sin(theta)]
            np.savez(root / "cameras.npz", frame_ids=ids, camera_to_world=pred)
            trial = {"frame_ids": [0, 1], "anchors": [0, 1]}
            result = geometry.score_trial(root, root, trial, dict(zip(ids, gt)))["all_views"]
            # Scaling in float32 puts the third pixel exactly at the strict 1.25 cutoff.
            self.assertAlmostEqual(result["delta1_percent"], 100 * 2 / 3)
            # The stored float32 translation passes thresholds 8 through 30.
            self.assertAlmostEqual(result["auc30_percent"], 100 * 23 / 30)

    def test_prepare_and_score_with_legacy_depth(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            scene = root / "input" / "example"
            write_test_scene(scene, frames=4)
            metadata = geometry.read_json(scene / "transforms.json")
            (scene / "depth").mkdir()
            for i, frame in enumerate(metadata["frames"]):
                frame["camera_to_world_cv_m"][0][3] = i
                radial = np.full((16, 32), 4, dtype=np.float16)
                radial[:, :16] = 100
                OpenEXR.File({}, {"V": radial}).write(str(scene / "depth" / f"{i:06d}.exr"))
            geometry.write_json(scene / "transforms.json", metadata)
            sha = hashlib.sha256((scene / "transforms.json").read_bytes()).hexdigest()
            seed = geometry.SEEDS[0]
            entry = {"intrinsics": [[4, 0, 1], [0, 4, 1], [0, 0, 1]],
                     "transforms_sha256": sha, "views": {str(seed): {"4": [0, 1, 2, 3], "8": [0, 1, 2, 3]}}}
            output = root / "prepared"
            d = output / "example"
            geometry.prepare_scene(scene, d, entry, [seed], 4, 3)
            trial = geometry.read_json(d / "views.json")[str(seed)]
            self.assertEqual(trial["frame_ids"], [0, 1, 2, 3])
            depth = np.load(d / "ground_truth/depth/000000.npy")
            self.assertEqual(depth[1, 0], 0)
            self.assertAlmostEqual(depth[1, 2], 4 / np.sqrt(1 + .25 ** 2), places=5)
            self.assertEqual(len(list((d / "rgb").glob("*.png"))), 4)
            with self.assertRaisesRegex(ValueError, "trajectory differs"):
                geometry.prepare_scene(scene, root / "wrong", {**entry, "transforms_sha256": "bad"},
                                       [seed], 4, 3)

            identity = {"protocol": "fixture", "dataset_revision": "a" * 40}
            manifest = root / "manifest.json"
            geometry.write_json(manifest, {**identity, "scenes": {"example": entry}})
            self.enterContext(patch.object(geometry, "MANIFEST", manifest))
            geometry.write_json(output / "evaluation.json",
                                {**identity, "views": 4, "scenes": ["example"], "seeds": [seed]})
            pred = root / "predictions" / "example" / f"seed{seed}"
            pred.mkdir(parents=True)
            z = np.stack([np.load(f) for f in sorted((d / "ground_truth/depth").glob("*.npy"))])
            z[z <= 0] = 1
            np.save(pred / "depth.npy", z)
            poses = np.array([f["camera_to_world_cv_m"] for f in metadata["frames"]])
            ids = [f"{i:06d}" for i in trial["frame_ids"]]
            np.savez(pred / "cameras.npz", camera_to_world=poses, frame_ids=ids)
            path = root / "scores.json"
            geometry.score(output, root / "predictions", path)
            results = json.loads(path.read_text())
            self.assertEqual(results["scene_count"], 1)
            self.assertEqual(results["metrics"]["all_views"]["delta1_percent"], 100)
            np.savez(pred / "cameras.npz", camera_to_world=poses, frame_ids=ids[::-1])
            with self.assertRaisesRegex(ValueError, "frame_ids"):
                geometry.score(output, root / "predictions", path)
