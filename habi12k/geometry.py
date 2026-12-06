"""Prepare and score HABI-Bench multi-view depth and camera reconstructions."""

import argparse
from contextlib import ExitStack
import hashlib
from itertools import islice
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import av
import cv2
import numpy as np
from PIL import Image

from .nvs import perspective_maps, read_json, write_json
from .scene import Scene


MANIFEST = Path(__file__).with_name("geometry_views.json")
SEEDS = (20261101, 20261102, 20261103)
VIEW_COUNTS = (8, 16, 32)


def prepare_scene(source, output, entry, seeds, views, size):
    metadata = source / "transforms.json"
    if hashlib.sha256(metadata.read_bytes()).hexdigest() != entry["transforms_sha256"]:
        raise ValueError(f"{metadata}: source trajectory differs from the geometry manifest")
    scene = Scene(source)
    intrinsics = entry["intrinsics"]
    settings = scene.metadata["settings"]
    maps = perspective_maps((settings["height"], settings["width"]), intrinsics, size)
    pixels = np.arange(size, dtype=np.float32)
    x, y = np.meshgrid((pixels - intrinsics[0][2]) / intrinsics[0][0],
                       (pixels - intrinsics[1][2]) / intrinsics[1][1])
    ray_length = np.linalg.norm(np.stack([x, y, np.ones_like(x)], axis=-1), axis=-1)
    trials = {}
    for seed in seeds:
        split = entry["views"][str(seed)]
        trials[str(seed)] = {"frame_ids": split[str(views)], "anchors": split["8"]}
    needed = {i for trial in trials.values() for i in trial["frame_ids"]}
    rgb_dir = output / "rgb"
    truth = output / "ground_truth"
    rgb_dir.mkdir(parents=True)
    (truth / "depth").mkdir(parents=True)
    cameras = {}
    with ExitStack() as stack:
        depth_source = scene._open_depth(stack)
        stream = scene._open_video(stack, "rgb")
        for index, frame in enumerate(islice(stream, max(needed) + 1)):
            if index not in needed:
                continue
            rgb = scene._video_rgb(frame, "rgb", index)
            crop = cv2.remap(rgb, *maps, interpolation=cv2.INTER_LINEAR)
            fid = f"{index:06d}"
            Image.fromarray(crop).save(rgb_dir / f"{fid}.png")
            radial = scene._read_depth(index, depth_source)
            radial = cv2.remap(radial, *maps, interpolation=cv2.INTER_NEAREST)
            valid = np.isfinite(radial) & (radial > 0) & (radial < scene._far_clip_m)
            depth = np.zeros_like(radial)
            np.divide(radial, ray_length, out=depth, where=valid)
            np.save(truth / "depth" / f"{fid}.npy", depth, allow_pickle=False)
            cameras[fid] = scene.metadata["frames"][index]["camera_to_world_cv_m"]
            needed.remove(index)
    if needed:
        raise ValueError(f"{source}: missing frames {sorted(needed)}")
    write_json(output / "views.json", trials)
    write_json(truth / "cameras.json", {"intrinsic_matrix": intrinsics, "camera_to_world": cameras})


def prepare(data, output, views, seeds, scenes):
    manifest = read_json(MANIFEST)
    names = list(dict.fromkeys(scenes)) if scenes else list(manifest["scenes"])
    unknown = set(names) - manifest["scenes"].keys()
    if unknown:
        raise ValueError(f"Unknown geometry scenes: {', '.join(sorted(unknown))}")
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "geometry"
        for number, name in enumerate(names, 1):
            prepare_scene(data / name, stage / name, manifest["scenes"][name], seeds,
                          views, manifest["image_size"])
            print(f"[{number}/{len(names)}] {name}", flush=True)
        write_json(stage / "evaluation.json", {
            "protocol": manifest["protocol"], "dataset_revision": manifest["dataset_revision"],
            "views": views, "seeds": seeds, "scenes": names,
        })
        stage.rename(output)


def pose_metrics(pred, gt):
    """Umeyama ATE and discrete pose AUC over all unordered camera pairs."""
    centers = pred[:, :3, 3].astype(np.float64, copy=False)
    target = gt[:, :3, 3]
    x = centers - centers.mean(axis=0)
    y = target - target.mean(axis=0)
    variance = np.sum(x * x)
    if variance <= 1e-12:
        raise ValueError("Degenerate predicted camera centers for Sim(3) alignment")
    u, s, vt = np.linalg.svd(x.T @ y)
    sign = np.array([1., 1., np.linalg.det(vt.T @ u.T)])
    rotation = (vt.T * sign) @ u.T
    scale = np.dot(s, sign) / variance
    if scale <= 0:
        raise ValueError("Cannot fit a positive Sim(3) scale to camera centers")
    ate = np.sqrt(np.mean(np.sum((scale * x @ rotation.T - y) ** 2, axis=1)))

    i, j = np.triu_indices(len(gt), k=1)

    def relative(poses):
        # Preserve the published reduction order for float32 poses near an AUC threshold.
        rj = poses[j, :3, :3]
        rotation = np.einsum("nji,njk->nik", rj, poses[i, :3, :3])
        delta = poses[i, :3, 3] - poses[j, :3, 3]
        return rotation, np.einsum("nji,nj->ni", rj, delta)

    rp, tp = relative(pred)
    rg, tg = relative(gt)
    rotation_error = np.einsum("nji,njk->nik", rp, rg)
    cos_r = (np.trace(rotation_error, axis1=1, axis2=2) - 1) / 2
    # Match the published all-pairs convention, including zero-length baselines.
    cos_t = (tp * tg).sum(axis=1) / (np.linalg.norm(tp, axis=1) * np.linalg.norm(tg, axis=1) + 1e-12)
    error = np.degrees(np.arccos(np.clip(np.minimum(cos_r, cos_t), -1, 1)))
    auc30 = 100 * np.mean(error[:, None] < np.arange(1, 31))
    return {"ate_m": float(ate), "auc30_percent": float(auc30)}


def score_views(pred_depth, gt_depth, pred_poses, gt_poses):
    valid = np.isfinite(gt_depth) & (gt_depth > 0)
    if not valid.any():
        raise ValueError("No valid ground-truth depth pixels")
    gt = gt_depth[valid]
    pred = pred_depth[valid].astype(np.result_type(pred_depth.dtype, np.float32), copy=False)
    # The reference scales the stored depth before converting to float64 for scoring.
    scale = float(np.median(gt) / np.median(pred))
    pred = (pred * scale).astype(np.float64, copy=False)
    gt = gt.astype(np.float64, copy=False)
    return {
        "abs_rel": float(np.mean(np.abs(pred - gt) / gt)),
        "delta1_percent": float(100 * np.mean(np.maximum(pred / gt, gt / pred) < 1.25)),
        **pose_metrics(pred_poses, gt_poses),
    }


def score_trial(scene_dir, prediction_dir, trial, cameras):
    ids = [f"{i:06d}" for i in trial["frame_ids"]]
    depth = np.load(prediction_dir / "depth.npy", mmap_mode="r", allow_pickle=False)
    with np.load(prediction_dir / "cameras.npz", allow_pickle=False) as data:
        if data["frame_ids"].tolist() != ids:
            raise ValueError("frame_ids must match the six-digit IDs in chronological input order")
        poses = data["camera_to_world"]
        poses = poses.astype(np.result_type(poses.dtype, np.float32), copy=False)
    gt_depth = np.stack([np.load(scene_dir / "ground_truth" / "depth" / f"{fid}.npy",
                                 allow_pickle=False) for fid in ids])
    if depth.shape != gt_depth.shape or depth.dtype.kind != "f":
        raise ValueError(f"Expected floating-point camera Z depth with shape {gt_depth.shape}")
    if not np.isfinite(depth).all() or np.any(depth <= 0):
        raise ValueError("Predicted depths must be finite and positive at every pixel")
    if poses.shape != (len(ids), 4, 4) or not np.isfinite(poses).all():
        raise ValueError(f"Expected {len(ids)} finite 4 x 4 camera-to-world matrices")
    r = poses[:, :3, :3].astype(np.float64, copy=False)
    if (not np.allclose(poses[:, 3], [0, 0, 0, 1], atol=1e-5)
            or not np.allclose(r @ r.transpose(0, 2, 1), np.eye(3), atol=1e-3)
            or not np.allclose(np.linalg.det(r), 1, atol=1e-3)):
        raise ValueError("Expected rigid OpenCV camera-to-world transformations")
    gt_poses = np.array([cameras[fid] for fid in ids], dtype=np.float64)
    full = score_views(depth, gt_depth, poses, gt_poses)
    anchors = [trial["frame_ids"].index(i) for i in trial["anchors"]]
    fixed = full if len(ids) == len(anchors) else score_views(
        depth[anchors], gt_depth[anchors], poses[anchors], gt_poses[anchors])
    return {"all_views": full, "fixed_8_views": fixed}


def mean_metrics(rows):
    return {group: {metric: float(np.mean([row[group][metric] for row in rows]))
                    for metric in rows[0][group]} for group in rows[0]}


def score(prepared, predictions, output):
    evaluation = read_json(prepared / "evaluation.json")
    manifest = read_json(MANIFEST)
    if evaluation["protocol"] != manifest["protocol"] or evaluation["dataset_revision"] != manifest["dataset_revision"]:
        raise ValueError("Prepared data does not match the released geometry protocol and dataset revision")
    names = evaluation["scenes"]
    if not names or len(set(names)) != len(names) or not set(names) <= manifest["scenes"].keys():
        raise ValueError("Prepared scenes must be unique members of the released geometry split")
    results = {}
    for scene in names:
        scene_dir = prepared / scene
        trials = read_json(scene_dir / "views.json")
        cameras = read_json(scene_dir / "ground_truth" / "cameras.json")["camera_to_world"]
        by_seed = {}
        for seed in evaluation["seeds"]:
            split = manifest["scenes"][scene]["views"][str(seed)]
            if trials[str(seed)] != {"frame_ids": split[str(evaluation["views"])], "anchors": split["8"]}:
                raise ValueError(f"{scene} seed{seed}: prepared frame IDs differ from the geometry manifest")
            path = predictions / scene / f"seed{seed}"
            try:
                by_seed[str(seed)] = score_trial(scene_dir, path, trials[str(seed)], cameras)
            except (OSError, KeyError, ValueError) as error:
                raise ValueError(f"{path}: {error}") from error
        results[scene] = {"seeds": by_seed, "metrics": mean_metrics(list(by_seed.values()))}
    metrics = mean_metrics([row["metrics"] for row in results.values()])
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json(output, {**evaluation, "scene_count": len(results), "metrics": metrics, "results": results})
    print(json.dumps(metrics, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    builder = commands.add_parser("prepare", help="Extract fixed RGB views and scoring references.")
    builder.add_argument("data", type=Path, help="Downloaded HABI-Bench directory.")
    builder.add_argument("output", type=Path)
    builder.add_argument("--views", type=int, choices=VIEW_COUNTS, default=8)
    builder.add_argument("--seed", type=int, choices=SEEDS, help="Prepare one seed (default: all three).")
    builder.add_argument("--scenes", nargs="+", metavar="SCENE_ID")
    scorer = commands.add_parser("score", help="Score predicted depths and camera poses on CPU.")
    scorer.add_argument("prepared", type=Path)
    scorer.add_argument("predictions", type=Path)
    scorer.add_argument("--output", type=Path, default=Path("geometry_scores.json"))
    args = parser.parse_args()
    try:
        if args.command == "prepare":
            seeds = [args.seed] if args.seed is not None else list(SEEDS)
            prepare(args.data, args.output, args.views, seeds, args.scenes)
        else:
            score(args.prepared, args.predictions, args.output)
    except (OSError, KeyError, IndexError, ValueError, RuntimeError, av.FFmpegError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
