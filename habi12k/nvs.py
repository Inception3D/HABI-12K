"""Prepare HABI-Bench perspective views and score novel-view predictions."""

import argparse
from contextlib import ExitStack
import hashlib
from itertools import islice
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import av
import cv2
import numpy as np
from PIL import Image

from .scene import Scene


VIEW_COUNTS = (2, 4, 8, 16)
MANIFEST = Path(__file__).with_name("nvs_views.json")
METRICS = ("psnr", "ssim", "lpips_vgg")


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def perspective_maps(panorama_size: tuple[int, int], intrinsics: list, size: int):
    height, width = panorama_size
    fx, cx = intrinsics[0][0], intrinsics[0][2]
    fy, cy = intrinsics[1][1], intrinsics[1][2]
    pixels = np.arange(size, dtype=np.float32)
    x, y = np.meshgrid((pixels - cx) / fx, (pixels - cy) / fy)
    mx = (np.arctan2(x, 1) / (2 * np.pi) + 0.5) * width - 0.5
    my = (np.arctan2(y, np.sqrt(1 + x * x)) / np.pi + 0.5) * height - 0.5
    return mx.astype(np.float32), my.astype(np.float32)


def prepare_scene(source: Path, output: Path, entry: dict, views: int, size: int) -> None:
    metadata_path = source / "transforms.json"
    checksum = hashlib.sha256(metadata_path.read_bytes()).hexdigest()
    if checksum != entry["transforms_sha256"]:
        raise ValueError(f"{metadata_path}: use the dataset revision recorded in the NVS manifest")

    scene = Scene(source)
    intrinsic = entry["intrinsics"]
    settings = scene.metadata["settings"]
    maps = perspective_maps((settings["height"], settings["width"]), intrinsic, size)
    frames = scene.metadata["frames"]
    cameras = {}
    paths = {}
    for role, indices in (("context", entry["context"][str(views)]), ("targets", entry["target"])):
        (output / role).mkdir(parents=True)
        cameras[role] = []
        for index in indices:
            path = f"{role}/{index:06d}.png"
            paths[index] = output / path
            cameras[role].append({
                "index": index,
                "rgb": path,
                "timestamp_seconds": frames[index]["timestamp_seconds"],
                "camera_to_world_cv_m": frames[index]["camera_to_world_cv_m"],
            })

    remaining = set(paths)
    with ExitStack() as stack:
        video = scene._open_video(stack, "rgb")
        for index, frame in enumerate(islice(video, max(paths) + 1)):
            if index in remaining:
                panorama = scene._video_rgb(frame, "rgb", index)
                crop = cv2.remap(panorama, *maps, interpolation=cv2.INTER_LINEAR)
                Image.fromarray(crop).save(paths[index])
                remaining.remove(index)
    if remaining:
        raise ValueError(f"{source / 'rgb.mkv'}: missing frames {sorted(remaining)}")
    write_json(output / "cameras.json", {
        "width": size,
        "height": size,
        "intrinsic_matrix": intrinsic,
        **cameras,
    })


def prepare(data: Path, output: Path, views: int, scenes: list[str] | None) -> None:
    manifest = read_json(MANIFEST)
    names = list(dict.fromkeys(scenes)) if scenes else list(manifest["scenes"])
    unknown = set(names) - manifest["scenes"].keys()
    if unknown:
        raise ValueError(f"Scenes outside the NVS split: {', '.join(sorted(unknown))}")
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as directory:
        stage = Path(directory) / "nvs"
        stage.mkdir()
        for number, name in enumerate(names, start=1):
            prepare_scene(data / name, stage / name, manifest["scenes"][name], views,
                          manifest["image_size"])
            print(f"[{number}/{len(names)}] {name}", flush=True)
        write_json(stage / "evaluation.json", {
            "protocol": manifest["protocol"],
            "dataset_revision": manifest["dataset_revision"],
            "context_views": views,
            "scenes": names,
        })
        stage.rename(output)


def load_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0


def load_prediction(path: Path) -> np.ndarray:
    float_path = path.with_suffix(".npy")
    if float_path.is_file():
        return np.load(float_path, allow_pickle=False).astype(np.float32)
    return load_rgb(path.with_suffix(".png"))


def mean_metrics(rows) -> dict:
    return {name: float(np.mean([row[name] for row in rows])) for name in METRICS}


def score(prepared: Path, predictions: Path, output: Path, device: str) -> None:
    import lpips
    from skimage.metrics import structural_similarity
    import torch

    evaluation = read_json(prepared / "evaluation.json")
    perceptual = lpips.LPIPS(net="vgg", version="0.1", verbose=False).to(device).eval()

    def tensor(rgb: np.ndarray):
        rgb8 = np.rint(rgb * 255)
        return torch.from_numpy(rgb8).permute(2, 0, 1)[None].to(device) / 127.5 - 1

    scenes = {}
    for scene in evaluation["scenes"]:
        root = prepared / scene
        cameras = read_json(root / "cameras.json")
        targets = []
        for target in cameras["targets"]:
            index = target["index"]
            path = predictions / scene / f"{index:06d}"
            gt = load_rgb(root / target["rgb"])
            pred = load_prediction(path)
            if pred.shape != gt.shape or not np.isfinite(pred).all() or pred.min() < 0 or pred.max() > 1:
                raise ValueError(f"{path}: expected an RGB prediction with shape {gt.shape} in [0, 1]")
            mse = float(np.mean((pred - gt) ** 2))
            with torch.inference_mode():
                lpips_vgg = float(perceptual(tensor(pred), tensor(gt)).item())
            targets.append({
                "index": index,
                "psnr": -10 * math.log10(max(mse, 1e-12)),
                "ssim": float(structural_similarity(
                    gt, pred, channel_axis=-1, data_range=1.0,
                    gaussian_weights=True, sigma=1.5, use_sample_covariance=False,
                )),
                "lpips_vgg": lpips_vgg,
            })
        scenes[scene] = {"targets": targets, "metrics": mean_metrics(targets)}
    summary = mean_metrics([row["metrics"] for row in scenes.values()])
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json(output, {
        **evaluation,
        "scene_count": len(scenes),
        "metrics": summary,
        "results": scenes,
    })
    print(json.dumps({"scene_count": len(scenes), **summary}, indent=2))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    builder = commands.add_parser("prepare", help="Extract perspective views from HABI-Bench panoramas.")
    builder.add_argument("data", type=Path, help="Downloaded HABI-Bench directory.")
    builder.add_argument("output", type=Path)
    builder.add_argument("--views", type=int, choices=VIEW_COUNTS, default=8)
    builder.add_argument("--scenes", nargs="+", metavar="SCENE_ID")
    scorer = commands.add_parser("score", help="Score model predictions of the fixed target views.")
    scorer.add_argument("prepared", type=Path)
    scorer.add_argument("predictions", type=Path)
    scorer.add_argument("--output", type=Path, default=Path("nvs_scores.json"))
    scorer.add_argument("--device", default="cpu", help="Torch device for LPIPS, such as cuda or cpu.")
    args = parser.parse_args()
    try:
        if args.command == "prepare":
            prepare(args.data, args.output, args.views, args.scenes)
        else:
            score(args.prepared, args.predictions, args.output, args.device)
    except (OSError, KeyError, IndexError, ValueError, RuntimeError, av.FFmpegError) as error:
        parser.exit(1, f"{error}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
