# HABI-12K

HABI-12K is a synthetic indoor 3D dataset with 12,081 scenes and 2.16 million `2048 × 1024` panoramas. Each observation pairs RGB with metric depth, world-space shading normals, and a camera pose along a continuous trajectory. HABI-Bench contains 115 held-out scenes for camera estimation, depth prediction, and novel view synthesis.

**Paper** · [arXiv](https://arxiv.org/abs/2611.37118) | **Dataset** · [Hugging Face](https://huggingface.co/datasets/Inception3D/HABI-12K) | **Project page** · [HABI-12K](https://sibo2rr.github.io/HABI-12K/)

## Roadmap

- [x] Release the full dataset, including RGB, normals, depth, and camera poses.
- [x] Fix overly short camera trajectories in affected scenes.
- [x] Re-run HABI-Bench evaluations with the updated camera trajectories.
- [x] Release Blender source files for HABI-Bench.
- [ ] Fix the normal and depth map (in progress).
- [ ] Release 720p perspective videos at 24 fps.

## Download

Run the downloader from the cloned repository with Python 3.10 or later.

```bash
python -m pip install 'huggingface_hub>=1.0,<2'

# Download all files in the published 1K group.
python scripts/download.py --groups 1K

# Download only RGB videos from all published groups.
python scripts/download.py --modalities rgb

# Download RGB videos and camera metadata from 1K for use with the loader.
python scripts/download.py --groups 1K --modalities rgb metadata

# Preview the number and size of files for a selection.
python scripts/download.py --groups 1K --modalities rgb --dry-run
```

Use `--groups` to select one or more groups and `--modalities` to select any of `rgb`, `normal`, `depth`, and `metadata`. The loader requires `metadata` (`transforms.json`) and uses depth when reading normals. Omit `--groups` to include all currently published groups. Files keep their repository paths under `HABI-12K/`. Use `--output-dir` to choose another destination. Rerun the same command to resume a download via `https://hf-mirror.com`.

## Data format

The main dataset is organized into `1K` through `12K`, and the held-out scenes are under `HABI-Bench`. Every group uses the scene layout shown under `1K/`.

```text
HABI-12K/
├── 1K/
│   └── <scene_id>/
│       ├── rgb.mkv
│       ├── normal.mkv
│       ├── depth.h5
│       └── transforms.json
├── 2K/
├── ...
├── 12K/
└── HABI-Bench/
    └── <scene_id>/
```

Blender Cycles renders RGB panoramas and normal maps at 256 samples per pixel (spp) and depth maps at 1 spp.

| File | Contents |
| --- | --- |
| `rgb.mkv` | RGB panoramas in a Matroska container with HEVC, `libx265`, CRF 6, and `yuv444p10le`. |
| `normal.mkv` | World-space shading normals encoded as RGB and stored with the same lossy video settings. After converting the video frame to RGB8, decode each vector as `2 * rgb / 255 - 1` and normalize it on valid pixels. |
| `depth.h5` | One HDF5 file per scene. The `depth` dataset stores float16 ray distances in meters in `(frame, height, width)` order. Each frame occupies one chunk with byte shuffle, lossless Zstandard level 19 compression, and a Fletcher32 checksum. |
| `transforms.json` | Frame indices, trajectory timestamps, projection metadata, and camera transforms. `camera_to_world_cv_m` maps OpenCV camera coordinates (+X right, +Y down, +Z forward) to world coordinates in meters. Equirectangular frames have `intrinsic_matrix: null`. |

The HDF5 frame index and decoded video display order use the same zero-based index as `frames[].index` in `transforms.json`. The videos are packaged at 30 fps, while the trajectories were sampled at 2 Hz. Use `frames[].timestamp_seconds` for the trajectory time. The original PNG and EXR paths in `transforms.json` preserve the frame numbering.

The HDF5 depth values preserve the original EXR float16 `V` channel. Depth is valid where it is finite, positive, and below the camera's far clip distance in meters. The loader also supports earlier gzip-compressed `depth.h5` files and scenes with per-frame `depth/*.exr` files.

### Color handling

Blender exports 8-bit RGB PNGs using `save_render(..., scene=scene)`. The RGB export uses each source scene's color-management settings, including its view transform. The normal PNGs use Blender's Raw view transform for the encoded vector components.

FFmpeg uses its default RGB-to-YCbCr conversion when packaging the PNGs as HEVC video in `yuv444p10le`.

The loader decodes both videos to full-range RGB8 using each frame's matrix and range tags. It uses BT.601 for unspecified matrices and limited range for unspecified ranges.

## Usage

Install the loader with Python 3.12 or later from the cloned repository.

```bash
python -m pip install .
```

Open a scene directory and stream aligned frames.

```python
from habi12k import Scene

scene = Scene("/path/to/HABI-12K/1K/<scene_id>")
for frame in scene.iter_frames(start=0, stop=min(8, len(scene))):
    rgb = frame["rgb"]                       # H × W × 3, uint8
    depth_m = frame["depth_m"]               # H × W, float32
    normal_world = frame["normal_world"]     # H × W × 3, float32
    valid = frame["valid_mask"]              # H × W, bool
    camera_to_world = frame["camera_to_world_cv_m"]  # 4 × 4, float32
    timestamp = frame["timestamp_seconds"]   # Seconds along the trajectory
```

`start` is inclusive and `stop` is exclusive. Omit `stop` to read to the end. For RGB-only reading, pass `modalities=("rgb",)`. For depth-only reading, `scene.read_frame(index, modalities=("depth",))` reads the requested depth frame directly. The video decoders start at the beginning of the scene, so use one `iter_frames` call for a range of nearby frames. When requesting normals, the loader reads depth to build the validity mask and returns zero vectors at invalid pixels.

Validate a scene by decoding both video streams and checking the depth data against the expected frame count and dimensions.

```bash
python -m habi12k validate "/path/to/HABI-12K/1K/<scene_id>"
```

## Novel view synthesis benchmark

Install the NVS evaluation dependencies from the cloned repository.

```bash
python -m pip install '.[nvs]'
```

Download the `HABI-Bench` RGB videos and camera metadata.

```bash
python scripts/download.py --groups HABI-Bench --modalities rgb metadata
```

Extract the fixed `512 × 512` perspective context and target views with `--views` set to `2`, `4`, `8`, or `16`.

```bash
python -m habi12k.nvs prepare HABI-12K/HABI-Bench nvs_eval_8 --views 8
```

Each prepared scene directory contains `cameras.json`, `context/<index>.png`, and `targets/<index>.png`. Save predicted target views as `<predictions>/<scene_id>/<index:06d>.png` (or `.npy` float arrays in `[0, 1]`), then compute PSNR, SSIM, and LPIPS (VGG).

Use the original floating-point renders to reproduce PSNR and SSIM computed before PNG quantization. The scorer prefers `.npy` when both formats exist and rounds RGB to 8 bits for LPIPS, following the paper evaluation.

```bash
python -m habi12k.nvs score nvs_eval_8 predictions_8 --output nvs_scores_8.json --device cuda
```

## Multi-view geometry benchmark

Reconstruct the depths and camera poses of the **input views** from RGB. Choose 8, 16, or 32 views. Each of the 115 scenes has three fixed selections (seeds 20261101, 20261102, and 20261103). Within a seed, each larger set includes the smaller sets. Models receive the RGB images in chronological order.

Install the geometry tools from this repository with Python 3.12 or later. Download RGB, depth, and metadata for HABI-Bench.

If you prepared an earlier split, refresh the data with the download command below and rerun `prepare` in a new output directory for each view count. The [geometry manifest](habi12k/geometry_views.json) records the dataset revision and selected frames.

```bash
python -m pip install '.[geometry]' 'huggingface_hub>=1.0,<2'
python scripts/download.py --groups HABI-Bench --modalities rgb depth metadata
python -m habi12k.geometry prepare HABI-12K/HABI-Bench geometry_eval_8 --views 8
```

Preparation extracts 512 × 512 RGB images and reference camera-Z depths in meters. Each scene contains `rgb/<index:06d>.png`, `views.json` with integer frame indices for each seed, and a `ground_truth/` directory used for scoring. Give the model only the RGBs listed under that seed's `frame_ids`. Prepare each view count in a separate directory. For a smaller run, pass `--seed 20261101` and/or `--scenes <scene_id> ...`.

Save predictions for each trial under `predictions_8/<scene_id>/seed<seed>/`. The two arrays use the order in `views.json`. This example assumes the model has already produced the depths and poses.

```python
import json
from pathlib import Path

import numpy as np

seed = 20261101
scene_id = "hospitality-hotel_guest_room-16c1dec865a959c882721aa45829291a"
scene = Path("geometry_eval_8") / scene_id
indices = json.loads((scene / "views.json").read_text())[str(seed)]["frame_ids"]
frame_ids = [f"{index:06d}" for index in indices]
out = Path("predictions_8") / scene_id / f"seed{seed}"
out.mkdir(parents=True, exist_ok=True)
np.save(out / "depth.npy", np.asarray(predicted_z_depth, dtype=np.float32))
np.savez(out / "cameras.npz", frame_ids=frame_ids, camera_to_world=predicted_c2w)
```

`depth.npy` holds finite, positive camera-Z depths with shape `(views, 512, 512)`, in one scale shared across the trial. `camera_to_world` has shape `(views, 4, 4)` and uses OpenCV axes (+X right, +Y down, +Z forward) in a shared world frame. Convert world-to-camera predictions by inverting each matrix. The scorer checks the six-digit frame IDs against the trial before comparing the arrays.

```bash
python -m habi12k.geometry score geometry_eval_8 predictions_8 --output geometry_scores_8.json
```

The CPU scorer reports the following four metrics.

| JSON field | Definition |
|---|---|
| `abs_rel` ↓ | Mean absolute relative depth error on valid reference pixels. Within each trial, one scale is fitted as median reference depth divided by median predicted depth across all scored views. |
| `delta1_percent` ↑ | Percentage of valid pixels with a scaled depth ratio below 1.25 in both directions. |
| `ate_m` ↓ | Root mean squared camera-center error in meters after Umeyama Sim(3) alignment. |
| `auc30_percent` ↑ | Mean percentage of camera pairs whose pose error is below each integer threshold from 1° to 30°. Pair error is the larger of the relative rotation angle and the directed translation angle. The paper's scorer assigns a 90° translation error to pairs with coincident reference or predicted camera centers. |

The JSON contains each trial, each scene's mean over the selected seeds, and the equally weighted mean over scenes. `all_views` scores the entire input set. `fixed_8_views` fits and scores the same eight anchor views at every budget.

## License

- **Dataset** · [Creative Commons Attribution-NonCommercial 4.0 International (CC-BY-NC-4.0)](https://creativecommons.org/licenses/by-nc/4.0/)
- **Dataset loading code** · [Apache License 2.0 (Apache-2.0)](LICENSE)

For commercial use of the dataset, please contact <chenanpei@westlake.edu.cn>.

## Citation

```bibtex
@misc{wu2026habi12ksyntheticindoorworld,
  title         = {HABI-12K: A Synthetic Indoor World Dataset},
  author        = {Sibo Wu and Xiaoqian Liang and Zidu Wang and Anpei Chen},
  year          = {2026},
  eprint        = {2611.37118},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2611.37118},
}
```
