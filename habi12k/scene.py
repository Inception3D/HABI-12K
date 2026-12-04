"""Read synchronized panoramas and camera poses from a scene directory."""

from collections.abc import Iterable, Iterator
from contextlib import ExitStack, closing
import json
from pathlib import Path

import av
import h5py
import numpy as np
import OpenEXR


MODALITIES = ("rgb", "depth", "normal")
VIDEO_MODALITIES = ("rgb", "normal")
Frame = dict[str, float | int | np.ndarray]

# FFmpeg AVColorSpace and AVColorRange IDs mapped to PyAV conversion options.
_VIDEO_COLOR_MATRICES = {
    1: "ITU709",
    2: "ITU601",  # Unspecified: legacy BT.601 fallback.
    4: "FCC",
    5: "ITU601",  # BT470BG
    6: "ITU601",  # SMPTE170M
    7: "SMPTE240M",
    9: "BT2020",  # BT.2020 non-constant luminance
}
_VIDEO_COLOR_RANGES = {
    0: "MPEG",  # Unspecified: legacy limited-range fallback.
    1: "MPEG",
    2: "JPEG",
}


class Scene:
    """A directory containing one packaged HABI-12K trajectory."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._depth_path = self.path / "depth.h5"
        with (self.path / "transforms.json").open(encoding="utf-8") as handle:
            self.metadata = json.load(handle)

        self._frames = self.metadata["frames"]
        if not self._frames or len(self._frames) != self.metadata["frame_count"]:
            raise ValueError(f"{self.path}: inconsistent frame count in transforms.json")
        if any(frame["index"] != index for index, frame in enumerate(self._frames)):
            raise ValueError(f"{self.path}: expected contiguous frame indices starting at zero")

        settings = self.metadata["settings"]
        self._shape = (settings["height"], settings["width"])
        self._far_clip_m = (
            self.metadata["clip_end_scene_units"] * self.metadata["meters_per_blender_unit"]
        )

    def __len__(self) -> int:
        return len(self._frames)

    def read_frame(self, index: int, *, modalities: Iterable[str] = MODALITIES) -> Frame:
        """Read one frame by its zero-based index."""
        with closing(self.iter_frames(start=index, stop=index + 1, modalities=modalities)) as frames:
            return next(frames)

    def iter_frames(
        self, start: int = 0, stop: int | None = None, *, modalities: Iterable[str] = MODALITIES
    ) -> Iterator[Frame]:
        """Stream selected modalities in display order over the half-open range [start, stop)."""
        stop = len(self) if stop is None else stop
        if not 0 <= start <= stop <= len(self):
            raise IndexError(f"{self.path}: frame range [{start}, {stop}) outside [0, {len(self)})")

        requested = set(modalities)
        unknown = requested.difference(MODALITIES)
        if unknown:
            raise ValueError(f"Unknown modalities: {', '.join(sorted(unknown))}")
        if start == stop:
            return

        with ExitStack() as stack:
            needs_depth = bool(requested.intersection(("depth", "normal")))
            depth_dataset = self._open_depth(stack) if needs_depth else None
            videos = {
                name: self._open_video(stack, name) for name in VIDEO_MODALITIES if name in requested
            }
            for index in range(0 if videos else start, stop):
                images = {}
                for name, video in videos.items():
                    image = next(video, None)
                    if image is None:
                        path = self.path / f"{name}.mkv"
                        raise ValueError(f"{path}: missing frame {index}")
                    if index >= start:
                        images[name] = self._video_rgb(image, name, index)
                if index >= start:
                    depth = self._read_depth(index, depth_dataset) if needs_depth else None
                    yield self._assemble_frame(index, images, requested, depth)

            if stop == len(self):
                for name, video in videos.items():
                    if next(video, None) is not None:
                        path = self.path / f"{name}.mkv"
                        raise ValueError(f"{path}: extra frames after {stop}")

    def validate(self) -> None:
        """Check the depth layout and decode every frame in the scene."""
        legacy_dir = self.path / "depth"
        if not self._depth_path.is_file() and legacy_dir.is_dir():
            expected = {f"{index:06d}.exr" for index in range(len(self))}
            actual = {path.name for path in legacy_dir.glob("*.exr")}
            if actual != expected:
                missing = sorted(expected - actual)
                extra = sorted(actual - expected)
                raise ValueError(f"{legacy_dir}: missing {missing[:5]}, extra {extra[:5]}")
        for _ in self.iter_frames():
            pass

    def _open_video(self, stack: ExitStack, name: str) -> Iterator[av.VideoFrame]:
        path = self.path / f"{name}.mkv"
        container = stack.enter_context(av.open(str(path)))
        streams = container.streams.video
        if len(streams) != 1 or streams[0].codec_context.name != "hevc":
            raise ValueError(f"{path}: expected one HEVC video stream")
        return container.decode(video=0)

    def _video_rgb(self, frame: av.VideoFrame, name: str, index: int) -> np.ndarray:
        if (frame.height, frame.width) != self._shape or frame.format.name != "yuv444p10le":
            path = self.path / f"{name}.mkv"
            raise ValueError(f"{path}: unexpected dimensions or pixel format at frame {index}")

        matrix_id = int(frame.colorspace)
        range_id = int(frame.color_range)
        matrix = _VIDEO_COLOR_MATRICES.get(matrix_id)
        source_range = _VIDEO_COLOR_RANGES.get(range_id)
        if matrix is None or source_range is None:
            path = self.path / f"{name}.mkv"
            raise ValueError(
                f"{path}: unsupported color metadata at frame {index}: "
                f"matrix={matrix_id}, range={range_id}"
            )
        return frame.to_ndarray(
            format="rgb24",
            src_colorspace=matrix,
            src_color_range=source_range,
            dst_color_range="JPEG",
        )

    def _open_depth(self, stack: ExitStack) -> h5py.Dataset | None:
        if not self._depth_path.is_file():
            if not (self.path / "depth").is_dir():
                raise FileNotFoundError(f"{self.path}: expected depth.h5 or depth/*.exr")
            return None

        import hdf5plugin  # noqa: F401  (registers the Zstandard filter)

        handle = stack.enter_context(h5py.File(self._depth_path, "r"))
        if handle.attrs.get("schema_version") != "habi-depth-v1":
            raise ValueError(f"{self._depth_path}: unsupported depth schema")
        depth = handle.get("depth")
        if not isinstance(depth, h5py.Dataset):
            raise ValueError(f"{self._depth_path}: missing depth dataset")
        shape = (len(self), *self._shape)
        if depth.shape != shape or depth.dtype != np.dtype("<f2") or depth.attrs.get("units") != "m":
            raise ValueError(f"{self._depth_path}: expected float16 depth in meters with shape {shape}")
        return depth

    def _read_depth(self, index: int, dataset: h5py.Dataset | None) -> np.ndarray:
        if dataset is not None:
            return dataset[index].astype(np.float32)

        path = self.path / "depth" / f"{index:06d}.exr"
        with OpenEXR.File(str(path), separate_channels=True) as image:
            channel = image.channels().get("V")
            if channel is None:
                raise ValueError(f"{path}: missing V depth channel")
            pixels = channel.pixels
            if pixels.shape != self._shape or pixels.dtype != np.float16:
                raise ValueError(f"{path}: unexpected depth dimensions or dtype")
            return pixels.astype(np.float32)

    def _assemble_frame(
        self, index: int, images: dict[str, np.ndarray], requested: set[str], depth: np.ndarray | None
    ) -> Frame:
        metadata = self._frames[index]
        pose = np.asarray(metadata["camera_to_world_cv_m"], dtype=np.float32)
        if pose.shape != (4, 4) or not np.isfinite(pose).all():
            raise ValueError(f"{self.path}: invalid camera_to_world_cv_m at frame {index}")
        result: Frame = {
            "index": index,
            "timestamp_seconds": float(metadata["timestamp_seconds"]),
            "camera_to_world_cv_m": pose,
        }
        if "rgb" in requested:
            result["rgb"] = images["rgb"]
        if depth is not None:
            valid = np.isfinite(depth) & (depth > 0) & (depth < self._far_clip_m)
            result["valid_mask"] = valid
            if "depth" in requested:
                result["depth_m"] = depth
            if "normal" in requested:
                normal = images["normal"].astype(np.float32) / 127.5 - 1.0
                normal /= np.maximum(np.linalg.norm(normal, axis=-1, keepdims=True), 1e-8)
                normal[~valid] = 0
                result["normal_world"] = normal
        return result
