"""Read-only discovery and bounded random access for LeWM HDF5 trajectories."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np

try:
    import hdf5plugin  # noqa: F401  Register filters used by some releases.
except ImportError:
    pass


ALIASES = {
    "rgb": ("pixels", "rgb", "images", "image", "rgb_image", "observations", "observation"),
    "action": ("action", "actions"),
    "length": ("ep_len", "episode_lengths", "episode_length", "lengths"),
    "offset": ("ep_offset", "episode_offsets", "episode_offset", "offsets"),
    "episode": ("episode_idx", "ep_idx", "episode_id", "trajectory_id", "traj_idx"),
    "step": ("step_idx", "step_id", "timestep", "frame_idx"),
}


@dataclass(frozen=True)
class Episode:
    start: int
    length: int


def image_field(ds: h5py.Dataset) -> bool:
    return (
        ds.ndim == 4
        and ds.dtype.kind in "uif"
        and (ds.shape[-1] in (1, 3, 4) or ds.shape[1] in (1, 3, 4))
    )


def _column_key(path: str) -> str:
    return path.rsplit("/", 1)[-1].lower()


class Trajectories:
    """Read row-aligned HDF5 fields. Load episode metadata and requested row slices only."""

    def __init__(self, path: Path, roles: dict[str, str] | None = None):
        self.path = path
        self.h5 = h5py.File(path, "r", rdcc_nbytes=16 * 1024 * 1024)
        self.fields: dict[str, h5py.Dataset] = {}
        try:
            self.h5.visititems(self._visit)
            self.roles = self._roles(roles or {})
            self.rows = self.field("rgb").shape[0]
            self.episodes = self._episodes()
        except Exception:
            self.h5.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *_exc) -> None:
        self.h5.close()

    def _visit(self, name, value):
        if isinstance(value, h5py.Dataset):
            self.fields[name] = value

    def _roles(self, overrides: dict[str, str]) -> dict[str, str]:
        unknown = set(overrides) - ALIASES.keys()
        if unknown:
            raise ValueError(f"Unknown role overrides {sorted(unknown)}")
        roles = {}
        for role, names in ALIASES.items():
            paths = [key for key in self.fields if _column_key(key) in names]
            if role == "rgb":
                images = [key for key, ds in self.fields.items() if image_field(ds)]
                encoded = [
                    key
                    for key in paths
                    if self.fields[key].ndim == 1 and self.fields[key].dtype.kind in "OSV"
                ]
                paths = [key for key in paths if key in images] or images or encoded
            if role in overrides:
                key = overrides[role].lstrip("/")
                if key not in self.fields:
                    raise ValueError(f"Role {role} references missing HDF5 field {key}")
                roles[role] = key
            elif len(paths) == 1:
                roles[role] = paths[0]
            elif len(paths) > 1:
                raise ValueError(f"Ambiguous {role} fields {paths}. Set roles in Trajectories().")
        if not {"rgb", "action"} <= roles.keys():
            raise ValueError(
                f"Missing RGB/action field in {list(self.fields)}. Check the HDF5 field names."
            )
        rgb, actions = (self.fields[roles[k]] for k in ("rgb", "action"))
        if not rgb.ndim or not actions.ndim or rgb.shape[0] != actions.shape[0]:
            raise ValueError("RGB and action arrays require the same row count")
        if not rgb.shape[0] or actions.dtype.kind not in "ufib":
            raise ValueError("Require nonempty observations and numeric actions")
        return roles

    def has(self, role: str) -> bool:
        return role in self.roles

    def field(self, role: str) -> h5py.Dataset:
        return self.fields[self.roles[role]]

    def _meta(self, role: str, cut=slice(None)) -> np.ndarray:
        value = np.asarray(self.field(role)[cut])
        if value.ndim == 2 and value.shape[1] == 1:
            value = value[:, 0]
        if value.ndim != 1 or value.dtype.kind not in "iu":
            raise ValueError(
                f"{role} needs a one-dimensional integer column, got {value.shape} {value.dtype}"
            )
        return value.astype(np.int64, copy=False)

    def _episodes(self) -> list[Episode]:
        if self.has("length"):
            length = self._meta("length")
            starts = self._meta("offset") if self.has("offset") else np.cumsum(length) - length
            if len(starts) == len(length) + 1 and starts[-1] == self.rows:
                starts = starts[:-1]
        elif self.has("offset"):
            starts = self._meta("offset")
            if len(starts) and starts[-1] == self.rows:
                starts = starts[:-1]
            length = np.diff(np.r_[starts, self.rows])
        elif self.has("episode") or self.has("step"):
            role = "episode" if self.has("episode") else "step"
            prev = None
            starts_list = [0]
            for start in range(0, self.rows, 65536):
                values = self._meta(role, slice(start, start + 65536))
                if not len(values):
                    break
                if prev is not None and (
                    values[0] != prev if role == "episode" else values[0] == 0
                ):
                    starts_list.append(start)
                changes = values[1:] != values[:-1] if role == "episode" else values[1:] == 0
                starts_list.extend((start + 1 + np.flatnonzero(changes)).tolist())
                prev = values[-1]
            starts = np.asarray(starts_list, dtype=np.int64)
            length = np.diff(np.r_[starts, self.rows])
        else:
            raise ValueError("Episode metadata is required to prevent pairs that cross resets")

        if (
            not len(length)
            or len(length) != len(starts)
            or starts[0] != 0
            or np.any(length <= 0)
            or np.any(starts[1:] != (starts + length)[:-1])
            or starts[-1] + length[-1] != self.rows
        ):
            raise ValueError("Episode offsets and lengths must partition all observation rows")
        return [Episode(int(start), int(size)) for start, size in zip(starts, length)]


def json_value(value):
    if isinstance(value, np.ndarray):
        return json_value(value.tolist())
    if isinstance(value, np.generic):
        return json_value(value.item())
    if isinstance(value, dict):
        return {key: json_value(val) for key, val in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_value(x) for x in value]
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def write_json(path: Path, content) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(json_value(content), indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )


def native_controls(data, prefixes):
    raw = data.field("action")
    actions = np.concatenate(
        [
            raw[data.episodes[episode].start : data.episodes[episode].start + length - 1]
            for episode, length in sorted(prefixes)
        ]
    )
    if not np.isfinite(actions).all():
        raise ValueError(
            "Only finite observation-action transitions belong in the registered training set"
        )
    return actions
