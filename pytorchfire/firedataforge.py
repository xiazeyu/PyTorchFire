"""Bridge between [FireDataForge](https://github.com/xiazeyu/FireDataForge) outputs and PyTorchFire.

Reads a FireDataForge event directory (`<layer>.npz`; legacy `<layer>.npy` from
0.1/0.2 also readable, though FireDataForge 0.3 changed value/timestamp
conventions and recommends regenerating) and maps its harmonized layers onto
[`WildfireModel`][pytorchfire.WildfireModel]:

```python
from pytorchfire import load_event

event = load_event('output/CA3432611848120191010')
model = event.build_model()
for _ in range(100):
    model.compute()
```

Reading outputs requires no extra dependencies beyond base PyTorchFire (uses
`firedataforge.load_numpy` when installed, else plain `numpy`). Install the
producer with `pip install "pytorchfire[firedataforge]"`.

Layer-to-input mapping
----------------------

| `WildfireModel` input | FireDataForge layer(s) | Mapping |
|-----------------------|------------------------|---------|
| `slope` | `elevation` | [`calculate_slope`][pytorchfire.utils.calculate_slope] at `resolution` |
| `p_veg` | `canopy_cover` (%) | mean-centered piecewise rescale `[min, mean, max] -> [p_veg_low, 0, p_veg_high]` (default `[-0.4, 0, 0.35]`) |
| `p_den` | `canopy_bulk_density` | mean-centered piecewise rescale `[min, mean, max] -> [p_den_low, 0, p_den_high]` (default `[-0.2, 0, 0.4]`) |
| `wind_velocity` / `wind_towards_direction` | `u10`, `v10` (coarse HRRR) | bilinear resize to grid, then [`convert_wind_components_to_velocity_and_direction`][pytorchfire.utils.convert_wind_components_to_velocity_and_direction] |
| `initial_ignition` | `burn_perimeter` (frame 0) | earliest perimeter (falls back to `fireline`, else central seed) |
| calibration target | `burn_perimeter` (frame -1 / all) | [`target`][pytorchfire.firedataforge.FireDataForgeEvent.target] / [`target_series`][pytorchfire.firedataforge.FireDataForgeEvent.target_series] |

`p_fuel`, `temperature`, and `T_ref` are not supplied by FireDataForge 0.3 and
keep `WildfireModel` defaults unless passed explicitly.

Time cursor & stale layers
--------------------------

FireDataForge 0.3 timestamps are **UTC-naive** (HRRR is 1-hourly over CONUS and
3-hourly over Alaska) and may contain gaps. Use
[`EventClock`][pytorchfire.firedataforge.EventClock] (`event.clock(dt)`) to
advance a wall-clock cursor and swap frames only when each timestamp is reached
(holding the last valid frame across gaps; `None` before a layer's first
timestamp):

```python
from datetime import timedelta

clock = event.clock(timedelta(hours=1))
for _ in range(steps):
    clock.apply_wind(model)
    model.compute()
    clock.tick()
```

Files marked failed, skipped, or in `stale_files` by `task_summary.json` (e.g.
after a partial `--only` rerun) are hidden. Directories without a readable
`task_summary.json` expose all layer files on disk.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timedelta
from typing import Any, Optional

import numpy as np
import torch

from .model import WildfireModel
from .utils import calculate_slope, convert_wind_components_to_velocity_and_direction

__all__ = [
    "FireDataForgeEvent",
    "EventClock",
    "load_event",
]


def _center_scale(values: np.ndarray, low: float, high: float) -> np.ndarray:
    """Mean-center ``values`` and piecewise-rescale ``[min, mean, max] -> [low, 0, high]``."""
    arr = np.asarray(values, dtype=np.float32)
    finite = np.isfinite(arr)
    if not finite.any():
        return np.zeros_like(arr)
    mn, mx = float(arr[finite].min()), float(arr[finite].max())
    mean = float(arr[finite].mean())
    centered = np.where(finite, arr, mn) - mean
    out = np.zeros_like(centered)
    if mx > mean:  # above-mean fuel -> (0, high]
        out = np.where(centered > 0, centered * (high / (mx - mean)), out)
    if mn < mean:  # below-mean fuel -> [low, 0)
        out = np.where(centered < 0, centered * (low / (mn - mean)), out)
    return out


class _DictLayer:
    """Attribute-style view over a FireDataForge layer dict loaded via ``numpy``."""

    def __init__(self, payload: dict):
        self._payload = payload

    def __getattr__(self, name):
        try:
            return self._payload[name]
        except KeyError as exc:  # pragma: no cover - defensive
            raise AttributeError(name) from exc


#: Supported layer extensions (current ``.npz`` first, legacy ``.npy`` second).
_LAYER_EXTS = (".npz", ".npy")


def _layer_path(event_dir: str, name: str,
                excluded: frozenset = frozenset()) -> Optional[str]:
    """Return path to ``name`` in ``event_dir`` skipping ``excluded`` filenames, or ``None``."""
    for ext in _LAYER_EXTS:
        path = os.path.join(event_dir, name + ext)
        if name + ext not in excluded and os.path.exists(path):
            return path
    return None


#: Event metadata files never invalidated by ``task_summary.json``.
_NON_RASTER_LAYERS = ("task_info", "coordinates")

#: Summary group keys that map to multiple raster files.
_SUMMARY_GROUPS = {
    "landfire": ("canopy_bulk_density", "canopy_cover"),
    "hrrr": ("r2", "u10", "v10"),
}


def _stale_files(event_dir: str) -> frozenset:
    """Return filenames invalidated by ``task_summary.json`` (stale or non-``ok`` entries)."""
    try:
        with open(os.path.join(event_dir, "task_summary.json"), encoding="utf-8") as fh:
            entries = json.load(fh)["layers"].items()
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return frozenset()

    def listed(entry: dict, field: str) -> set:
        files = entry.get(field)
        return {f for f in files if isinstance(f, str)} if isinstance(files, list) else set()

    valid, stale, suspect = set(), set(), set()
    for key, entry in entries:
        if not isinstance(entry, dict):
            continue
        stale |= listed(entry, "stale_files")
        if entry.get("status", "ok") == "ok":
            valid |= listed(entry, "files")
        else:
            suspect |= listed(entry, "files") | set(_SUMMARY_GROUPS.get(key, (key,)))
    names = {f.removesuffix(".npz").removesuffix(".npy") for f in stale | suspect}
    suspect = {name + ext for name in names for ext in _LAYER_EXTS}
    return frozenset(
        f for f in stale | (suspect - valid)
        if os.path.splitext(f)[0] not in _NON_RASTER_LAYERS)


def _decode(obj):
    """Decode FireDataForge JSON type tags (datetime, tuple, ndarray, dict)."""
    if isinstance(obj, list):
        return [_decode(v) for v in obj]
    if isinstance(obj, dict):
        kind = obj.get("__fdf_type__")
        if kind == "datetime":
            return datetime.fromisoformat(obj["value"])
        if kind == "tuple":
            return tuple(_decode(v) for v in obj["value"])
        if kind == "ndarray":
            return np.asarray(obj["value"], dtype=obj["dtype"]).reshape(obj["shape"])
        if kind == "dict":
            return {_decode(k): _decode(v) for k, v in obj["items"]}
        return {k: _decode(v) for k, v in obj.items()}
    return obj


def _load_npz(path: str) -> _DictLayer:
    """Load a FireDataForge ``.npz`` layer with plain ``numpy`` (no pickle)."""
    with np.load(path) as handle:
        meta = _decode(json.loads(handle["meta"].item()))
        layout = meta.pop("layout", "stacked")
        n_frames = meta.pop("n_frames", None)
        if layout == "stacked":
            meta["data"] = list(handle["data"])
        elif layout == "ragged":
            frames = [k for k in handle.files if k.startswith("data_")]
            meta["data"] = [handle[k] for k in sorted(frames, key=lambda k: int(k[5:]))]
        # layout "json" (task_info) stores payload inside meta.
        if n_frames is not None and len(meta.get("data", [])) != n_frames:
            raise ValueError(
                f"Corrupt layer {path}: expected {n_frames} frames, found {len(meta.get('data', []))}")
    return _DictLayer(meta)


def _load_layer(path: str):
    """Load one layer via ``firedataforge.load_numpy`` if available, else ``numpy``."""
    try:
        import firedataforge
    except ImportError:
        if path.endswith(".npz"):
            return _load_npz(path)
        return _DictLayer(np.load(path, allow_pickle=True).item())
    return firedataforge.load_numpy(path)


def _as_numpy(value) -> np.ndarray:
    return np.asarray(value)


def _as_bool_mask(value) -> np.ndarray:
    arr = _as_numpy(value)
    if arr.dtype == np.bool_:
        return arr
    return np.isfinite(arr) & (arr > 0)


def _observed_stride(layer_obj) -> int:
    """Return frame stride skipping FireDataForge ``-t`` interpolated intermediate frames."""
    note = getattr(layer_obj, "note", None)
    data = getattr(layer_obj, "data", None)
    if isinstance(note, dict) and data:
        mult = note.get("interpolate")
        if isinstance(mult, int) and not isinstance(mult, bool) and mult > 0:
            stride = mult + 1
            if (len(data) - 1) % stride == 0:
                return stride
    return 1


def _resample_to_grid(arr: np.ndarray, shape: tuple, dtype: torch.dtype,
                      device) -> torch.Tensor:
    """Bilinearly resize a 2-D array onto ``shape`` (zeroing ``NaN``s first)."""
    tensor = torch.as_tensor(np.nan_to_num(_as_numpy(arr), nan=0.0)).to(
        dtype=dtype, device=device)
    if tuple(tensor.shape) == tuple(shape):
        return tensor
    resized = torch.nn.functional.interpolate(
        tensor[None, None], size=tuple(shape), mode="bilinear",
        align_corners=False)
    return resized[0, 0]


class FireDataForgeEvent:
    """Loaded FireDataForge event directory adapted for [`WildfireModel`][pytorchfire.WildfireModel].

    Attributes:
        event_dir (str): Event directory path.
        event_id (str): MTBS event ID (e.g. ``"CA3432611848120191010"``).
        name (str): Incident name.
        year (int): Fire year.
        resolution (float): Grid resolution in CRS units (meters).
        bounds (tuple): ``(minx, miny, maxx, maxy)`` in ``crs`` units.
        crs (str): CRS identifier (e.g. ``"EPSG:5070"`` or ``"EPSG:3338"``).
        shape (tuple): Grid shape ``(height, width)``.
        t_start: Event window start (UTC-naive ``datetime`` in FireDataForge 0.3).
        t_end: Event window end (UTC-naive ``datetime`` in FireDataForge 0.3).
    """

    def __init__(self, event_dir: str):
        """Open a FireDataForge event directory containing ``task_info.npz`` (or ``.npy``)."""
        if not os.path.isdir(event_dir):
            raise FileNotFoundError(f"Not a FireDataForge event directory: {event_dir}")
        self.event_dir = event_dir
        self._cache: dict = {}
        self._stale = _stale_files(event_dir)

        info_path = _layer_path(event_dir, "task_info")
        if info_path is None:
            raise FileNotFoundError(
                f"{event_dir} has no task_info.npz (or .npy); is it a FireDataForge event?")
        meta = dict(_load_layer(info_path).data[0])

        self.event_id = meta.get("event_id", os.path.basename(event_dir.rstrip("/")))
        self.name = meta.get("name")
        self.year = meta.get("year")
        self.resolution = float(meta.get("resolution", 30))
        self.bounds = tuple(meta["bounds"]) if meta.get("bounds") is not None else None
        self.crs = meta.get("crs")
        self.shape = tuple(meta["shape"])
        self.t_start = meta.get("t_start")
        self.t_end = meta.get("t_end")

    # -- raw layer access ---------------------------------------------------

    def has(self, name: str) -> bool:
        """Return ``True`` if a non-stale file exists for layer ``name``."""
        return _layer_path(self.event_dir, name, self._stale) is not None

    def layer(self, name: str):
        """Return cached layer object (``.data``, ``.timestamps``, ``.unit``, ``.categories``, ...)."""
        if name not in self._cache:
            path = _layer_path(self.event_dir, name, self._stale)
            if path is None:
                stale = _layer_path(self.event_dir, name)
                if stale is not None:
                    raise FileNotFoundError(
                        f"Layer '{name}' in {self.event_dir} is only available as a "
                        f"stale file from an earlier run ({os.path.basename(stale)}, "
                        f"see task_summary.json); rerun FireDataForge to refresh it")
                raise FileNotFoundError(
                    f"Layer '{name}' not found in {self.event_dir}")
            self._cache[name] = _load_layer(path)
        return self._cache[name]

    def frames(self, name: str) -> list:
        """Return all frames of layer ``name`` as ``numpy`` arrays."""
        return [_as_numpy(frame) for frame in self.layer(name).data]

    def frame(self, name: str, index: int = 0) -> np.ndarray:
        """Return frame ``index`` (``-1`` for latest) of layer ``name`` as a ``numpy`` array."""
        return _as_numpy(self.layer(name).data[index])

    def timestamps(self, name: str, observed_only: bool = False) -> Optional[list]:
        """Return per-frame UTC-naive timestamps of layer ``name``, or ``None``.

        When ``observed_only=True``, skips intermediate frames added by FireDataForge ``-t`` interpolation.
        """
        layer_obj = self.layer(name)
        stamps = getattr(layer_obj, "timestamps", None)
        if stamps is None or not observed_only:
            return stamps
        stride = _observed_stride(layer_obj)
        return list(stamps[::stride]) if stride > 1 else stamps

    def available_layers(self) -> list:
        """Return sorted non-stale file stems in ``event_dir`` (includes ``task_info`` / ``coordinates``)."""
        return sorted({
            os.path.splitext(f)[0] for f in os.listdir(self.event_dir)
            if f.endswith(_LAYER_EXTS) and f not in self._stale})

    # -- WildfireModel inputs ----------------------------------------------

    def slope(self, dtype: torch.dtype = torch.float32, device=None) -> torch.Tensor:
        """Terrain slope ``[H, W, 3, 3]`` (degrees) from ``elevation`` (zeros if absent)."""
        if not self.has("elevation"):
            return torch.zeros((*self.shape, 3, 3), dtype=dtype, device=device)
        elev = self.frame("elevation").astype(np.float32, copy=False)
        finite = np.isfinite(elev)
        if not finite.any():
            return torch.zeros((*self.shape, 3, 3), dtype=dtype, device=device)
        if not finite.all():
            elev = np.where(finite, elev, float(elev[finite].mean()))
        altitude = torch.as_tensor(elev, dtype=dtype, device=device)
        cell_size = torch.tensor(self.resolution, dtype=dtype, device=device)
        return calculate_slope(altitude, cell_size)

    def p_veg(self, layer: str = "canopy_cover", low: float = -0.4,
              high: float = 0.35, dtype: torch.dtype = torch.float32,
              device=None) -> torch.Tensor:
        """Vegetation-type factor ``[H, W]`` mean-centered to ``[low, 0, high]`` from ``layer``."""
        if not self.has(layer):
            return torch.zeros(self.shape, dtype=dtype, device=device)
        out = _center_scale(self.frame(layer), low, high)
        return torch.as_tensor(out, dtype=dtype, device=device)

    def p_den(self, layer: str = "canopy_bulk_density", low: float = -0.2,
              high: float = 0.4, dtype: torch.dtype = torch.float32,
              device=None) -> torch.Tensor:
        """Vegetation-density factor ``[H, W]`` mean-centered to ``[low, 0, high]`` from ``layer``."""
        if not self.has(layer):
            return torch.zeros(self.shape, dtype=dtype, device=device)
        out = _center_scale(self.frame(layer), low, high)
        return torch.as_tensor(out, dtype=dtype, device=device)

    def initial_ignition(self, layer: str = "burn_perimeter", index: int = 0,
                         device=None) -> torch.Tensor:
        """Boolean ignition mask ``[H, W]`` from ``layer`` (falls back to ``fireline``, else central seed)."""
        if self.has(layer):
            mask = _as_bool_mask(self.frame(layer, index))
        elif self.has("fireline"):
            frames = self.layer("fireline").data
            mask = _as_bool_mask(frames[index])
            if index == 0 and not mask.any():
                for frame in frames[1:]:
                    cand = _as_bool_mask(frame)
                    if cand.any():
                        mask = cand
                        break
            if not mask.any():
                mask = self._center_seed()
        else:
            mask = self._center_seed()
        return torch.as_tensor(mask, dtype=torch.bool, device=device)

    def _center_seed(self) -> np.ndarray:
        mask = np.zeros(self.shape, dtype=bool)
        h, w = self.shape
        mask[h // 2 - 1:h // 2 + 1, w // 2 - 1:w // 2 + 1] = True
        return mask

    def wind_frame_index(self, when, layer: str = "u10") -> int:
        """Index of the wind frame nearest UTC-naive datetime ``when``."""
        stamps = self.timestamps(layer)
        if not stamps:
            return 0
        deltas = [abs((stamp - when).total_seconds()) for stamp in stamps]
        return int(np.argmin(deltas))

    def frame_index_at(self, layer: str, when,
                       default: Optional[int] = None) -> Optional[int]:
        """Latest frame index of ``layer`` with ``timestamp <= when`` (UTC-naive).

        Returns ``default`` (``None`` by default) before the first timestamp;
        static layers without timestamps return ``0`` (or ``default`` if given).
        """
        stamps = self.timestamps(layer)
        if not stamps:
            return 0 if default is None else default
        idx = default
        for i, stamp in enumerate(stamps):
            if stamp <= when:
                idx = i
            else:
                break  # timestamps are ascending
        return idx

    def wind(self, frame: int = 0, dtype: torch.dtype = torch.float32,
             device=None) -> dict:
        """Resampled ``wind_velocity`` (m/s) and ``wind_towards_direction`` (deg CCW from grid +x) ``[H, W]``."""
        if not (self.has("u10") and self.has("v10")):
            zero = torch.zeros(self.shape, dtype=dtype, device=device)
            return {"wind_velocity": zero, "wind_towards_direction": zero.clone()}
        u = _resample_to_grid(self.frame("u10", frame), self.shape, dtype, device)
        v = _resample_to_grid(self.frame("v10", frame), self.shape, dtype, device)
        return convert_wind_components_to_velocity_and_direction(u, v)

    @property
    def n_wind_frames(self) -> int:
        """Number of weather frames (1-hourly CONUS, 3-hourly Alaska; ``0`` if absent)."""
        return len(self.layer("u10").data) if self.has("u10") else 0

    # -- targets ------------------------------------------------------------

    def target(self, layer: str = "burn_perimeter", index: int = -1,
               device: Any = None) -> torch.Tensor:
        """Boolean burned-area target ``[H, W]`` (defaults to final ``burn_perimeter`` frame)."""
        mask = _as_bool_mask(self.frame(layer, index))
        return torch.as_tensor(mask, dtype=torch.bool, device=device)

    def target_series(self, layer: str = "burn_perimeter",
                      device: Any = None, observed_only: bool = True) -> torch.Tensor:
        """Stacked boolean perimeters ``[T, H, W]`` aligned with ``event.timestamps(layer, observed_only=...)``.

        By default (``observed_only=True``), skips intermediate frames generated by
        FireDataForge ``-t`` interpolation so calibration targets contain only observations.
        """
        layer_obj = self.layer(layer)
        stride = _observed_stride(layer_obj) if observed_only else 1
        frames = np.stack([_as_bool_mask(f) for f in layer_obj.data[::stride]])
        return torch.as_tensor(frames, dtype=torch.bool, device=device)

    # -- assembled model inputs --------------------------------------------

    def to_env_data(self, wind_frame: Optional[int] = 0, dtype: torch.dtype = torch.float32,
                    device: Any = None, p_veg_layer: str = "canopy_cover",
                    p_den_layer: str = "canopy_bulk_density") -> dict:
        """Build the ``env_data`` dict for [`WildfireModel`][pytorchfire.WildfireModel].

        Parameters:
            wind_frame (int | None): Initial wind frame index, or ``None`` for zero initial wind
                (recommended when driving time-varying wind via [`EventClock`][pytorchfire.firedataforge.EventClock]).
            dtype (torch.dtype): Floating dtype for tensors.
            device: Target device (leave ``None`` if moving the model later).
            p_veg_layer (str): Source layer for ``p_veg``.
            p_den_layer (str): Source layer for ``p_den``.
        """
        env = {
            "p_veg": self.p_veg(layer=p_veg_layer, dtype=dtype, device=device),
            "p_den": self.p_den(layer=p_den_layer, dtype=dtype, device=device),
            "slope": self.slope(dtype=dtype, device=device),
            "initial_ignition": self.initial_ignition(device=device),
        }
        if wind_frame is None:
            zero = torch.zeros(self.shape, dtype=dtype, device=device)
            env.update({"wind_velocity": zero, "wind_towards_direction": zero.clone()})
        else:
            env.update(self.wind(frame=wind_frame, dtype=dtype, device=device))
        return env

    def build_model(self, params: Optional[dict] = None, wind_frame: Optional[int] = 0,
                    keep_acc_mask: bool = False, device: Any = None,
                    **env_kwargs: Any) -> WildfireModel:
        """Construct a [`WildfireModel`][pytorchfire.WildfireModel] from this event and optionally move to ``device``."""
        env = self.to_env_data(wind_frame=wind_frame, device=None, **env_kwargs)
        model = WildfireModel(env_data=env, params=params, keep_acc_mask=keep_acc_mask)
        if device is not None:
            model = model.to(device)
        return model

    def apply_wind(self, model: WildfireModel, frame: int) -> None:
        """Replace ``model``'s wind tensors in-place with weather frame ``frame``."""
        wind = self.wind(frame=frame, dtype=model.wind_velocity.dtype,
                         device=model.wind_velocity.device)
        model.wind_velocity = wind["wind_velocity"]
        model.wind_towards_direction = wind["wind_towards_direction"]

    def clock(self, dt: timedelta, start: Optional[datetime] = None,
              layers: Optional[list] = None) -> "EventClock":
        """Create an [`EventClock`][pytorchfire.firedataforge.EventClock] advancing by ``dt`` per step.

        Parameters:
            dt: Step duration (``datetime.timedelta``).
            start: Initial UTC-naive ``datetime`` (defaults to first wind timestamp, else ``t_start``).
            layers (list): Layers to track (defaults to available ``u10``/``v10``).
        """
        return EventClock(self, dt, start=start, layers=layers)

    def __repr__(self) -> str:
        return (f"FireDataForgeEvent({self.name}, id={self.event_id}, "
                f"shape={self.shape}, crs={self.crs}, year={self.year})")


class EventClock:
    """UTC-naive datetime cursor tracking the latest valid frame per time-varying layer.

    Attributes:
        event (FireDataForgeEvent): Clocked event.
        dt: Real-world duration per simulation step (``datetime.timedelta``).
        now: Current UTC-naive ``datetime`` cursor.
        layers (list): Tracked layer names.
    """

    #: Wind layers pushed into a model by ``apply_wind``.
    WIND_LAYERS = ("u10", "v10")

    def __init__(self, event: FireDataForgeEvent, dt: timedelta,
                 start: Optional[datetime] = None,
                 layers: Optional[list] = None):
        self.event = event
        self.dt = dt
        if layers is None:
            layers = [name for name in self.WIND_LAYERS if event.has(name)]
        self.layers = list(layers)
        self.now = start if start is not None else self._default_start()
        self._index: dict[str, Optional[int]] = {
            name: event.frame_index_at(name, self.now) for name in self.layers}
        # Seeded with initially valid layers so the first apply_*() pushes them.
        self._changed = {name for name, i in self._index.items() if i is not None}

    def _default_start(self):
        for name in self.layers:
            stamps = self.event.timestamps(name)
            if stamps:
                return stamps[0]
        return self.event.t_start

    def index(self, layer: str) -> Optional[int]:
        """Current valid frame index for ``layer`` (``None`` before its first timestamp)."""
        if layer not in self._index:
            self._index[layer] = self.event.frame_index_at(layer, self.now)
            self.layers.append(layer)
        return self._index[layer]

    def changed(self, layer: str) -> bool:
        """Whether ``layer``'s valid frame changed on the latest [`tick`][pytorchfire.firedataforge.EventClock.tick]."""
        return layer in self._changed

    def tick(self, dt: Optional[timedelta] = None) -> set:
        """Advance ``now`` by ``dt`` (default ``self.dt``) and return layer names whose frame changed."""
        self.now = self.now + (self.dt if dt is None else dt)
        self._changed = set()
        for name in self.layers:
            new = self.event.frame_index_at(name, self.now)
            if new != self._index[name]:
                self._index[name] = new
                self._changed.add(name)
        return self._changed

    def apply_wind(self, model: WildfireModel, force: bool = False) -> bool:
        """Update ``model``'s wind when a new frame is due (or ``force=True``); returns whether updated.

        No-op (returns ``False``) if the event has no wind or ``now`` precedes the first wind frame.
        """
        wind = [name for name in self.WIND_LAYERS if name in self._index]
        if not wind or any(self._index[name] is None for name in wind):
            return False
        if not (force or any(name in self._changed for name in wind)):
            return False
        self.event.apply_wind(model, self._index[wind[0]])
        self._changed -= set(wind)
        return True

    def __repr__(self) -> str:
        return (f"EventClock(now={self.now}, dt={self.dt}, "
                f"layers={self.layers})")


def load_event(event_dir: str) -> FireDataForgeEvent:
    """Open a FireDataForge event directory as a [`FireDataForgeEvent`][pytorchfire.firedataforge.FireDataForgeEvent]."""
    return FireDataForgeEvent(event_dir)
