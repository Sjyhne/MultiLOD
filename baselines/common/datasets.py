"""PyTorch datasets for MultiLOD LOD baseline tasks."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np

try:
    import torch
    from torch.utils.data import DataLoader, Dataset
except ImportError as exc:  # pragma: no cover - exercised when torch is missing.
    raise ImportError(
        "MultiLOD baseline datasets require PyTorch. Install baselines/requirements.txt."
    ) from exc

from baselines.common.data import (
    dataset_root,
    iter_split_buildings,
    load_roof_outline,
    load_roof_structure,
    load_split,
)
from baselines.common.projection import (
    COORD_SPACE_CRS,
    COORD_SPACE_PIXEL,
    DEFAULT_IMAGE_SIZE,
    build_image_view,
    project_target_to_pixels,
)
from baselines.common.targets import TARGET_EXTRACTORS

TASK_NAMES = tuple(TARGET_EXTRACTORS.keys())


@dataclass(frozen=True)
class BuildingRecord:
    city: str
    building_id: str
    city_dir: Path


def _city_building_ids(city_dir: Path, *, relative: bool, cache: dict[Path, set[str]]) -> set[str]:
    if city_dir not in cache:
        outline_ids = set(load_roof_outline(city_dir, relative=relative))
        structure_ids = set(load_roof_structure(city_dir, relative=relative))
        cache[city_dir] = outline_ids & structure_ids
    return cache[city_dir]


def list_split_buildings(
    split: str,
    task: str | None = None,
    *,
    relative: bool = True,
) -> list[BuildingRecord]:
    cache: dict[Path, set[str]] = {}
    records: list[BuildingRecord] = []
    for city, building_id, city_dir in iter_split_buildings(split, task):
        if building_id in _city_building_ids(city_dir, relative=relative, cache=cache):
            records.append(BuildingRecord(city=city, building_id=building_id, city_dir=city_dir))
    return records


def _as_tensor(array: np.ndarray, *, dtype: torch.dtype) -> torch.Tensor:
    return torch.as_tensor(array, dtype=dtype)


def _numpy_to_sample(task: str, target: dict[str, Any]) -> dict[str, Any]:
    sample: dict[str, Any] = {}
    if task == "lod0":
        sample["footprint_xy"] = _as_tensor(target["footprint_xy"], dtype=torch.float32)
        sample["holes_xy"] = [_as_tensor(hole, dtype=torch.float32) for hole in target["holes_xy"]]
    elif task == "lod0_5":
        sample["nodes_xy"] = _as_tensor(target["nodes_xy"], dtype=torch.float32)
        sample["edges"] = _as_tensor(target["edges"], dtype=torch.int64)
    elif task == "lod1":
        sample["footprint_xy"] = _as_tensor(target["footprint_xy"], dtype=torch.float32)
        sample["holes_xy"] = [_as_tensor(hole, dtype=torch.float32) for hole in target["holes_xy"]]
        sample["roof_height"] = torch.tensor(target["roof_height"], dtype=torch.float32)
    elif task == "lod2":
        sample["nodes_xyz"] = _as_tensor(target["nodes_xyz"], dtype=torch.float32)
        sample["edges"] = _as_tensor(target["edges"], dtype=torch.int64)
    else:
        raise ValueError(f"Unsupported task: {task}")
    return sample


class MultiLODTaskDataset(Dataset):
    """One sample per building in a frozen split, with task-specific GT targets.

    ``coord_space`` selects the target frame:
    - ``"pixel"`` (default): aerial crop at ``image_size``, HEAT-aligned eval.
    - ``"crs"``: city acquisition CRS meters (non-image baselines).
    """

    def __init__(
        self,
        task: str,
        split: str,
        *,
        buildings: Iterable[BuildingRecord] | None = None,
        relative: bool = True,
        coord_space: str = COORD_SPACE_PIXEL,
        image_size: int = DEFAULT_IMAGE_SIZE,
        transform: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    ) -> None:
        if task not in TARGET_EXTRACTORS:
            raise ValueError(f"Unsupported task {task!r}; expected one of {TASK_NAMES}")
        if coord_space not in {COORD_SPACE_CRS, COORD_SPACE_PIXEL}:
            raise ValueError(f"coord_space must be {COORD_SPACE_CRS!r} or {COORD_SPACE_PIXEL!r}")
        self.task = task
        self.split = split
        self.relative = relative
        self.coord_space = coord_space
        self.image_size = image_size
        self.transform = transform
        self.extract_target = TARGET_EXTRACTORS[task]
        self.buildings = (
            list(buildings)
            if buildings is not None
            else list_split_buildings(split, task, relative=relative)
        )
        self._outline_cache: dict[Path, dict[str, Any]] = {}
        self._structure_cache: dict[Path, dict[str, Any]] = {}

    def __len__(self) -> int:
        return len(self.buildings)

    def _outline_for_city(self, city_dir: Path) -> dict[str, Any]:
        if city_dir not in self._outline_cache:
            self._outline_cache[city_dir] = load_roof_outline(city_dir, relative=self.relative)
        return self._outline_cache[city_dir]

    def _structure_for_city(self, city_dir: Path) -> dict[str, Any]:
        if city_dir not in self._structure_cache:
            self._structure_cache[city_dir] = load_roof_structure(city_dir, relative=self.relative)
        return self._structure_cache[city_dir]

    def __getitem__(self, index: int) -> dict[str, Any]:
        record = self.buildings[index]
        structure = self._structure_for_city(record.city_dir)[record.building_id]
        if self.task in {"lod0", "lod1"}:
            outline = self._outline_for_city(record.city_dir)[record.building_id]
        else:
            outline = {}
        crs_target = self.extract_target(outline, structure)
        if self.coord_space == COORD_SPACE_PIXEL:
            view = build_image_view(
                record.city_dir,
                record.building_id,
                image_size=self.image_size,
            )
            pixel_target = project_target_to_pixels(
                self.task,
                crs_target,
                view,
                city_dir=record.city_dir,
                building_id=record.building_id,
                relative_structure=structure,
            )
            sample = {
                "task": self.task,
                "split": self.split,
                "city": record.city,
                "building_id": record.building_id,
                "city_dir": str(record.city_dir),
                "coord_space": COORD_SPACE_PIXEL,
                "image_size": self.image_size,
                "image": _as_tensor(
                    np.ascontiguousarray(view.image.transpose(2, 0, 1)),
                    dtype=torch.float32,
                )
                / 255.0,
                "view": {
                    "image_id": view.image_id,
                    "image_path": view.image_path,
                    "crop_left": view.crop_left,
                    "crop_top": view.crop_top,
                    "crop_side": view.crop_side,
                    "scale": view.scale,
                },
                "target": _numpy_to_sample(self.task, pixel_target),
            }
        else:
            sample = {
                "task": self.task,
                "split": self.split,
                "city": record.city,
                "building_id": record.building_id,
                "city_dir": str(record.city_dir),
                "coord_space": COORD_SPACE_CRS,
                "target": _numpy_to_sample(self.task, crs_target),
            }
        if self.transform is not None:
            sample = self.transform(sample)
        return sample


def collate_building_samples(batch: list[dict[str, Any]]) -> list[dict[str, Any]] | dict[str, Any]:
    """Preserve variable-size geometry by returning a list unless batch size is 1."""
    if len(batch) == 1:
        return batch[0]
    return batch


def build_dataloader(
    task: str,
    split: str,
    *,
    batch_size: int = 1,
    shuffle: bool = False,
    num_workers: int = 0,
    relative: bool = True,
    coord_space: str = COORD_SPACE_PIXEL,
    image_size: int = DEFAULT_IMAGE_SIZE,
    transform: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    **loader_kwargs: Any,
) -> DataLoader:
    dataset = MultiLODTaskDataset(
        task,
        split,
        relative=relative,
        coord_space=coord_space,
        image_size=image_size,
        transform=transform,
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=collate_building_samples,
        **loader_kwargs,
    )


def split_summary(split: str) -> dict[str, int]:
    """Building counts per city for a split file."""
    return {city: len(ids) for city, ids in load_split(split).items() if ids}
