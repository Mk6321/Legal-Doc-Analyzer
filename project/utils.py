from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np


@dataclass
class CellBox:
    row_index: int
    col_index: int
    bbox: tuple[int, int, int, int]
    row_span: int = 1
    col_span: int = 1
    foreground_ratio: float = 0.0


@dataclass
class TableDetectionResult:
    table_index: int
    page_index: int
    bbox: tuple[int, int, int, int]
    rows_count: int
    cols_count: int
    intersections_count: int
    logical_rows: int = 0
    logical_columns: int = 0
    cells: list[CellBox] = field(default_factory=list)


@dataclass
class OCRCellResult:
    row_index: int
    col_index: int
    bbox: tuple[int, int, int, int]
    text: str
    confidence: float
    cell_image_path: str
    row_span: int = 1
    col_span: int = 1
    foreground_ratio: float = 0.0


def save_debug_image(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), image)


def draw_points(image: np.ndarray, points: Iterable[tuple[int, int]], color: tuple[int, int, int]) -> np.ndarray:
    canvas = image.copy()
    for x, y in points:
        cv2.circle(canvas, (int(x), int(y)), 4, color, -1)
    return canvas


def cluster_positions(values: list[int], tolerance: int = 8) -> list[int]:
    if not values:
        return []
    values = sorted(int(value) for value in values)
    groups: list[list[int]] = [[values[0]]]
    for value in values[1:]:
        if value - groups[-1][-1] <= tolerance:
            groups[-1].append(value)
        else:
            groups.append([value])
    return [int(round(sum(group) / len(group))) for group in groups]


def line_projection_positions(mask: np.ndarray, axis: int, threshold: int, tolerance: int = 8) -> list[int]:
    projection = np.sum(mask > 0, axis=axis)
    positions = np.where(projection >= threshold)[0].tolist()
    return cluster_positions(positions, tolerance=tolerance)


def nonzero_bounds(mask: np.ndarray) -> tuple[int, int, int, int] | None:
    ys, xs = np.where(mask > 0)
    if len(xs) == 0 or len(ys) == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
