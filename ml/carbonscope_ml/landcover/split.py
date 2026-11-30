"""Spatial split for the holdout evaluation.

The study area's bounding box is cut into a grid of square blocks. A seeded random share of
the blocks is held out for evaluation. Training points are taken from the rest of the area,
with a buffer of HOLDOUT_BUFFER_M metres kept clear of every held-out block, so training and
evaluation points do not sit side by side. The split depends only on the bounding box, the grid
size and the seed, so it is reproducible.
"""

from dataclasses import dataclass

import numpy as np

from .. import config


@dataclass(frozen=True)
class Cell:
    cell_id: int
    row: int
    col: int
    bounds: tuple   # (min_lon, min_lat, max_lon, max_lat)

    def polygon(self):
        """This block as a GeoJSON polygon coordinate list: [[ring]]."""
        min_lon, min_lat, max_lon, max_lat = self.bounds
        ring = [[min_lon, min_lat], [max_lon, min_lat], [max_lon, max_lat],
                [min_lon, max_lat], [min_lon, min_lat]]
        return [ring]


@dataclass(frozen=True)
class SpatialSplit:
    grid: int
    seed: int
    buffer_m: float
    cells: tuple
    holdout_ids: tuple
    train_ids: tuple

    def holdout_polygons(self):
        return [self.cells[i].polygon() for i in self.holdout_ids]


def make_grid(bbox, grid=config.HOLDOUT_GRID):
    """Square blocks covering a (min_lon, min_lat, max_lon, max_lat) box, numbered row by row."""
    min_lon, min_lat, max_lon, max_lat = (float(v) for v in bbox)
    if grid < 2:
        raise ValueError("grid must have at least 2 blocks per side")
    if max_lon <= min_lon or max_lat <= min_lat:
        raise ValueError("the study area bounding box is empty")
    dx = (max_lon - min_lon) / grid
    dy = (max_lat - min_lat) / grid
    cells = []
    for row in range(grid):
        for col in range(grid):
            bounds = (min_lon + col * dx, min_lat + row * dy,
                      min_lon + (col + 1) * dx, min_lat + (row + 1) * dy)
            cells.append(Cell(cell_id=row * grid + col, row=row, col=col, bounds=bounds))
    return cells


def spatial_split(bbox, grid=config.HOLDOUT_GRID, holdout_fraction=config.HOLDOUT_FRACTION,
                  seed=config.RANDOM_STATE):
    """Choose the held-out blocks with a seeded random draw. The rest are training blocks."""
    if not 0 < holdout_fraction < 1:
        raise ValueError("holdout_fraction must be between 0 and 1")
    cells = make_grid(bbox, grid)
    total = len(cells)
    n_holdout = max(1, round(total * holdout_fraction))
    if n_holdout >= total:
        raise ValueError("the holdout would leave no training blocks")
    order = np.random.default_rng(seed).permutation(total)
    return SpatialSplit(
        grid=grid,
        seed=seed,
        buffer_m=config.HOLDOUT_BUFFER_M,
        cells=tuple(cells),
        holdout_ids=tuple(sorted(int(i) for i in order[:n_holdout])),
        train_ids=tuple(sorted(int(i) for i in order[n_holdout:])),
    )
