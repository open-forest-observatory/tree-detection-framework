import math

import numpy as np
import pytest
import shapely

from tree_detection_framework.utils.geometric import (
    ellipse_mask,
    make_polygon_set_nonoverlapping,
)


class TestEllipseMask:
    def test_basic(self):

        # Create the ellipse. Note that the center is defined in terms of
        # (x, y), but then we will need to index into the image with (y, x)
        # a.k.a. (i, j)
        shape = (40, 60)
        center = (10, 20)
        axes = (10, 3)
        mask = ellipse_mask(shape, center, axes)

        # Check types and shapes
        assert isinstance(mask, np.ndarray)
        assert mask.dtype == bool
        assert mask.shape == shape

        # Check a few points in the mask
        assert bool(mask[20, 10]) is True
        # X
        assert bool(mask[20, 8]) is True
        assert bool(mask[20, 18]) is True
        assert bool(mask[20, 22]) is False
        # Y
        assert bool(mask[18, 10]) is True
        assert bool(mask[22, 10]) is True
        assert bool(mask[15, 10]) is False
        assert bool(mask[25, 10]) is False

    def test_angles(self):

        # Create the ellipse with two angles
        shape = (60, 60)
        center = (30, 30)
        axes = (300, 5)
        angle = np.deg2rad(45)
        mask_p45 = ellipse_mask(shape, center, axes, angle)
        mask_n45 = ellipse_mask(shape, center, axes, -angle)

        # Check the diagonals for +45
        assert bool(mask_p45[5, 5]) is False
        assert bool(mask_p45[55, 55]) is False
        assert bool(mask_p45[30, 30]) is True
        assert bool(mask_p45[55, 5]) is True
        assert bool(mask_p45[5, 55]) is True

        # Check the diagonals for -45
        assert bool(mask_n45[5, 5]) is True
        assert bool(mask_n45[55, 55]) is True
        assert bool(mask_n45[30, 30]) is True
        assert bool(mask_n45[55, 5]) is False
        assert bool(mask_n45[5, 55]) is False


def make_tile_grid(x0, y0, width, height, size=480.0, stride=432.0):
    """Tiles as produced by the grid sampler, e.g. chip_size=4000, chip_stride=3600 and
    resolution=0.12. Tiles in the last row and column extend past the raster."""
    n_rows = max(1, math.ceil((height - size) / stride) + 1)
    n_cols = max(1, math.ceil((width - size) / stride) + 1)
    return [
        shapely.box(
            x0 + col * stride,
            y0 + row * stride,
            x0 + col * stride + size,
            y0 + row * stride + size,
        )
        for row in range(n_rows)
        for col in range(n_cols)
    ]


def assert_partition(polygons, cores, tol=1e-6):
    """The cores should be within their polygons, not overlap, and cover the union"""
    assert len(cores) == len(polygons)
    for core, polygon in zip(cores, polygons):
        assert core.difference(polygon).area < tol
    for i in range(len(cores)):
        for j in range(i):
            assert cores[i].intersection(cores[j]).area < tol
    union = shapely.union_all(polygons)
    assert union.difference(shapely.union_all(cores)).area < tol


class TestMakePolygonSetNonoverlapping:
    def test_degenerate_tile_grid(self):
        """2x2 tile grid from a real UTM raster. The diagonal pair of tiles previously produced a
        corrupted Voronoi tessellation and raised "ValueError: Multiple Voronoi polygons contain the
        point"."""
        x0, y0 = 256725.87518003385, 4109464.540804651
        tiles = make_tile_grid(x0, y0, 676.6, 698.4)
        assert len(tiles) == 4

        cores = make_polygon_set_nonoverlapping(tiles)
        assert_partition(tiles, cores)

        # Each core should be the quadrant split at the center lines of the overlap strips
        mid, end = 456.0, 912.0
        expected = [
            shapely.box(x0, y0, x0 + mid, y0 + mid),
            shapely.box(x0 + mid, y0, x0 + end, y0 + mid),
            shapely.box(x0, y0 + mid, x0 + mid, y0 + end),
            shapely.box(x0 + mid, y0 + mid, x0 + end, y0 + end),
        ]
        # The input points are nudged by a sub-millimeter amount, so allow a few millimeters
        for core, exp in zip(cores, expected):
            assert shapely.hausdorff_distance(core, exp) < 0.005

        # Points in the region where all four tiles overlap belong to exactly one core
        for dx, dy in [(-10, -10), (10, -10), (-10, 10), (10, 10), (0.001, 0.001)]:
            point = shapely.Point(x0 + mid + dx, y0 + mid + dy)
            assert sum(core.contains(point) for core in cores) == 1

    def test_larger_tile_grid(self):
        """Interior tiles have smaller exclusive regions than edge tiles, but the seams should
        still be straight lines at the center of the overlap strips"""
        x0, y0 = 612345.678, 4321987.654
        tiles = make_tile_grid(x0, y0, 1700, 1700)
        assert len(tiles) == 16

        cores = make_polygon_set_nonoverlapping(tiles)
        assert_partition(tiles, cores)

        # Interior tile (row 1, col 1)
        expected = shapely.box(x0 + 456, y0 + 456, x0 + 888, y0 + 888)
        assert shapely.hausdorff_distance(cores[5], expected) < 0.005

    def test_offset_tile_grids(self):
        """Two overlapping grids from different rasters. Some tiles are entirely covered by others
        and some locations are nearest a tile which does not cover them."""
        tiles = make_tile_grid(500000, 4100000, 900, 900) + make_tile_grid(
            500333.3, 4100111.1, 900, 900
        )
        cores = make_polygon_set_nonoverlapping(tiles)
        assert_partition(tiles, cores)

    def test_covered_polygon(self):
        """A polygon entirely covered by others gets an empty core"""
        polygons = [
            shapely.box(0, 0, 2, 2),
            shapely.box(1, 0, 3, 2),
            shapely.box(0.9, 0.5, 2.1, 1.5),
        ]
        cores = make_polygon_set_nonoverlapping(polygons)
        assert_partition(polygons, cores)
        assert cores[2].is_empty

    @pytest.mark.parametrize(
        "polygons",
        [
            [shapely.box(0, 0, 1, 1), shapely.box(3, 0, 4, 1)],
            [shapely.box(0, 0, 1, 1), shapely.box(1, 0, 2, 1)],
            [shapely.box(0, 0, 1, 1), shapely.box(0.5, 0.25, 1.5, 1.25)],
        ],
    )
    def test_simple_layouts(self, polygons):
        cores = make_polygon_set_nonoverlapping(polygons)
        assert_partition(polygons, cores)
