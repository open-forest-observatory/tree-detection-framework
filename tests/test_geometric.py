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


class TestMakePolygonSetNonoverlapping:
    @pytest.fixture
    def tile_grid(self):
        """2x2 grid of 480 m tiles with a 432 m stride, as produced by the grid sampler with
        chip_size=4000, chip_stride=3600, resolution=0.12 on a real UTM raster. The diagonal pair
        of tiles previously produced a corrupted Voronoi tessellation and raised
        "ValueError: Multiple Voronoi polygons contain the point"."""
        x0, y0 = 256725.87518003385, 4109464.540804651
        size, stride = 480.0, 432.0
        return [
            shapely.box(
                x0 + col * stride,
                y0 + row * stride,
                x0 + col * stride + size,
                y0 + row * stride + size,
            )
            for row in range(2)
            for col in range(2)
        ]

    def test_degenerate_tile_grid(self, tile_grid):
        cores = make_polygon_set_nonoverlapping(tile_grid)
        assert len(cores) == len(tile_grid)

        # Each core should be the quadrant split at the center lines of the overlap strips
        x0, y0 = tile_grid[0].bounds[:2]
        mid = 456.0
        expected = [
            shapely.box(x0, y0, x0 + mid, y0 + mid),
            shapely.box(x0 + mid, y0, x0 + 912, y0 + mid),
            shapely.box(x0, y0 + mid, x0 + mid, y0 + 912),
            shapely.box(x0 + mid, y0 + mid, x0 + 912, y0 + 912),
        ]
        for core, exp in zip(cores, expected):
            # Symmetric difference is only sliver-sized slop along the seams
            assert core.symmetric_difference(exp).area < 0.01

        # Cores should not meaningfully overlap each other
        for i in range(len(cores)):
            for j in range(i):
                assert cores[i].intersection(cores[j]).area < 1e-6

        # Points in the region where all four tiles overlap belong to exactly one core
        for dx, dy in [(-10, -10), (10, -10), (-10, 10), (10, 10)]:
            point = shapely.Point(x0 + mid + dx, y0 + mid + dy)
            assert sum(core.contains(point) for core in cores) == 1
