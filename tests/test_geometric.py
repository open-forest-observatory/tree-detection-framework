import numpy as np

from tree_detection_framework.detection.detector import GeometricTreeTopDetector
from tree_detection_framework.utils.geometric import ellipse_mask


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


class TestGeometricTreeTopDetector:
    def test_get_treetops_with_ties(self):
        # Create a synthetic CHM chip of flat ground. Trees are added as individual pixels, indexed
        # by (i, j), and groups are spaced further apart than the search radius.
        chip = np.zeros((40, 40), dtype=np.float32)

        # A single, untied treetop
        chip[5, 5] = 20
        # Horizontally, vertically, and diagonally adjacent ties
        chip[5, 20:22] = 15
        chip[15:17, 5] = 15
        chip[15, 21] = chip[16, 20] = 15
        # Tied pixels that are not adjacent, but are within the search radius
        chip[15, 32] = chip[15, 34] = 15
        # Equal heights further apart than the search radius, which are separate trees
        chip[28, 5] = chip[28, 9] = 15
        # Tied pixels that are both suppressed by a taller neighbor
        chip[28, 20:22] = 15
        chip[29, 21] = 18
        # Tied pixels at the edge of the chip
        chip[38:40, 39] = 15
        # Tied pixels below the minimum height
        chip[36, 5:7] = 3

        # Use a constant search radius of 3 pixels, regardless of height
        detector = GeometricTreeTopDetector(a=0, b=0, c=3, min_ht=5)
        # This is normally set from the dataloader during prediction
        detector.data_resolution = 1

        treetops, heights = detector.get_treetops(chip)

        # Each tie should yield only the first pixel in row-major order. Note that the points are
        # defined in terms of (x, y), a.k.a. (j, i).
        detected = [
            (int(pt.y), int(pt.x), float(ht)) for pt, ht in zip(treetops, heights)
        ]
        assert detected == [
            (5, 5, 20),
            (5, 20, 15),
            (15, 5, 15),
            (15, 21, 15),
            (15, 32, 15),
            (28, 5, 15),
            (28, 9, 15),
            (29, 21, 18),
            (38, 39, 15),
        ]
