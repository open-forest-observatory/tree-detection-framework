import logging

import geopandas as gpd
import numpy as np
import pytest
import rasterio
from shapely.geometry import box

from tree_detection_framework.detection.region_detections import (
    RegionDetections,
    RegionDetectionsSet,
)
from tree_detection_framework.preprocessing.preprocessing import (
    create_dataloader,
    create_intersection_dataloader,
)

RESOLUTION = 0.2
ORIGIN = (654584.0, 4507207.0)
RASTER_SIZE = 100


@pytest.fixture
def raster_file(tmp_path):
    """A raster where every pixel has a different value"""
    path = tmp_path / "raster.tif"
    data = np.arange(RASTER_SIZE**2, dtype="float32").reshape(RASTER_SIZE, RASTER_SIZE)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=RASTER_SIZE,
        width=RASTER_SIZE,
        count=1,
        dtype="float32",
        crs="EPSG:32610",
        transform=rasterio.transform.from_origin(
            ORIGIN[0], ORIGIN[1], RESOLUTION, RESOLUTION
        ),
    ) as dst:
        dst.write(data, 1)
    return path


def create(loader_type, raster_file, **kwargs):
    """Create either type of dataloader using the same tiling arguments"""
    if loader_type == "raster":
        return create_dataloader(raster_file, resolution=RESOLUTION, **kwargs)

    # Points covering the full extent of the raster
    extent = RASTER_SIZE * RESOLUTION
    minx, maxy = ORIGIN
    points = RegionDetections(
        detection_geometries=list(
            gpd.points_from_xy([minx, minx + extent], [maxy - extent, maxy])
        ),
        data={"unique_ID": ["0", "1"]},
        CRS="EPSG:32610",
        geospatial_prediction_bounds=box(minx, maxy - extent, minx + extent, maxy),
    )
    return create_intersection_dataloader(
        raster_file, RegionDetectionsSet([points]), resolution=RESOLUTION, **kwargs
    )


def get_size_and_stride(dataloader):
    """Get the size and stride of the tiles in pixels"""
    tiles = list(dataloader.sampler)
    sizes = {round((tile.maxx - tile.minx) / RESOLUTION, 4) for tile in tiles}
    assert len(sizes) == 1
    minxs = np.unique(np.round([tile.minx for tile in tiles], 4))
    strides = np.unique(np.round(np.diff(minxs) / RESOLUTION, 3))
    assert len(strides) == 1
    return sizes.pop(), strides[0]


@pytest.mark.parametrize("loader_type", ["raster", "intersection"])
class TestChipRounding:
    @pytest.mark.parametrize(
        "kwargs,expected,n_warnings",
        [
            # Whole numbers of pixels are unchanged
            ({"chip_size": 50, "chip_stride": 40}, (50, 40), 0),
            ({"chip_size": 50.0, "chip_overlap_percentage": 20}, (50, 40), 0),
            # These only differ from whole numbers of pixels due to numerical precision
            (
                {"chip_size": 10, "chip_stride": 8.6, "use_units_meters": True},
                (50, 43),
                0,
            ),
            # Fractional pixels are rounded
            ({"chip_size": 50, "chip_stride": 40.3}, (50, 40), 1),
            ({"chip_size": 50.4, "chip_stride": 39.7}, (50, 40), 2),
            ({"chip_size": 50, "chip_overlap_percentage": 15}, (50, 42), 1),
            (
                {"chip_size": 10.05, "chip_stride": 8.07, "use_units_meters": True},
                (50, 40),
                2,
            ),
        ],
    )
    def test_rounding(
        self, loader_type, raster_file, caplog, kwargs, expected, n_warnings
    ):
        with caplog.at_level(logging.WARNING):
            dataloader = create(loader_type, raster_file, **kwargs)
        assert get_size_and_stride(dataloader) == expected
        messages = [r.message for r in caplog.records if "Rounding" in r.message]
        assert len(messages) == n_warnings

    def test_less_than_one_pixel(self, loader_type, raster_file):
        with pytest.raises(ValueError, match="stride must be at least one pixel"):
            create(loader_type, raster_file, chip_size=50, chip_stride=0.3)


def test_overlapping_tiles_are_consistent(raster_file):
    """Every tile should contain the original data, even if a fractional stride is requested"""
    dataloader = create("raster", raster_file, chip_size=40, chip_stride=30.4)
    with rasterio.open(raster_file) as src:
        data = src.read(1)

    tiles = list(dataloader.sampler)
    assert len(tiles) == 9
    for tile in tiles:
        image = dataloader.dataset[tile]["image"].numpy().squeeze()
        col = round((tile.minx - ORIGIN[0]) / RESOLUTION)
        row = round((ORIGIN[1] - tile.maxy) / RESOLUTION)
        np.testing.assert_array_equal(image, data[row : row + 40, col : col + 40])
