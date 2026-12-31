import numpy as np
import pytest
import rasterio
from pyproj import Transformer
from rasterio.crs import CRS
from rasterio.transform import from_origin
from torchgeo.datasets import BoundingBox

from tree_detection_framework.preprocessing.derived_geodatasets import (
    CustomRasterDataset,
)
from tree_detection_framework.preprocessing.preprocessing import create_dataloader

NODATA = -32767.0
LEFT, TOP = 682318.37, 4375071.29
NATIVE_RES = 0.2657


def plane(x, y):
    """A sloped surface, which bilinear interpolation reproduces exactly"""
    return 20 + 0.1 * (x - LEFT) + 0.05 * (y - TOP)


def write_raster(path, array, left=LEFT, top=TOP, res=NATIVE_RES, nodata=NODATA):
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=array.shape[0],
        width=array.shape[1],
        count=1,
        dtype="float32",
        crs="EPSG:32610",
        nodata=nodata,
        transform=from_origin(left, top, res, res),
    ) as dst:
        dst.write(array.astype("float32"), 1)


def pixel_centers(left, top, res, shape):
    rows, cols = np.indices(shape)
    return left + (cols + 0.5) * res, top - (rows + 0.5) * res


def load_tiles(path, resolution, chip_size, chip_stride):
    """Return the (image, x coordinates, y coordinates) for each tile"""
    dataloader = create_dataloader(
        path, chip_size=chip_size, chip_stride=chip_stride, resolution=resolution
    )
    tiles = []
    for batch in dataloader:
        image = batch["image"].numpy().squeeze()
        bounds = batch["bounds"][0]
        x, y = pixel_centers(bounds.minx, bounds.maxy, resolution, image.shape)
        tiles.append((image, x, y))
    return tiles


@pytest.fixture
def sloped_raster(tmp_path):
    path = tmp_path / "plane.tif"
    write_raster(path, plane(*pixel_centers(LEFT, TOP, NATIVE_RES, (180, 184))))
    return path


@pytest.mark.parametrize("resolution", [0.2, 0.15, 0.4])
@pytest.mark.parametrize("chip_size,chip_stride", [(500, 400), (100, 80)])
def test_resampling_preserves_location(
    sloped_raster, resolution, chip_size, chip_stride
):
    """Values must match the true surface, so there is no shift, stretch, or repeated line"""
    right, bottom = LEFT + 184 * NATIVE_RES, TOP - 180 * NATIVE_RES
    n_checked = 0
    for image, x, y in load_tiles(sloped_raster, resolution, chip_size, chip_stride):
        # Exclude the raster boundary, where there are not enough pixels to interpolate between
        interior = (
            (x > LEFT + 0.6) & (x < right - 0.6) & (y > bottom + 0.6) & (y < TOP - 0.6)
        )
        # When coarsening, GDAL averages over more pixels, which adds small errors with no net shift.
        # Both tolerances are smaller than the error from a shift of a tenth of a pixel.
        atol = 1e-4 if resolution < NATIVE_RES else 2e-3
        np.testing.assert_allclose(
            image[interior], plane(x, y)[interior], rtol=0, atol=atol
        )
        n_checked += interior.sum()
    assert n_checked > 0


def test_native_resolution_is_unchanged(tmp_path):
    """No pixel is modified, including along the edge of a nodata region"""
    data = np.random.default_rng(0).uniform(5, 50, (180, 184)).astype("float32")
    rows, cols = np.indices(data.shape)
    data[(rows - 90) ** 2 + (cols - 90) ** 2 > 70**2] = NODATA
    path = tmp_path / "native.tif"
    write_raster(path, data)

    ((image, _, _),) = load_tiles(path, NATIVE_RES, 500, 400)

    # The raster is in the lower left corner of the tile
    np.testing.assert_array_equal(image[-180:, :184], data)

    # The rest of the tile, beyond the extent of the raster, is filled with nodata
    outside_raster = np.ones(image.shape, dtype=bool)
    outside_raster[-180:, :184] = False
    assert np.all(image[outside_raster] == NODATA)


@pytest.mark.parametrize("nodata", [NODATA, None])
def test_adjacent_files(tmp_path, nodata):
    """A tile spanning two adjacent files contains all of the data from both"""
    for i, value in enumerate((10, 20)):
        write_raster(
            tmp_path / f"{i}.tif",
            np.full((80, 80), value),
            left=500000 + 20 * i,
            top=4000020,
            res=0.25,
            nodata=nodata,
        )
    tiles = load_tiles(tmp_path, 0.2, 250, 240)
    image = next(im for im, x, _ in tiles if x.min() < 500001)
    assert (image == 10).sum() == 100 * 100
    assert (image == 20).sum() == 100 * 100


def test_reprojection_preserves_location(sloped_raster):
    """Values must match the true surface when the data is also warped to a different CRS"""
    res = 0.2
    dataset = CustomRasterDataset(sloped_raster, crs=CRS.from_epsg(32611), res=res)
    # Query a whole number of pixels from the lower left corner, as is done when laying out tiles
    full = dataset.bounds
    maxx, maxy = full.minx + 250 * res, full.miny + 250 * res
    query = BoundingBox(full.minx, maxx, full.miny, maxy, full.mint, full.maxt)
    image = dataset[query]["image"].numpy().squeeze()

    x, y = pixel_centers(query.minx, query.maxy, res, image.shape)
    x, y = Transformer.from_crs(32611, 32610, always_xy=True).transform(x, y)
    right, bottom = LEFT + 184 * NATIVE_RES, TOP - 180 * NATIVE_RES
    interior = (x > LEFT + 1) & (x < right - 1) & (y > bottom + 1) & (y < TOP - 1)
    assert interior.sum() > 0
    # GDAL approximates the reprojection to within an eighth of a pixel by default
    np.testing.assert_allclose(
        image[interior], plane(x, y)[interior], rtol=0, atol=5e-3
    )
