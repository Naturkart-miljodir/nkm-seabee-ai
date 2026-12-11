import numpy as np
import pytest
import rasterio
from rasterio.enums import Resampling
from rasterio.transform import from_origin

from nrseabee.utils.util_seg import rewrite_as_cog

# Alternating 10/90 pixels: a 2x2 average is 50, nearest keeps 10 or 90.
CHECKERBOARD = np.where(np.indices((512, 512)).sum(axis=0) % 2 == 0, 10, 90).astype(np.uint8)


@pytest.mark.parametrize(
    ("source_overview_resampling", "resampling", "expected_values"),
    [
        (None, Resampling.nearest, {10, 90}),
        (None, Resampling.average, {50}),
        # Existing overviews must not override the requested resampling.
        (Resampling.nearest, Resampling.average, {50}),
    ],
)
def test_rewrite_as_cog(tmp_path, source_overview_resampling, resampling, expected_values):
    path = tmp_path / "image_1_lev1.tif"
    profile = dict(driver="GTiff", width=512, height=512, count=1, dtype="uint8",
                   crs="EPSG:32633", transform=from_origin(500000, 7000000, 0.1, 0.1),
                   nodata=0, compress="lzw", tiled=True, blockxsize=256, blockysize=256)
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(CHECKERBOARD, 1)
    if source_overview_resampling is not None:
        with rasterio.open(path, "r+") as dataset:
            dataset.build_overviews([2], source_overview_resampling)

    rewrite_as_cog(path, resampling)

    assert not list(tmp_path.glob("*.tmp.tif"))
    with rasterio.open(path) as dataset:
        assert dataset.tags(ns="IMAGE_STRUCTURE").get("LAYOUT") == "COG"
        assert dataset.nodata == 0
        np.testing.assert_array_equal(dataset.read(1), CHECKERBOARD)
        half_resolution = dataset.read(1, out_shape=(256, 256))
        assert set(np.unique(half_resolution).tolist()) <= expected_values
