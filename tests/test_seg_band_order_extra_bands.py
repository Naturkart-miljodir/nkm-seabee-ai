import numpy as np
import pytest
import rasterio
from rasterio.enums import ColorInterp
from rasterio.transform import from_origin

from nrseabee.seg_band_order import read_declared_bands


def write_raster(path, band_count, colorinterp):
    data = np.stack([np.full((4, 5), band + 1, dtype=np.uint8) for band in range(band_count)])
    with rasterio.open(
            path, "w", driver="GTiff", height=4, width=5, count=band_count, dtype="uint8",
            crs="EPSG:32633", transform=from_origin(0, 4, 1, 1)) as dst:
        dst.write(data)
        dst.colorinterp = colorinterp
    return path


@pytest.mark.parametrize("extra_band", [ColorInterp.alpha, ColorInterp.undefined])
def test_read_declared_bands_drops_trailing_alpha_or_undefined(tmp_path, extra_band):
    path = write_raster(
        tmp_path / "rgba.tif", 4,
        [ColorInterp.red, ColorInterp.green, ColorInterp.blue, extra_band])
    with rasterio.open(path) as src:
        img = read_declared_bands(src, ["RED", "GREEN", "BLUE"])
    assert img.shape == (3, 4, 5)
    assert img[:, 0, 0].tolist() == [1, 2, 3]


def test_read_declared_bands_rejects_extra_data_band(tmp_path):
    path = write_raster(
        tmp_path / "four_data.tif", 4,
        [ColorInterp.red, ColorInterp.green, ColorInterp.blue, ColorInterp.gray])
    with rasterio.open(path) as src, pytest.raises(ValueError, match="alpha or undefined"):
        read_declared_bands(src, ["RED", "GREEN", "BLUE"])


def test_read_declared_bands_rejects_too_few_bands(tmp_path):
    path = write_raster(
        tmp_path / "two.tif", 2, [ColorInterp.red, ColorInterp.green])
    with rasterio.open(path) as src, pytest.raises(ValueError, match="band_order declares 3"):
        read_declared_bands(src, ["RED", "GREEN", "BLUE"])
