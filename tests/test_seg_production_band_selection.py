import numpy as np
import rasterio
from rasterio.transform import from_origin

from nrseabee.seg_production import iter_get_tiled_img


SEVEN_BANDS = [
    "COASTAL_AEROSOL",
    "BLUE",
    "GREEN",
    "RED",
    "RED_EDGE_1",
    "RED_EDGE_2",
    "NIR_BROAD",
]
FIVE_BAND_MODEL_ORDER = ["NIR_BROAD", "RED_EDGE_1", "RED", "GREEN", "BLUE"]


def test_production_tile_reader_selects_5_model_bands_from_7_band_raster(tmp_path):
    fpath = tmp_path / "seven_band.tif"
    height, width = 3, 4
    data = np.stack(
        [
            np.full((height, width), idx + 1, dtype=np.float32)
            for idx in range(len(SEVEN_BANDS))
        ]
    )
    profile = {
        "driver": "GTiff",
        "height": height,
        "width": width,
        "count": len(SEVEN_BANDS),
        "dtype": rasterio.float32,
        "crs": "EPSG:32633",
        "transform": from_origin(0, height, 1, 1),
        "nodata": 0.0,
    }
    with rasterio.open(fpath, "w", **profile) as dst:
        dst.write(data)

    [(tile, mask)] = list(
        iter_get_tiled_img(
            fpath_img=fpath,
            dataset_band_order=SEVEN_BANDS,
            model_band_order=FIVE_BAND_MODEL_ORDER,
            window=(0, 0, width, height),
        )
    )

    assert tile.shape == (height, width, len(FIVE_BAND_MODEL_ORDER))
    assert tile[0, 0, :].tolist() == [7, 5, 4, 3, 2]
    assert mask.shape == (height, width)
