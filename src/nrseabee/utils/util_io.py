
from pathlib import Path
from typing import Union

import numpy as np
import rasterio


def read_tiff(
    fpath: Union[str, Path],
    bands: list = None
) -> np.ndarray:
    """Read tif file using rasterio """
    with rasterio.open(fpath) as f:
        if bands is None:
            img = np.squeeze((np.moveaxis(f.read(), 0, -1)))
        else:
            img = np.dstack(([f.read(b) for b in bands]))
    return img
