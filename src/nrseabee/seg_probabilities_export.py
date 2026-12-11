"""Write level 1 class probabilities as scaled uint8 GeoTIFF bands."""

from contextlib import contextmanager
from pathlib import Path

import numpy as np
import rasterio

from nrseabee.utils.util_seg import get_level_indices


@contextmanager
def open_probabilities_export(config, model_metadata, image, results_directory, profile):
    """Yield the optional writer and register the TIFF after it closes successfully."""
    settings = config.get("PRODUCTION", {})
    if not settings.get("EXPORT_SOFTMAX_SCORES_LEVEL1", False):
        yield None
        return
    if model_metadata["classifier_type"] != "hierarchical":
        raise ValueError("EXPORT_SOFTMAX_SCORES_LEVEL1 requires a hierarchical model")

    path = Path(results_directory) / (Path(image.image_path).stem + "_softmax_scores_lev1.tif")
    codes = model_metadata["codes"]
    classes = model_metadata["classes"]
    level1_indices = get_level_indices(codes)[0]
    band_count = len(level1_indices)
    options = dict(profile, count=band_count, dtype="uint8", nodata=255, compress="lzw",
                   tiled=True, blockxsize=256, blockysize=256, BIGTIFF="YES", photometric="MINISBLACK")
    with rasterio.open(path, "w", **options) as dataset:
        dataset.scales = (1 / 254,) * band_count
        for band_number, class_index in enumerate(level1_indices, start=1):
            code, name = codes[class_index], classes[class_index]
            dataset.set_band_description(band_number, f"{code}: {name}")
        yield dataset
    image.softmax_level1_path = str(path.resolve())
    print(f"Saved softmax scores at {path}", flush=True)


def write_probabilities_tile(dataset, window, buffers, mask, crop):
    probability_sums, _, weight_sums = buffers
    scores = encode_probabilities(probability_sums[0][crop], weight_sums[0][crop], mask[crop])
    dataset.write(scores, window=window)


def encode_probabilities(probability_sums, weight_sums, mask):
    """Consume a crop of the reusable probability buffer after classification."""
    valid = (mask != 0) & (weight_sums > 0) & np.isfinite(probability_sums).all(axis=-1)
    np.divide(probability_sums, weight_sums[..., None], out=probability_sums, where=valid[..., None])
    np.clip(probability_sums, 0, 1, out=probability_sums)
    probability_sums *= 254
    np.rint(probability_sums, out=probability_sums)
    probability_sums[~valid] = 255
    return np.moveaxis(probability_sums.astype(np.uint8), -1, 0)
