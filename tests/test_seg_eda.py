import numpy as np
import pytest
from yacs.config import CfgNode

from nrseabee.seg_02_EDA import eda
from nrseabee.seg_defaults import get_cfg_defaults


def test_normalization_statistics_use_only_training_areas(tmp_path, write_segmentation_area):
    images = {}
    for name, values in {
        "train": [[1, 3], [1, 3]],
        "validation": [[100, 200], [100, 200]],
        "test": [[1000, 2000], [1000, 2000]],
    }.items():
        image = np.array([values], dtype=np.float32)
        images[name] = write_segmentation_area(name, image, np.zeros((2, 2), dtype=np.uint8))
    inputs = CfgNode({
        "model": {"classifier_type": "flat"},
        "dataset": {
            "n_bands": 1, "band_order": ["RED"], "classes": ["rock"], "codes": [10],
            "images": images, "val_areas": ["validation"], "test_areas": ["test"],
        },
    })
    settings = get_cfg_defaults()
    settings.DPATH_WORK = str(tmp_path)

    eda(inputs, settings)

    statistics = inputs.dataset.band_statistics
    assert set(statistics.per_area) == {"train", "validation", "test"}
    assert statistics.aggregate.n_pixels == 4
    assert statistics.aggregate.bands[0] == pytest.approx({"mean": 2, "std": 1, "min": 1, "max": 3})
