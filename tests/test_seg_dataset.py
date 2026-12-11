import numpy as np
import pytest
import torch
from yacs.config import CfgNode

from nrseabee.dataset.SegDataset import SegDataset


@pytest.mark.parametrize("mode", ["full", "crop", "tile"])
@pytest.mark.parametrize("cache", [False, True])
def test_dataset_preserves_alignment_normalization_and_padding(write_segmentation_area, mode, cache):
    labels = np.array([[0, 1, 255], [1, 0, 1]], dtype=np.uint8)
    image = np.arange(12, dtype=np.float32).reshape(2, 2, 3)
    area = write_segmentation_area("survey", image, labels)
    dataset_info = CfgNode({
        "n_bands": 2, "band_order": ["RED", "NIR"], "images": {"survey": area},
    })
    options = {}
    if mode == "crop":
        options["crop_size"] = (4, 4)
    elif mode == "tile":
        options.update(use_sliding_window_for_dataset_iter=True, tile_size=(4, 4))
    dataset = SegDataset(
        dataset_info, ["survey"], n_samples=1, cache=cache,
        norm_mean=[1, 2], norm_std=[2, 4], **options,
    )

    actual_image, actual_labels = dataset[0]

    if mode != "full":
        image = np.pad(image, ((0, 0), (0, 2), (0, 1)), constant_values=0)
        labels = np.pad(labels, ((0, 2), (0, 1)), constant_values=255)
    expected_image = (image - np.array([1, 2])[:, None, None]) / np.array([2, 4])[:, None, None]
    np.testing.assert_allclose(actual_image.numpy(), expected_image)
    np.testing.assert_array_equal(actual_labels.numpy(), labels)
    assert actual_image.dtype == torch.float32
    assert actual_labels.dtype == torch.long
    assert len(dataset) == 1
