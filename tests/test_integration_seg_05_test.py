import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import rasterio
import torch

from nrseabee import seg_05_test
from nrseabee.seg_defaults import get_cfg_defaults
from nrseabee.utils.util_io import save_model


@pytest.fixture
def evaluation_artifacts(tmp_path, monkeypatch, hierarchical_inputs):
    settings = get_cfg_defaults()
    settings.MODEL.LOAD_CHECKPOINT = "none"
    settings.MODEL.USE_L1_REGION_LOSS = False
    settings.TEST.DEVICE = "cpu"
    settings.TEST.DETERMINISTIC = False
    settings.TEST.TTA = False
    settings.TEST.SIZE = [16, 16]
    settings.TEST.STRIDE = 8
    settings.DATASET.WIN_SIZE = [24, 24]
    inputs = hierarchical_inputs
    model = torch.nn.Conv2d(2, 2, kernel_size=1)
    with torch.no_grad():
        model.weight.copy_(torch.tensor([[-1.0, 0.0], [1.0, 0.0]])[:, :, None, None])
        model.bias.zero_()
    metadata = {
        "classes": list(inputs.dataset.classes), "codes": list(inputs.dataset.codes),
        "classifier_type": "hierarchical", "loss_function": settings.MODEL.LOSS,
        "band_order": ["RED", "NIR"], "norm_mean": [1.5, 10.5], "norm_std": [1, 1],
        "mean_scr": [0.5] * 6, "std_scr": [1] * 6,
    }
    checkpoint_path = tmp_path / "model.zip"
    save_model(checkpoint_path, model.state_dict(), metadata, settings)
    monkeypatch.setattr(
        seg_05_test, "load_seg_model",
        lambda **arguments: torch.nn.Conv2d(2, 2, kernel_size=1),
    )
    output_directory = tmp_path / "evaluation"
    output_directory.mkdir()

    try:
        outputs = seg_05_test.test_model(checkpoint_path, output_directory, inputs, settings)
    finally:
        plt.close("all")
    return output_directory, outputs


def test_evaluation_writes_predictions_masking_and_scores(evaluation_artifacts):
    output_directory, outputs = evaluation_artifacts

    assert set(outputs.images) == {"test"}
    expected_pixels = np.indices((24, 24)).sum(axis=0) % 2
    expected_predictions = np.full((3, 24, 24), 255, dtype=np.uint8)
    # Evaluation excludes the five-pixel outer boundary of this single window.
    expected_predictions[:, 5:-5, 5:-5] = expected_pixels[5:-5, 5:-5]
    valid_pixels = expected_predictions != 255
    with rasterio.open(outputs.images.test.prediction_path) as predictions:
        assert predictions.count == 3
        assert predictions.dtypes == ("uint8",) * 3
        assert predictions.nodata == 255
        np.testing.assert_array_equal(predictions.read(), expected_predictions)
    with rasterio.open(outputs.images.test.certainty_path) as certainty:
        assert certainty.count == 3
        assert certainty.dtypes == ("float32",) * 3
        assert certainty.nodata == 255
        values = certainty.read()
        np.testing.assert_allclose(values[valid_pixels], 1.0, atol=1e-6)
        assert (values[~valid_pixels] == 255).all()

    scores = json.loads((output_directory / "scores.json").read_text())
    assert scores["accuracy"] == pytest.approx(1)
    # The ignored label at (10, 10) must not enter any hierarchy level's scores.
    confusion = pd.read_csv(output_directory / "confusion_matrix.csv", index_col=0)
    assert confusion.to_numpy().sum() == 3 * (14 * 14 - 1)
    np.testing.assert_array_equal(confusion.to_numpy(), np.diag([97, 98, 97, 98, 97, 98]))
