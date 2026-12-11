import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin
import torch
from yacs.config import CfgNode as CN

from nrseabee import seg_production
from nrseabee.loss.yolo_type_loss import YoloMarginalTypeLoss
from nrseabee.seg_defaults import get_cfg_defaults
from nrseabee.seg_probabilities_export import encode_probabilities
from nrseabee.utils.util_graph import create_class_hierarchy_matrix
from nrseabee.utils.util_seg import get_level_indices, predict_one_img_merge_mode_hier


@pytest.mark.parametrize("tta", [False, True])
def test_blended_probabilities_are_normalized_and_buffers_reusable(tta):
    codes = [11, 12, 1110, 1210, 111010, 111020, 121010]
    indices = get_level_indices(codes)
    criterion = YoloMarginalTypeLoss(
        torch.tensor(codes), torch.tensor(create_class_hierarchy_matrix(codes)))

    class ConstantModel(torch.nn.Module):
        def forward(self, images):
            logits = torch.log(torch.tensor([0.2, 0.1, 0.7], device=images.device))
            return logits[None, :, None, None].expand(images.shape[0], 3, *images.shape[-2:])

    settings = get_cfg_defaults().TEST
    settings.SIZE = [8, 8]
    settings.STRIDE = 4
    metadata = {"mean_scr": [1] * len(codes), "std_scr": [1] * len(codes)}
    image = np.ones((12, 12, 1), dtype=np.float32)
    buffers = (
        [np.zeros((12, 12, len(level)), dtype=np.float32) for level in indices],
        [np.zeros((12, 12, len(level)), dtype=np.float32) for level in indices],
        [np.zeros((12, 12), dtype=np.float64) for level in indices],
    )
    arguments = (ConstantModel(), image, settings, metadata, indices, criterion, torch.device("cpu"))
    baseline_predictions, baseline_certainty = predict_one_img_merge_mode_hier(
        *arguments, tta=tta, buffers=buffers)
    for repeat in range(2):
        predictions, certainty = predict_one_img_merge_mode_hier(*arguments, tta=tta, buffers=buffers)
        probability_sums, _, weight_sums = buffers
        scores = encode_probabilities(probability_sums[0], weight_sums[0], image[:, :, 0])
        np.testing.assert_array_equal(scores[0, 1:-1, 1:-1], 76)
        np.testing.assert_array_equal(scores[1, 1:-1, 1:-1], 178)
        assert (scores[:, 0] == 255).all()
        np.testing.assert_array_equal(predictions, baseline_predictions)
        np.testing.assert_allclose(certainty, baseline_certainty)


@pytest.fixture
def production_case(tmp_path, monkeypatch):
    settings = get_cfg_defaults()
    settings.TEST.DEVICE = "cpu"
    settings.DATASET.WIN_SIZE = [256, 256]
    source_path = tmp_path / "source.tif"
    transform = from_origin(500000, 7700000, 0.1, 0.1)
    image = np.ones((1, 256, 768), dtype=np.uint8)
    image[:, :, 256:512] = 0  # A whole skipped tile must still read as nodata.
    image[:, 70:80, 70:80] = 0
    with rasterio.open(source_path, "w", driver="GTiff", count=1, width=768,
                       height=256, dtype="uint8", nodata=0, crs="EPSG:32633",
                       transform=transform) as source:
        source.write(image)
    codes = [11, 12, 1110, 1210, 111010, 121010]
    metadata = {
        "classifier_type": "hierarchical", "band_order": ["RED"],
        "norm_mean": [0], "norm_std": [1], "codes": codes,
        "classes": ["first", "second", "first child", "second child", "leaf one", "leaf two"],
        "loss_function": "yolo_marginal_l1", "class_definition_file": None,
    }
    monkeypatch.setattr(seg_production.util_io, "load_model", lambda path: ({}, metadata, settings))
    monkeypatch.setattr(seg_production, "load_seg_model", lambda **arguments: torch.nn.Identity())
    monkeypatch.setattr(seg_production, "build_criterion", lambda *arguments: None)

    def predict_tile(model, tile, *arguments, buffers, **options):
        height, width = tile.shape[:2]
        predictions = [np.ones((height, width), dtype=np.uint8) for level in range(3)]
        certainty = [np.full((height, width), 0.8, dtype=np.float32) for level in range(3)]
        probability_sums, _, weight_sums = buffers
        probability_sums[0][:] = [0.5, 1.5]
        weight_sums[0][:] = 2
        weight_sums[0][100, 100] = 0
        return predictions, certainty

    monkeypatch.setattr(seg_production, "predict_one_img_merge_mode_hier", predict_tile)
    inputs = CN({"dataset": {"images": {"survey": {
        "image_path": str(source_path), "band_order": ["RED"],
    }}}})
    return settings, inputs, metadata


def test_uint8_export(production_case, tmp_path):
    settings, inputs, metadata = production_case
    settings.PRODUCTION.EXPORT_SOFTMAX_SCORES_LEVEL1 = True
    outputs = seg_production.predict_raster(tmp_path / "model.zip", tmp_path, inputs, settings)
    softmax_path = outputs.images.survey.softmax_level1_path
    assert softmax_path.endswith("_softmax_scores_lev1.tif")
    with rasterio.open(softmax_path) as scores, rasterio.open(inputs.dataset.images.survey.image_path) as source:
        assert scores.count == 2
        assert scores.dtypes == ("uint8", "uint8")
        assert (scores.height, scores.width) == (source.height, source.width)
        assert scores.transform == source.transform
        assert scores.crs == source.crs
        assert scores.nodata == 255
        assert scores.scales == (1 / 254, 1 / 254)
        assert scores.offsets == (0, 0)
        assert scores.descriptions == ("11: first", "12: second")
        assert scores.compression.value == "LZW"
        assert scores.overviews(1) == []
        values = scores.read()
        np.testing.assert_allclose(values[:, 50, 50] / 254, [0.25, 0.75], atol=0.5 / 254)
        assert (values[:, 75, 75] == 255).all()
        assert (values[:, 100, 100] == 255).all()
        assert (values[:, :, 256:512] == 255).all()
        assert (values[:, 0, :] == 255).all()


def test_export_disabled_by_default(production_case, tmp_path):
    settings, inputs, metadata = production_case
    assert not settings.PRODUCTION.EXPORT_SOFTMAX_SCORES_LEVEL1
    outputs = seg_production.predict_raster(tmp_path / "model.zip", tmp_path, inputs, settings)
    assert "softmax_level1_path" not in outputs.images.survey
    assert not list(tmp_path.glob("*softmax*"))


def test_flat_model_export_rejected(production_case, tmp_path):
    settings, inputs, metadata = production_case
    settings.PRODUCTION.EXPORT_SOFTMAX_SCORES_LEVEL1 = True
    metadata["classifier_type"] = "flat"
    with pytest.raises(ValueError, match="requires a hierarchical model"):
        seg_production.predict_raster(tmp_path / "model.zip", tmp_path, inputs, settings)
