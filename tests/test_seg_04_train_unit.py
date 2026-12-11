import math

import pytest
import torch
from yacs.config import CfgNode as CN

from nrseabee.seg_band_order import (
    get_training_band_order,
    validate_checkpoint_band_order_compatibility,
    validate_checkpoint_metadata_band_order,
    validate_training_band_order,
)
from nrseabee.seg_04_train import (
    BestCheckpoint,
    _update_best_checkpoint,
    load_model_train,
)
from nrseabee.seg_constants import (
    SEABEE_PRETRAINED_MSI_BAND_ORDER,
    SEABEE_PRETRAINED_RGB_BAND_ORDER,
)
from nrseabee.seg_defaults import get_cfg_defaults


RGB_BAND_ORDER = SEABEE_PRETRAINED_RGB_BAND_ORDER
MSI_BAND_ORDER = SEABEE_PRETRAINED_MSI_BAND_ORDER


def _record(epoch, auroc):
    return {
        "epoch": epoch,
        "loss": 2.0,
        "acc": 0.4,
        "iou": 0.2,
        "auroc": auroc,
    }


def test_best_auroc_checkpoint_replaces_nan_first_epoch(tmp_path):
    record_path = tmp_path / "best_record.txt"
    checkpoint = BestCheckpoint(tmp_path / "model_best_auroc.zip")

    epoch_0_path = tmp_path / "model_0.zip"
    epoch_0_path.write_text("nan epoch\n")
    assert _update_best_checkpoint(
        "auroc",
        checkpoint,
        _record(epoch=0, auroc=float("nan")),
        epoch_0_path,
        record_path,
    )
    assert checkpoint.path.read_text() == "nan epoch\n"
    assert math.isnan(checkpoint.record["auroc"])

    epoch_1_path = tmp_path / "model_1.zip"
    epoch_1_path.write_text("finite epoch\n")
    assert _update_best_checkpoint(
        "auroc",
        checkpoint,
        _record(epoch=1, auroc=0.61),
        epoch_1_path,
        record_path,
    )

    assert checkpoint.path.read_text() == "finite epoch\n"
    assert checkpoint.record["auroc"] == pytest.approx(0.61)
    assert record_path.read_text().splitlines() == [
        "best_auroc epoch_0_loss_2.000000_acc_0.4000_iou_0.2000_auroc_nan",
        "best_auroc epoch_1_loss_2.000000_acc_0.4000_iou_0.2000_auroc_0.6100",
    ]


def test_get_training_band_order_uses_dataset_metadata():
    datasetinfo = CN(new_allowed=True)
    datasetinfo.n_bands = 3
    datasetinfo.band_order = ["NIR", "RED", "GREEN"]

    band_order = get_training_band_order(datasetinfo)

    assert band_order == ["NIR", "RED", "GREEN"]
    assert list(datasetinfo.band_order) == ["NIR", "RED", "GREEN"]


def test_get_training_band_order_rejects_missing_dataset_metadata():
    datasetinfo = CN(new_allowed=True)
    datasetinfo.n_bands = 3

    with pytest.raises(ValueError, match="dataset.band_order is missing"):
        get_training_band_order(datasetinfo)


def test_get_training_band_order_rejects_length_mismatch():
    datasetinfo = CN(new_allowed=True)
    datasetinfo.n_bands = 5
    datasetinfo.band_order = ["RED", "GREEN", "BLUE"]

    with pytest.raises(ValueError, match="dataset.band_order has 3 entries"):
        get_training_band_order(datasetinfo)


class _FakeSegModel:
    def __init__(self):
        self.state_dict_called = False
        self.load_state_dict_called = False

    def state_dict(self):
        self.state_dict_called = True
        return {"weight": torch.zeros(1)}

    def load_state_dict(self, state_dict):
        self.load_state_dict_called = True


def _mock_model_load(
    monkeypatch,
    *,
    load_checkpoint,
    band_order,
    checkpoint_meta=None,
):
    model = _FakeSegModel()
    selected_checkpoint_ids = []
    model_kwargs = []

    idict = CN(new_allowed=True)
    idict.model = CN(new_allowed=True)
    idict.model.network = "unet"
    idict.model.classifier_type = "flat"
    idict.dataset = CN(new_allowed=True)
    idict.dataset.n_bands = len(band_order)
    idict.dataset.band_order = list(band_order)

    cfg = CN(new_allowed=True)
    cfg.MODEL = CN(new_allowed=True)
    cfg.MODEL.NAME = "unet"
    cfg.MODEL.BACKBONE = "resnet50"
    cfg.MODEL.LOAD_CHECKPOINT = load_checkpoint
    cfg.TRAIN = CN(new_allowed=True)
    cfg.TRAIN.DEVICE = "cpu"

    def fake_import_model(checkpoint_id, cfg, pretrained):
        selected_checkpoint_ids.append(checkpoint_id)
        return "/tmp/pretrained.zip"

    def fake_load_seg_model(**kwargs):
        model_kwargs.append(kwargs)
        return model

    monkeypatch.setattr("nrseabee.seg_04_train.load_seg_model", fake_load_seg_model)
    monkeypatch.setattr("nrseabee.seg_04_train.import_model", fake_import_model)
    monkeypatch.setattr(
        "nrseabee.seg_04_train.load_model",
        lambda path, map_location: (
            {"weight": torch.ones(1)},
            checkpoint_meta,
            CN(new_allowed=True),
        ),
    )
    return model, selected_checkpoint_ids, model_kwargs, idict, cfg


def test_default_checkpoint_and_band_order_are_msi_unet():
    cfg = get_cfg_defaults()

    assert cfg.MODEL.LOAD_CHECKPOINT == "segmentation/MSI_UNET"
    assert tuple(cfg.MODEL.BAND_ORDER) == MSI_BAND_ORDER


@pytest.mark.parametrize(
    ("checkpoint_id", "band_order"),
    [
        ("segmentation/RGB_UNET", RGB_BAND_ORDER),
        ("segmentation/MSI_UNET", MSI_BAND_ORDER),
    ],
)
def test_explicit_legacy_checkpoint_uses_its_known_band_order(
    monkeypatch, checkpoint_id, band_order
):
    model, selected_ids, model_kwargs, idict, cfg = _mock_model_load(
        monkeypatch,
        load_checkpoint=checkpoint_id,
        band_order=band_order,
        checkpoint_meta=CN(new_allowed=True),
    )

    with pytest.warns(UserWarning, match="does not declare meta.band_order"):
        loaded_model = load_model_train(idict, [1, 2], cfg)

    assert loaded_model is model
    assert selected_ids == [checkpoint_id]
    assert model_kwargs[0]["model_cfg"] is cfg.MODEL
    assert model_kwargs[0]["model_cfg"].LOAD_CHECKPOINT == checkpoint_id
    assert model.load_state_dict_called


def test_legacy_checkpoint_rejects_wrong_training_band_order(monkeypatch):
    model, selected_ids, model_kwargs, idict, cfg = _mock_model_load(
        monkeypatch,
        load_checkpoint="segmentation/MSI_UNET",
        band_order=RGB_BAND_ORDER,
    )

    with pytest.raises(ValueError, match="requires band_order"):
        load_model_train(idict, [1, 2], cfg)

    assert not selected_ids
    assert not model_kwargs
    assert not model.state_dict_called
    assert not model.load_state_dict_called


def test_legacy_checkpoint_rejects_conflicting_archive_metadata(monkeypatch):
    model, _, _, idict, cfg = _mock_model_load(
        monkeypatch,
        load_checkpoint="segmentation/RGB_UNET",
        band_order=RGB_BAND_ORDER,
        checkpoint_meta={"band_order": ["BLUE", "GREEN", "RED"]},
    )

    with pytest.raises(ValueError, match="model input band order"):
        load_model_train(idict, [1, 2], cfg)

    assert not model.state_dict_called
    assert not model.load_state_dict_called


def test_checkpoint_metadata_rejects_conflicting_model_band_order():
    with pytest.raises(ValueError, match="model input band order"):
        validate_checkpoint_metadata_band_order(
            checkpoint_id="segmentation/RGB_UNET",
            checkpoint_meta={"band_order": ["BLUE", "GREEN", "RED"]},
            model_band_order=RGB_BAND_ORDER,
        )


def test_checkpoint_metadata_accepts_model_band_order_directly():
    model_band_order = ["NIR", "RED", "GREEN"]

    validate_checkpoint_metadata_band_order(
        checkpoint_id="custom/checkpoint",
        checkpoint_meta={"band_order": model_band_order},
        model_band_order=model_band_order,
    )


def test_checkpoint_metadata_warns_when_legacy_metadata_is_missing():
    with pytest.warns(UserWarning, match="known legacy band-order contract"):
        validate_checkpoint_metadata_band_order(
            checkpoint_id="segmentation/RGB_UNET",
            checkpoint_meta=CN(new_allowed=True),
            model_band_order=RGB_BAND_ORDER,
        )


def test_checkpoint_metadata_rejects_missing_metadata_without_legacy_contract():
    with pytest.raises(ValueError, match="no known legacy band-order contract"):
        validate_checkpoint_metadata_band_order(
            checkpoint_id="custom/checkpoint",
            checkpoint_meta=None,
            model_band_order=RGB_BAND_ORDER,
        )


def test_random_initialization_does_not_import_seabee_checkpoint(monkeypatch):
    model, selected_ids, model_kwargs, idict, cfg = _mock_model_load(
        monkeypatch,
        load_checkpoint="none",
        band_order=MSI_BAND_ORDER,
    )

    loaded_model = load_model_train(idict, [1, 2], cfg)

    assert loaded_model is model
    assert not selected_ids
    assert model_kwargs[0]["model_cfg"].LOAD_CHECKPOINT == "none"
    assert not model.load_state_dict_called


def test_imagenet_initialization_warns_about_positional_band_weights(monkeypatch):
    band_order = ["NIR_BROAD", "RED_EDGE_1", "RED", "GREEN", "BLUE"]
    model, selected_ids, model_kwargs, idict, cfg = _mock_model_load(
        monkeypatch,
        load_checkpoint="imagenet",
        band_order=band_order,
    )

    with pytest.warns(UserWarning, match="assigned positionally"):
        loaded_model = load_model_train(idict, [1, 2], cfg)

    assert loaded_model is model
    assert not selected_ids
    assert model_kwargs[0]["model_cfg"].LOAD_CHECKPOINT == "imagenet"
    assert not model.load_state_dict_called


def _make_load_checkpoint_cfg(load_checkpoint: str) -> CN:
    cfg = CN(new_allowed=True)
    cfg.MODEL = CN(new_allowed=True)
    cfg.MODEL.LOAD_CHECKPOINT = load_checkpoint
    return cfg


@pytest.mark.parametrize(
    "band_order",
    [
        ["NIR_BROAD", "RED_EDGE_1", "RED", "GREEN", "BLUE"],
        ["BLUE", "GREEN", "RED"],
    ],
)
def test_imagenet_accepts_any_band_order_with_positional_warning(band_order):
    cfg = _make_load_checkpoint_cfg("imagenet")

    with pytest.warns(UserWarning, match="ignores MODEL.BAND_ORDER semantics"):
        validate_checkpoint_band_order_compatibility(cfg, band_order)


def test_imagenet_warning_describes_rgb_blue_positional_sources():
    cfg = _make_load_checkpoint_cfg("imagenet")

    with pytest.warns(
        UserWarning,
        match=r"\['RED', 'GREEN', 'BLUE', 'BLUE', 'BLUE'\]",
    ):
        validate_checkpoint_band_order_compatibility(
            cfg,
            ["NIR_BROAD", "RED_EDGE_1", "RED", "GREEN", "BLUE"],
        )


def test_seabee_checkpoint_validation_does_not_emit_imagenet_warning():
    cfg = _make_load_checkpoint_cfg("segmentation/MSI_UNET")

    validate_checkpoint_band_order_compatibility(cfg, MSI_BAND_ORDER)


def test_training_band_order_accepts_non_rgb_first_imagenet_order():
    cfg = _make_load_checkpoint_cfg("imagenet")
    datasetinfo = CN(new_allowed=True)
    datasetinfo.n_bands = 5
    datasetinfo.band_order = [
        "NIR_BROAD",
        "RED_EDGE_1",
        "RED",
        "GREEN",
        "BLUE",
    ]

    with pytest.warns(UserWarning, match="assigned positionally"):
        assert validate_training_band_order(cfg, datasetinfo) == list(
            datasetinfo.band_order
        )
