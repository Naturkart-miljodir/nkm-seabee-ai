import zipfile

import numpy as np
import torch
import yaml

from nrseabee import seg_04_train
from nrseabee.seg_defaults import MODEL_SELECTION_METRICS, get_cfg_defaults
from nrseabee.utils.util_io import load_model, save_model


def test_training_writes_current_and_best_checkpoints(tmp_path, monkeypatch, hierarchical_inputs):
    settings = get_cfg_defaults()
    settings.MODEL.LOAD_CHECKPOINT = "none"
    settings.MODEL.BAND_ORDER = ["RED", "NIR"]
    settings.MODEL.USE_L1_REGION_LOSS = False
    settings.DATASET.NORM_MEAN = [1.5, 10.5]
    settings.DATASET.NORM_STD = [1, 1]
    settings.NUM_WORKERS = 0
    settings.TRAIN.DEVICE = "cpu"
    settings.TRAIN.DETERMINISTIC = False
    settings.TRAIN.MAX_EPOCH = 2
    settings.TRAIN.N_SAMPLES = 2
    settings.TRAIN.BATCH_SIZE_PER_GPU = 2
    settings.TRAIN.SIZE = [24, 24]
    settings.VAL.FULL_VALIDATION_SET = True
    settings.VAL.SIZE = [24, 24]
    settings.VAL.BATCH_SIZE_PER_GPU = 1

    model = torch.nn.Conv2d(2, 2, kernel_size=1)
    with torch.no_grad():
        model.weight.zero_()
        model.bias.copy_(torch.tensor([0.5, -0.5]))
    initial_weight = model.weight.detach().clone()
    monkeypatch.setattr(seg_04_train, "load_model_train", lambda *arguments: model)
    epoch_metadata = []

    def record_checkpoint(path, state_dict, metadata, config, training_config_path):
        epoch_metadata.append(dict(metadata))
        save_model(path, state_dict, metadata, config, training_config_path)

    monkeypatch.setattr(seg_04_train, "save_model", record_checkpoint)
    output_directory = tmp_path / "training"

    checkpoints = seg_04_train.train_model(output_directory, hierarchical_inputs, settings)

    assert not torch.equal(model.weight, initial_weight)
    assert set(checkpoints) == set(MODEL_SELECTION_METRICS)
    assert {path.name for path in output_directory.glob("model_*.zip")} == {
        "model_current.zip", *(f"model_best_{metric}.zip" for metric in MODEL_SELECTION_METRICS),
    }
    current_weights, current_metadata, restored_settings = load_model(
        output_directory / "model_current.zip", map_location="cpu",
    )
    assert current_metadata.epoch == 1
    for name, parameter in model.state_dict().items():
        torch.testing.assert_close(current_weights[name], parameter)
    for name, value in epoch_metadata[-1].items():
        assert current_metadata[name] == value
    assert restored_settings == settings
    assert current_metadata.band_order == ["RED", "NIR"]
    assert current_metadata.norm_mean == [1.5, 10.5]
    for name in ("loss", "acc", "iou", "auroc", "mean_scr", "std_scr"):
        assert np.isfinite(np.asarray(current_metadata[name], dtype=float)).all()

    for metric, checkpoint_path in checkpoints.items():
        _, metadata, _ = load_model(checkpoint_path, map_location="cpu")
        best_value = max(float(record[metric]) for record in epoch_metadata)
        assert float(metadata[metric]) == best_value
        assert metadata[metric] == epoch_metadata[metadata.epoch][metric]

    training_config_path = output_directory / "train_config.yaml"
    training_config = yaml.safe_load(training_config_path.read_text())
    assert training_config["config"] == yaml.safe_load(settings.dump())
    assert training_config["areas"] == {
        "train": ["train"], "val": ["validation"], "test": ["test"],
    }
    with zipfile.ZipFile(output_directory / "model_current.zip") as archive:
        assert archive.read("train_config.yaml") == training_config_path.read_bytes()
