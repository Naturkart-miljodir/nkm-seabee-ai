
import pytest
import pickle
from yacs.config import CfgNode as CN

from nrseabee.utils import util_io


@pytest.fixture()
def model():
    class Model:
        def state_dict():
            return {
                "foo": 1,
                "bar": 2
            }
    return Model()


@pytest.fixture(autouse=True)
def patch_torch(monkeypatch):
    def save_model(state_dict, buffer):
        pickle.dump(state_dict, buffer)

    def load_model(buffer, map_location=None):
        return pickle.load(buffer)

    monkeypatch.setattr(util_io.torch, "save", save_model)
    monkeypatch.setattr(util_io.torch, "load", load_model)


def test_modelio(monkeypatch, tmp_path, model):
    state_dict = {
        "foo": 1,
        "bar": 2
    }
    meta = {
        "name": "Foobar",
        "value": 42
    }
    cfg = CN({
        "TRAIN": CN(dict(DEVICE="cpu", LR=2.0))
    })

    mpath = tmp_path / "foo.zip"
    print(mpath)

    util_io.save_model(mpath, state_dict, meta, cfg)

    state_dict2, meta2, cfg2 = util_io.load_model(mpath)
    assert state_dict == state_dict2
    assert meta["name"] == meta2["name"]
    assert "timestamp" in meta2
    assert cfg2.TRAIN.DEVICE == "cpu"


@pytest.mark.parametrize("metric", ["acc", "iou", "auroc"])
def test_resolve_model_path_uses_metric_checkpoint(tmp_path, metric):
    model_path = tmp_path / f"vega_best_{metric}.zip"
    model_path.touch()
    settings = CN({"DPATH_MODELS": str(tmp_path), "MINIO": {"USE": False}})

    assert util_io.resolve_model_path(CN({"id": "vega"}), metric, settings) == model_path


def test_resolve_model_path_rejects_missing_explicit_checkpoint(tmp_path):
    model_path = tmp_path / "missing.zip"
    inputs = CN({"id": "vega", "path": str(model_path)})

    with pytest.raises(util_io.ModelNotFoundError, match="missing.zip"):
        util_io.resolve_model_path(inputs, "acc", CN())
