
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
