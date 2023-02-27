
import pytest
import pickle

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

    def load_model(buffer):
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

    mpath = tmp_path / "foo.zip"
    print(mpath)

    util_io.save_model(mpath, state_dict, meta)

    state_dict2, meta2 = util_io.load_model(mpath)
    assert False
    assert state_dict == state_dict2
    assert meta["name"] == meta2["name"]
    assert "timestamp" in meta2

