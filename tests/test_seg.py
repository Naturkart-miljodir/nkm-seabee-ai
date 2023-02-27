
from pathlib import Path
from click.testing import CliRunner
from yacs.config import CfgNode as CN

import pytest

from nrseabee import (
    seg_02_EDA,
    seg_04_train,
    seg_05_test
)


TEST_DATADIR = Path(
    "/nr/samba/jodata9/pro/seabee/data/"
    "2020_niva_frisk_oslofjord/raster/resampled_5cm/training_data"
)


@pytest.fixture
def runner():
    return CliRunner()


@pytest.fixture(scope="module")
def datadir(tmp_path_factory):
    return tmp_path_factory.mktemp("data")


@pytest.fixture
def inputdef():
    return "config/input_tox_seg.yml"


@pytest.fixture(scope="module")
def cfg(datadir):
    from nrseabee.seg_defaults import get_cfg_defaults
    cfg = get_cfg_defaults()
    cfg.merge_from_file("config/config_tox.yaml")
    cfg.DPATH_SAVE = str(datadir / "output")
    cfg.DPATH_TMP = str(datadir / "tmp")
    cfg.DPATH_WORK = str(datadir / "work")
    cfg.DPATH_MODELS = str(datadir / "models")
    cfg.DPATH_RESULTS = str(datadir / "results")

    cfg_file = datadir / "config.yaml"
    with cfg_file.open("w") as fid:
        fid.write(cfg.dump())

    return str(cfg_file)


def test_seg_chain(runner, datadir, inputdef, cfg):
    steps = [
        seg_02_EDA,
        seg_04_train,
        seg_05_test
    ]
    idef = inputdef
    for step in steps:
        sname = step.__name__.split(".")[-1]
        print(sname)
        odef = datadir / f"output_{sname}.yml"
        result = runner.invoke(
            step.cli,
            [str(idef), "-o", str(odef), "-c", str(cfg)]
        )
        print(result.output)
        if result.exit_code:
            print(result.exc_info)
        assert result.exit_code == 0
        idef = odef
        assert idef.exists(), "No output found"
