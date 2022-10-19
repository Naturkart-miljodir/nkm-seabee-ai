
from pathlib import Path
from click.testing import CliRunner

import pytest

from nrseabee import (
    seg_01_prepare,
    seg_02_EDA,
    seg_03_makeLists,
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
def cfg(tmp_path_factory):
    from nrseabee.seg_defaults import get_cfg_defaults
    tmp_path = tmp_path_factory.mktemp("data")
    cfg = get_cfg_defaults()
    cfg.merge_from_file("config/config_seg.yaml")
    cfg.merge_from_file("config/config_tox.yaml")
    cfg.DPATH_SAVE = str(tmp_path / "output")
    cfg.DATASET.DPATHS_ORG_GT = [str(TEST_DATADIR / "annotations")]
    cfg.DATASET.DPATHS_ORG_IMG = [str(TEST_DATADIR / "images")]
    cfg.DATASET.DPATH_IMG = str(tmp_path / "output" / "img")
    cfg.DATASET.DPATH_GT = str(tmp_path / "output" / "gt")

    cfg_file = tmp_path / "config.yaml"
    with cfg_file.open("w") as fid:
        fid.write(cfg.dump())

    return str(cfg_file)


def test_seg_chain(runner, cfg):
    steps = [
        seg_01_prepare,
        seg_02_EDA,
        seg_03_makeLists,
        seg_04_train,
        seg_05_test
    ]
    for step in steps:
        result = runner.invoke(step.cli, [cfg, "-o", cfg])
        print(result.output)
        assert result.exit_code == 0
