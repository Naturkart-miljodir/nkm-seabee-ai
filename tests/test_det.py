
from traceback import print_exception
from click.testing import CliRunner

import pytest

from nrseabee import (
    det_pre_processing,
    # det_02_EDA,
    det_04_train,
    det_05_test,
    det_post_processing
)

pytestmark = pytest.mark.external_data


@pytest.fixture
def runner():
    return CliRunner()


@pytest.fixture(scope="module")
def datadir(tmp_path_factory):
    return tmp_path_factory.mktemp("data")


@pytest.fixture
def inputdef():
    return "config/tox_2022_niva_birds.yaml"


@pytest.fixture(scope="module")
def cfg(datadir):
    from nrseabee.det_defaults import get_cfg_defaults
    cfg = get_cfg_defaults()
    cfg.merge_from_file("config/config_tox_det.yaml")
    cfg.DPATH_TMP = str(datadir / "tmp")
    cfg.DPATH_WORK = str(datadir / "work")
    cfg.DPATH_MODELS = str(datadir / "models")
    cfg.DPATH_RESULTS = str(datadir / "results")

    print(f' datadir: {str(datadir)}')

    cfg_file = datadir / "config.yaml"
    with cfg_file.open("w") as fid:
        fid.write(cfg.dump())

    return str(cfg_file)


def test_det_chain(runner, datadir, inputdef, cfg):
    steps = [
        det_pre_processing,
        # det_02_EDA,
        det_04_train,
        det_05_test,
        det_post_processing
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
        if result.exit_code:
            print_exception(*result.exc_info)
        assert result.exit_code == 0
        idef = odef
        assert idef.exists(), "No output found"

        # TODO: Further checks on whether the output is as expected
