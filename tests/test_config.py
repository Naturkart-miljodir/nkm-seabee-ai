import fcntl
import hashlib
import importlib
import json
import multiprocessing
from datetime import datetime
from pathlib import Path
from unittest.mock import Mock

import click
from click.testing import CliRunner
import pytest
import yaml
from yacs.config import CfgNode as CN

from nrseabee import run_record
from nrseabee.config import load_config, write_training_config
from nrseabee.run_record import finish_run_record, start_run_record
from nrseabee.seg_defaults import get_cfg_defaults
from nrseabee.utils.util_io import save_model


@pytest.fixture
def run_inputs(tmp_path):
    inputs = make_inputs()
    inputs.DPATH_RUN = str(tmp_path)
    return inputs


def record_stage(stage, settings, inputs, **details):
    pending = start_run_record(stage, settings, inputs, "input.yaml", "output.yaml")
    finish_run_record(pending, **details)
    return yaml.safe_load((Path(inputs.DPATH_RUN) / "run.yaml").read_text())


def test_run_records_share_configs_and_snapshot_before_work(tmp_path, run_inputs, monkeypatch, capsys):
    monkeypatch.setattr("nrseabee.run_record.git_identity", lambda: {"commit": "abc", "dirty": True})
    settings = get_cfg_defaults()
    pending = start_run_record("eda", settings, run_inputs, "input.yaml", "output.yaml")
    assert "WARNING" in capsys.readouterr().err
    settings.TRAIN.LR = 0.123
    assert not (tmp_path / "run.yaml").exists()
    finish_run_record(pending)
    record_stage("preproc", get_cfg_defaults(), run_inputs)
    record = record_stage("train", settings, run_inputs, results="models", areas={"train": ["area_1"]})

    assert set(record["configs"]) == {"c1", "c2"}
    assert record["stages"]["eda"]["config_id"] == record["stages"]["preproc"]["config_id"] == "c1"
    assert record["stages"]["train"]["config_id"] == "c2"
    assert record["configs"]["c2"]["TRAIN"]["LR"] == 0.123
    for entry in record["stages"].values():
        assert entry["git"] == {"commit": "abc", "dirty": True}
        assert datetime.fromisoformat(entry["finished_at"]) >= datetime.fromisoformat(entry["started_at"])
        assert Path(entry["input"]).is_absolute()
        assert Path(entry["output"]).is_absolute()
    assert Path(record["stages"]["train"]["results"]).is_absolute()
    assert record["stages"]["train"]["areas"] == {"train": ["area_1"]}
    assert list(record["stages"]["eda"]) == [
        "config_id", "input", "output", "started_at", "finished_at", "git",
    ]
    assert list(record["stages"]["train"]) == [
        "config_id", "input", "areas", "output", "results", "started_at", "finished_at", "git",
    ]


def test_rerun_archives_each_replaced_entry_once(tmp_path, run_inputs):
    settings = get_cfg_defaults()
    record_stage("preproc", settings, run_inputs)
    original = record_stage("eda", settings, run_inputs)
    record_stage("preproc", settings, run_inputs)
    assert yaml.safe_load((tmp_path / "run_01.yaml").read_text()) == original
    record_stage("eda", settings, run_inputs)
    assert not (tmp_path / "run_02.yaml").exists()
    before_hand_run = yaml.safe_load((tmp_path / "run.yaml").read_text())
    record_stage("eda", settings, run_inputs)
    assert yaml.safe_load((tmp_path / "run_02.yaml").read_text()) == before_hand_run


def test_rerun_prunes_unused_configs(tmp_path, run_inputs):
    settings = get_cfg_defaults()
    record_stage("eda", settings, run_inputs)
    settings.TRAIN.LR = 0.123
    record = record_stage("eda", settings, run_inputs)
    assert list(record["configs"]) == ["c2"]
    archived = yaml.safe_load((tmp_path / "run_01.yaml").read_text())
    assert list(archived["configs"]) == ["c1"]


def test_crash_leaves_run_unchanged(tmp_path, run_inputs, monkeypatch):
    settings = get_cfg_defaults()
    record_stage("eda", settings, run_inputs)
    original = (tmp_path / "run.yaml").read_bytes()
    pending = start_run_record("preproc", settings, run_inputs, "input.yaml", None)
    assert (tmp_path / "run.yaml").read_bytes() == original

    def fail_replace(*arguments):
        raise OSError("write failed")

    monkeypatch.setattr("nrseabee.run_record.os.replace", fail_replace)
    with pytest.raises(OSError, match="write failed"):
        finish_run_record(pending)
    assert (tmp_path / "run.yaml").read_bytes() == original
    assert {path.name for path in tmp_path.iterdir()} == {"run.yaml", "run.yaml.lock"}


def test_no_run_field_disables_recording(tmp_path):
    assert start_run_record("eda", get_cfg_defaults(), make_inputs(), "input.yaml", None) is None
    finish_run_record(None)
    assert not list(tmp_path.iterdir())


def test_stage_work_failure_leaves_run_unchanged(tmp_path, run_inputs, monkeypatch):
    module = importlib.import_module("nrseabee.seg_02_EDA")
    record_stage("eda", get_cfg_defaults(), run_inputs)
    original = (tmp_path / "run.yaml").read_bytes()
    input_path = tmp_path / "input.yaml"
    input_path.write_text(run_inputs.dump())

    def fail_work(*arguments):
        raise RuntimeError("stage failed")

    monkeypatch.setattr(module, "eda", fail_work)
    result = CliRunner().invoke(module.cli, [str(input_path), "-o", str(tmp_path / "output.yaml")])
    assert isinstance(result.exception, RuntimeError)
    assert (tmp_path / "run.yaml").read_bytes() == original
    assert not (tmp_path / "run_01.yaml").exists()
    assert not (tmp_path / "output.yaml").exists()


def test_production_preproc_and_postproc_model(tmp_path, run_inputs):
    run_inputs.mode = "production"
    settings = get_cfg_defaults()
    record_stage("preproc", settings, run_inputs)
    run_inputs.model.path = "unopened_checkpoint.zip"
    record = record_stage("postproc", settings, run_inputs, results=tmp_path)
    assert "preproc_production" in record["stages"]
    assert record["stages"]["postproc"]["model"] == {
        "path": str(Path("unopened_checkpoint.zip").resolve())
    }


@pytest.mark.parametrize("stage", ["test", "production"])
def test_inference_record_model_and_scores(tmp_path, run_inputs, monkeypatch, stage):
    monkeypatch.setattr("nrseabee.config.git_identity", lambda: {"commit": "trained", "dirty": False})
    monkeypatch.setattr(run_record, "git_identity", lambda: {"commit": "inference", "dirty": False})
    settings, training_path = make_training_record(tmp_path)
    model_path = tmp_path / "model.zip"
    save_model(model_path, {}, {}, settings, training_path)
    run_inputs.model.path = str(model_path)
    scores = {"pA": 70, "mA": 60, "mIoU": 50, "fIU": 40}
    (tmp_path / "scores.json").write_text(json.dumps({**scores, "accuracy": 0.7}))
    record = record_stage(stage, settings, run_inputs, results=tmp_path)
    entry = record["stages"][stage]
    assert list(entry) == [
        "config_id", "input", "model", "output", "results",
        *(["scores"] if stage == "test" else []),
        "started_at", "finished_at", "git",
    ]
    assert entry["model"] == {
        "path": str(model_path),
        "sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
        "git_commit": "trained",
    }
    assert entry["git"] == {"commit": "inference", "dirty": False}
    if stage == "test":
        assert entry["scores"] == scores


@pytest.mark.parametrize("override", [False, True])
def test_relative_run_directory_uses_declaring_yaml_directory(tmp_path, monkeypatch, override):
    input_directory = tmp_path / "inputs"
    input_directory.mkdir()
    input_path = input_directory / "input.yaml"
    inputs = make_inputs()
    inputs.DPATH_RUN = "../output/"
    input_path.write_text(inputs.dump())
    input_paths = [input_path]
    expected = tmp_path / "output/"
    if override:
        override_path = tmp_path / "override.yaml"
        override_path.write_text("DPATH_RUN: overridden/\n")
        input_paths.append(override_path)
        expected = tmp_path / "overridden/"
    monkeypatch.chdir("/tmp")
    _, loaded = load_config("preproc", input_paths=input_paths, config_paths=[])
    assert loaded.DPATH_RUN == str(expected)


def test_shared_config_sets_run_directory_for_both_chains(tmp_path, monkeypatch):
    config_directory = tmp_path / "configs"
    config_directory.mkdir()
    settings_path = config_directory / "config.yaml"
    settings_path.write_text("DPATH_RUN: ../records/\nTRAIN:\n  LR: 0.123\n")
    monkeypatch.chdir("/tmp")
    for mode in ("train", "production"):
        inputs = make_inputs()
        inputs.mode = mode
        input_path = tmp_path / f"{mode}.yaml"
        input_path.write_text(inputs.dump())
        settings, loaded = load_config("preproc", input_paths=[input_path], config_paths=[settings_path])
        assert loaded.DPATH_RUN == str(tmp_path / "records/")
        assert settings.TRAIN.LR == 0.123
        assert "DPATH_RUN" not in settings


def test_config_run_directory_overrides_handoff_and_last_config_wins(tmp_path, run_inputs):
    input_path = tmp_path / "handoff.yaml"
    input_path.write_text(run_inputs.dump())
    config_paths = []
    for filename, contents in [
        ("first.yaml", "DPATH_RUN: first/\n"),
        ("second.yaml", "DPATH_RUN: final/\n"),
        ("other.yaml", "TRAIN:\n  LR: 0.123\n"),
    ]:
        config_path = tmp_path / filename
        config_path.write_text(contents)
        config_paths.append(config_path)
    _, loaded = load_config("eda", input_paths=[input_path], config_paths=config_paths)
    assert loaded.DPATH_RUN == str(tmp_path / "final/")
    input_path.write_text(loaded.dump())
    _, restored = load_config("eda", input_paths=[input_path], config_paths=[])
    assert restored.DPATH_RUN == loaded.DPATH_RUN


def test_concurrent_stage_updates_keep_both_entries(tmp_path, run_inputs, monkeypatch):
    context = multiprocessing.get_context("fork")
    write_pending = context.Event()
    allow_write = context.Event()
    replace_file = run_record.os.replace

    def pause_before_replace(source_path, destination_path):
        write_pending.set()
        assert allow_write.wait(timeout=15)
        replace_file(source_path, destination_path)

    monkeypatch.setattr(run_record.os, "replace", pause_before_replace)
    processes = [
        context.Process(target=record_stage, args=(stage, get_cfg_defaults(), run_inputs))
        for stage in ("preproc", "eda")
    ]
    for process in processes:
        process.start()
    try:
        assert write_pending.wait(timeout=15)
        with (tmp_path / "run.yaml.lock").open("a") as lock_file:
            with pytest.raises(BlockingIOError):
                fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
    finally:
        allow_write.set()
        for process in processes:
            process.join(timeout=15)
            if process.is_alive():
                process.terminate()
                process.join(timeout=5)
    for process in processes:
        assert process.exitcode == 0
    record = yaml.safe_load((tmp_path / "run.yaml").read_text())
    assert set(record["stages"]) == {"preproc", "eda"}
    assert list(record["configs"]) == ["c1"]


def test_cli_run_records_handoffs_and_restart(tmp_path, run_inputs, monkeypatch):
    modules = {
        stage: importlib.import_module(f"nrseabee.{module_name}")
        for stage, module_name in [
            ("preproc", "seg_pre_processing"), ("eda", "seg_02_EDA"),
            ("train", "seg_04_train"), ("test", "seg_05_test"),
            ("production", "seg_production"), ("postproc", "seg_post_processing"),
        ]
    }
    settings = get_cfg_defaults()
    settings.DPATH_WORK = str(tmp_path / "work")
    settings.DPATH_RESULTS = str(tmp_path / "results")
    settings_path = tmp_path / "settings.yaml"
    settings_path.write_text(settings.dump())
    run_settings_path = tmp_path / "run_settings.yaml"
    run_settings_path.write_text("DPATH_RUN: ./\n" + settings.dump())
    run_inputs.pop("DPATH_RUN")
    _, training_path = make_training_record(tmp_path)
    model_path = tmp_path / "model.zip"
    save_model(model_path, {}, {}, settings, training_path)
    run_inputs.model.path = str(model_path)
    run_inputs.task = "segmentation"
    run_inputs.mode = "train"
    initial_train = tmp_path / "initial_train.yaml"
    initial_train.write_text(run_inputs.dump())
    run_inputs.mode = "production"
    initial_production = tmp_path / "initial_production.yaml"
    initial_production.write_text(run_inputs.dump())

    def preprocess(inputs, config):
        handoff = modules["preproc"].initalize_odict(inputs, tmp_path)
        handoff.dataset.images = CN()
        return handoff

    def train_model(dpath_output, idict, cfg):
        write_training_config(dpath_output, cfg, idict, areas={"train": [], "val": [], "test": []})
        return {}

    def predict_model(checkpoint_path, result_directory, inputs, config):
        (result_directory / "scores.json").write_text(json.dumps(dict.fromkeys(["pA", "mA", "mIoU", "fIU"], 1)))
        return CN({"images": {}, "classes": [], "codes": [],
                   "classifier_type": "flat", "class_definition_file": "classes.csv"})

    monkeypatch.setattr(modules["preproc"], "pre_process", preprocess)
    monkeypatch.setattr(modules["eda"], "eda", lambda *arguments: None)
    monkeypatch.setattr(modules["train"], "model_exists", lambda *arguments: False)
    monkeypatch.setattr(modules["train"], "train_model", train_model)
    monkeypatch.setattr(modules["test"], "test_model", predict_model)
    monkeypatch.setattr(modules["production"], "predict_raster", predict_model)
    monkeypatch.setattr(modules["postproc"], "convert2code_raster_mask_nodata", lambda *arguments: None)
    clocks = []
    for stage_number, stage in enumerate(("test", "production", "postproc")):
        stage_clock = Mock()
        stage_clock.now.return_value = datetime(2026, 1, 1, stage_number)
        monkeypatch.setattr(modules[stage], "datetime", stage_clock)
        clocks.append(stage_clock)

    steps = [
        ("preproc", initial_train, "preproc"),
        ("eda", tmp_path / "preproc.yaml", "eda"),
        ("train", tmp_path / "eda.yaml", "train"),
        ("test", tmp_path / "train.yaml", "test"),
        ("preproc", initial_production, "preproc_production"),
        ("production", tmp_path / "preproc_production.yaml", "production"),
        ("postproc", tmp_path / "production.yaml", "postproc"),
    ]
    runner = CliRunner()

    def run_steps(selected_steps):
        for stage, input_path, output_name in selected_steps:
            config_path = run_settings_path if stage == "preproc" else settings_path
            output_path = tmp_path / f"{output_name}.yaml"
            result = runner.invoke(modules[stage].cli, [
                str(input_path), "-c", str(config_path), "-o", str(output_path),
            ])
            assert result.exit_code == 0, result.output + str(result.exception)
            handoff = yaml.safe_load(output_path.read_text())
            assert handoff["DPATH_RUN"] == str(tmp_path)
            assert "results" not in handoff
            record = yaml.safe_load((tmp_path / "run.yaml").read_text())
            entry = record["stages"][output_name]
            assert entry["input"] == str(input_path)
            assert entry["output"] == str(output_path)
            if stage in {"test", "production", "postproc"}:
                assert not list(tmp_path.rglob(f"{stage}_config.yaml"))

    run_steps(steps)
    original = yaml.safe_load((tmp_path / "run.yaml").read_text())
    assert set(original["stages"]) == {output_name for _, _, output_name in steps}
    assert list(original["configs"]) == ["c1"]
    for stage_number, stage_clock in enumerate(clocks):
        stage_clock.now.return_value = datetime(2026, 1, 2, stage_number)
    run_steps(steps[3:])
    assert yaml.safe_load((tmp_path / "run_01.yaml").read_text()) == original
    assert not (tmp_path / "run_02.yaml").exists()


def make_inputs():
    return CN({"dataset": {"test_areas": ["vega_area_3"]}, "model": {"id": "vega", "network": "unet"}})


def make_training_record(tmp_path):
    training_config = get_cfg_defaults()
    training_config.TRAIN.LR = 0.123
    dpath_train = tmp_path / "train"
    dpath_train.mkdir()
    areas = {"train": ["vega_area_1"], "val": ["vega_area_2"], "test": ["vega_area_3"]}
    fpath_train_config = write_training_config(dpath_train, training_config, make_inputs(), areas=areas)
    return training_config, fpath_train_config


def test_train_record_has_areas_and_no_model(tmp_path):
    _, fpath_train_config = make_training_record(tmp_path)
    record = yaml.safe_load(fpath_train_config.read_text())

    assert fpath_train_config.name == "train_config.yaml"
    assert list(record) == ["stage", "started_at", "git", "config", "inputs", "areas"]
    assert record["config"]["TRAIN"]["LR"] == 0.123
    assert record["areas"]["val"] == ["vega_area_2"]


def saved_stage_config(stage, directory, settings, inputs):
    config_path = directory / f"{stage}_input.yaml"
    config_path.write_text(yaml.safe_dump({
        "stage": stage, "config": yaml.safe_load(settings.dump()),
        "inputs": yaml.safe_load(inputs.dump()),
    }))
    return config_path


def test_training_config_round_trip(tmp_path):
    settings = get_cfg_defaults()
    settings.TRAIN.LR = 0.123
    settings.TEST.TTA = False
    settings.DATASET.NORM_MEAN = [0.1, 0.2, 0.3]
    settings.DATASET.NORM_STD = [1.0, 1.0, 1.0]
    inputs = make_inputs()
    config_path = write_training_config(tmp_path, settings, inputs)

    restored_settings, restored_inputs = load_config("train", input_paths=[config_path], config_paths=[])

    assert restored_settings.dump() == settings.dump()
    assert restored_inputs.dump() == inputs.dump()


@pytest.mark.parametrize("saved_config", [False, True])
def test_explicit_overrides_take_precedence(tmp_path, saved_config):
    settings = get_cfg_defaults()
    settings.TRAIN.LR = 0.123
    if saved_config:
        input_path = write_training_config(tmp_path, settings, make_inputs())
    else:
        input_path = tmp_path / "pipeline.yaml"
        input_path.write_text(make_inputs().dump())
    config_path = tmp_path / "settings.yaml"
    config_path.write_text("TRAIN:\n  LR: 0.456\n")
    final_config_path = tmp_path / "final_settings.yaml"
    final_config_path.write_text("TRAIN:\n  LR: 0.789\n")
    input_override = tmp_path / "inputs.yaml"
    input_override.write_text("dataset:\n  test_areas: [another_area]\n")

    restored_settings, restored_inputs = load_config(
        "train",
        input_paths=[input_path, input_override],
        config_paths=[config_path, final_config_path],
    )

    assert restored_settings.TRAIN.LR == 0.789
    assert restored_inputs.dataset.test_areas == ["another_area"]
    assert restored_inputs.model.id == "vega"


def test_wrong_stage_is_rejected(tmp_path):
    config_path = write_training_config(tmp_path, get_cfg_defaults(), make_inputs())

    with pytest.raises(click.ClickException, match="Expected a test config"):
        load_config("test", input_paths=[config_path], config_paths=[])


def test_missing_input_is_rejected():
    with pytest.raises(click.UsageError, match="Provide a pipeline input"):
        load_config("test", input_paths=[], config_paths=[])


@pytest.mark.parametrize("contents", ["[]", "stage: test\nconfig: []\ninputs: {}"])
def test_malformed_input_is_rejected(tmp_path, contents):
    input_path = tmp_path / "invalid.yaml"
    input_path.write_text(contents)

    with pytest.raises(click.ClickException, match="mapping"):
        load_config("test", input_paths=[input_path], config_paths=[])


@pytest.mark.parametrize(
    "stage, module_name",
    [
        ("train", "seg_04_train"),
        ("test", "seg_05_test"),
        ("production", "seg_production"),
        ("postproc", "seg_post_processing"),
    ],
)
@pytest.mark.parametrize("override_model_id", [None, "chosen_model"])
def test_cli_accepts_saved_config(tmp_path, monkeypatch, stage, module_name, override_model_id):
    module = importlib.import_module(f"nrseabee.{module_name}")
    settings = get_cfg_defaults()
    settings.DPATH_WORK = str(tmp_path / "work")
    settings.DPATH_RESULTS = str(tmp_path / "results")
    settings.TRAIN.LR = 0.123
    settings.TEST.TTA = False
    inputs = make_inputs()
    config_path = saved_stage_config(stage, tmp_path, settings, inputs)
    model_path = tmp_path / "model.zip"
    training_directory = tmp_path / "training"
    training_directory.mkdir()
    training_config_path = write_training_config(training_directory, settings, inputs)
    save_model(model_path, {}, {}, settings, training_config_path)
    expected_model_id = override_model_id or inputs.model.id
    calls = []

    def check_inputs(stage_inputs, stage_settings):
        assert stage_settings.dump() == settings.dump()
        assert stage_inputs.model.id == expected_model_id
        assert stage_inputs.dataset.dump() == inputs.dataset.dump()
        calls.append(stage)

    def train_model(dpath_output, idict, cfg):
        check_inputs(idict, cfg)
        write_training_config(dpath_output, cfg, idict, areas={"train": [], "val": [], "test": []})
        return {}

    def predict_model(checkpoint_path, result_directory, stage_inputs, stage_settings):
        assert checkpoint_path == model_path
        check_inputs(stage_inputs, stage_settings)
        return CN({"images": {}, "classes": [], "codes": [],
                   "classifier_type": "flat", "class_definition_file": "classes.json"})

    def postprocess(result_directory, stage_inputs, stage_settings):
        check_inputs(stage_inputs, stage_settings)

    if stage == "train":
        monkeypatch.setattr(module, "model_exists", lambda *arguments: False)
        monkeypatch.setattr(module, "train_model", train_model)
    elif stage in ("test", "production"):
        monkeypatch.setattr(module.util_io, "import_model", lambda *arguments: model_path)
        monkeypatch.setattr(module, "test_model" if stage == "test" else "predict_raster", predict_model)
    else:
        monkeypatch.setattr(module, "convert2code_raster_mask_nodata", postprocess)

    output_path = tmp_path / "output.yaml"
    arguments = [str(config_path), "--output", str(output_path)]
    if override_model_id:
        arguments.extend(["--model-id", override_model_id])
    result = CliRunner().invoke(module.cli, arguments)

    assert result.exit_code == 0, result.output
    assert calls == [stage]
    result_root = Path(settings.DPATH_RESULTS if stage == "postproc" else settings.DPATH_WORK)
    saved_paths = list(result_root.rglob(f"{stage}_config.yaml"))
    assert len(saved_paths) == (1 if stage == "train" else 0)
    stage_output = yaml.safe_load(output_path.read_text())
    assert "results" not in stage_output


@pytest.mark.parametrize(
    "stage, module_name",
    [("test", "seg_05_test"), ("production", "seg_production")],
)
@pytest.mark.parametrize("explicit_model_path", [False, True])
def test_cli_model_path_is_saved_and_reused(tmp_path, monkeypatch, stage, module_name,
                                           explicit_model_path):
    module = importlib.import_module(f"nrseabee.{module_name}")
    settings = get_cfg_defaults()
    settings.DPATH_WORK = str(tmp_path / "work")
    settings.DPATH_RESULTS = str(tmp_path / "results")
    inputs = make_inputs()
    if explicit_model_path:
        inputs.model.path = str(tmp_path / "old_checkpoint.zip")
    inputs.model.classifier_type = "flat"
    config_path = saved_stage_config(stage, tmp_path, settings, inputs)
    training_settings, training_config_path = make_training_record(tmp_path)
    model_path = tmp_path / "chosen_checkpoint.zip"
    save_model(model_path, {}, {}, training_settings, training_config_path)
    output_path = tmp_path / "output.yaml"
    checkpoint_paths = []

    def predict_model(checkpoint_path, result_directory, stage_inputs, stage_settings):
        assert stage_inputs.model.path == str(model_path)
        assert stage_settings.dump() == settings.dump()
        checkpoint_paths.append(checkpoint_path)
        return CN({"images": {}, "classes": [], "codes": [],
                   "classifier_type": "flat", "class_definition_file": "classes.json"})

    model_lookup = Mock(return_value=Path(model_path.name))
    monkeypatch.setattr(module.util_io, "import_model", model_lookup)
    monkeypatch.setattr(module, "test_model" if stage == "test" else "predict_raster", predict_model)
    stage_datetime = Mock()
    stage_datetime.now.side_effect = [datetime(2026, 1, 1), datetime(2026, 1, 2)]
    monkeypatch.setattr(module, "datetime", stage_datetime)
    monkeypatch.chdir(tmp_path)
    runner = CliRunner()

    arguments = [str(config_path), "--output", str(output_path)]
    if explicit_model_path:
        arguments.extend(["--model-path", model_path.name])
    result = runner.invoke(module.cli, arguments)

    assert result.exit_code == 0, result.output
    assert model_lookup.call_count == (0 if explicit_model_path else 1)
    model_lookup.side_effect = AssertionError("Unexpected model lookup on rerun")
    settings_path = tmp_path / "settings.yaml"
    settings_path.write_text(settings.dump())
    result = runner.invoke(module.cli, [str(output_path), "--config", str(settings_path)])

    assert result.exit_code == 0, result.output
    assert checkpoint_paths == [model_path, model_path]
    assert not list(Path(settings.DPATH_WORK).rglob(f"{stage}_config.yaml"))
    output_inputs = yaml.safe_load(output_path.read_text())
    assert output_inputs["model"]["path"] == str(model_path)
