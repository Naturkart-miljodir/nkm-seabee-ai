"""Load stage configs and save reusable training configs."""

from datetime import datetime
from pathlib import Path

import click
import yaml
from yacs.config import CfgNode as CN

from nrseabee.run_record import git_identity
from nrseabee.seg_defaults import get_cfg_defaults


def load_config(stage, *, input_paths, config_paths):
    """Load pipeline inputs or a stage config; explicit overrides take precedence."""
    if not input_paths:
        raise click.UsageError("Provide a pipeline input YAML or a stage config YAML.")

    runtime_config = get_cfg_defaults()
    with open(input_paths[0]) as input_file:
        inputs = yaml.safe_load(input_file)
    if not isinstance(inputs, dict):
        raise click.ClickException("Stage input must be a YAML mapping.")

    if "stage" in inputs and "config" in inputs and "inputs" in inputs:
        if inputs["stage"] != stage:
            raise click.ClickException(
                f"Expected a {stage} config, got {inputs['stage']!r}."
            )
        if not isinstance(inputs["config"], dict) or not isinstance(inputs["inputs"], dict):
            raise click.ClickException("Stage config requires config and inputs mappings.")
        runtime_config = CN(inputs["config"])
        inputs = inputs["inputs"]

    def resolve_run_directory(contents, source_path):
        if "DPATH_RUN" in contents:
            run_directory = Path(contents["DPATH_RUN"]).expanduser()
            contents["DPATH_RUN"] = str(
                (Path(source_path).resolve().parent / run_directory).resolve()
            )

    resolve_run_directory(inputs, input_paths[0])
    stage_inputs = CN(inputs)
    configured_run_directory = None
    for config_path in config_paths:
        with open(config_path) as config_file:
            overrides = CN.load_cfg(config_file)
        if "DPATH_RUN" in overrides:
            resolve_run_directory(overrides, config_path)
            configured_run_directory = overrides.pop("DPATH_RUN")
        runtime_config.merge_from_other_cfg(overrides)
    for input_path in input_paths[1:]:
        with open(input_path) as input_file:
            overrides = yaml.safe_load(input_file)
        if not isinstance(overrides, dict):
            raise click.ClickException("Stage input must be a YAML mapping.")
        resolve_run_directory(overrides, input_path)
        if "DPATH_RUN" in overrides:
            stage_inputs.DPATH_RUN = overrides["DPATH_RUN"]
        stage_inputs.merge_from_other_cfg(CN(overrides))
    if configured_run_directory is not None:
        stage_inputs.DPATH_RUN = configured_run_directory
    return runtime_config, stage_inputs


def write_training_config(output_directory, settings, inputs, areas=None):
    """Write the reusable training config included in checkpoints."""
    record = {
        "stage": "train",
        "started_at": datetime.now().astimezone().isoformat(),
        "git": git_identity(),
        "config": yaml.safe_load(settings.dump()),
        "inputs": yaml.safe_load(inputs.dump()),
    }
    if areas is not None:
        record["areas"] = areas
    config_path = Path(output_directory) / "train_config.yaml"
    with open(config_path, "w") as config_file:
        yaml.safe_dump(record, config_file, sort_keys=False)
    print(f"Stage config: {config_path}")
    return config_path
