"""Record stage execution, code provenance and run history."""

from datetime import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import zipfile

import click
import yaml


def git_identity():
    """Commit and dirty flag of the running code; None outside a git checkout."""
    def run_git(*arguments):
        return subprocess.check_output(
            ["git", "-C", str(Path(__file__).parent), *arguments],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()

    try:
        return {
            "commit": run_git("rev-parse", "HEAD"),
            "dirty": bool(run_git("status", "--porcelain", "--untracked-files=no")),
        }
    except (subprocess.CalledProcessError, OSError):
        return {"commit": None, "dirty": None}


def sha256_file(path, chunk_size=1024 * 1024):
    digest = hashlib.sha256()
    with open(path, "rb") as binary_file:
        for chunk in iter(lambda: binary_file.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_training_config(fpath_model):
    """Read train_config.yaml from the checkpoint."""
    with zipfile.ZipFile(fpath_model) as archive:
        return yaml.safe_load(archive.read("train_config.yaml"))


def start_run_record(stage, settings, inputs, input_path, output_path):
    """Snapshot the settings and code before stage work; do not write yet."""
    if "DPATH_RUN" not in inputs:
        return None
    if stage == "preproc" and inputs.get("mode") == "production":
        stage = "preproc_production"
    identity = git_identity()
    if identity["dirty"]:
        click.echo("WARNING: running with uncommitted code changes.", err=True)
    entry = {
        "started_at": datetime.now().astimezone().isoformat(),
        "git": identity,
        "input": str(Path(input_path).resolve()),
        "output": str(Path(output_path).resolve()) if output_path is not None else None,
    }
    if stage in {"test", "production", "postproc"}:
        model_path = inputs.get("model", {}).get("path")
        if model_path is not None:
            entry["model"] = {"path": str(Path(model_path).resolve())}
            if stage != "postproc":
                entry["model"].update(
                    sha256=sha256_file(model_path),
                    git_commit=read_training_config(model_path)["git"]["commit"],
                )
    return {
        "path": Path(inputs.DPATH_RUN) / "run.yaml",
        "stage": stage,
        "config": yaml.safe_load(settings.dump()),
        "entry": entry,
    }


def finish_run_record(pending, *, results=None, areas=None):
    """Commit one successful stage under a lock, preserving replaced entries."""
    if pending is None:
        return
    entry = dict(pending["entry"])
    entry["finished_at"] = datetime.now().astimezone().isoformat()
    if results is not None:
        entry["results"] = str(Path(results).resolve())
    if areas is not None:
        entry["areas"] = areas
    if pending["stage"] == "test":
        with open(Path(results) / "scores.json") as scores_file:
            scores = json.load(scores_file)
        entry["scores"] = {name: scores[name] for name in ("pA", "mA", "mIoU", "fIU")}

    run_path = pending["path"]
    run_path.parent.mkdir(parents=True, exist_ok=True)
    with open(str(run_path) + ".lock", "a") as lock_file:
        fcntl.flock(lock_file, fcntl.LOCK_EX)
        record = yaml.safe_load(run_path.read_text()) if run_path.exists() else {}
        stages = record.setdefault("stages", {})
        configs = record.setdefault("configs", {})
        previous = stages.get(pending["stage"])
        archives = []
        for archive_path in run_path.parent.glob(f"{run_path.stem}_*{run_path.suffix}"):
            number = archive_path.stem.removeprefix(f"{run_path.stem}_")
            if number.isdigit():
                archives.append((int(number), archive_path))
        latest_number, latest_path = max(archives) if archives else (0, None)
        archived = yaml.safe_load(latest_path.read_text()) if latest_path else {}
        archived_entry = archived.get("stages", {}).get(pending["stage"], {})
        if previous and archived_entry.get("finished_at") != previous["finished_at"]:
            archive_path = run_path.with_name(
                f"{run_path.stem}_{latest_number + 1:02d}{run_path.suffix}"
            )
            shutil.copyfile(run_path, archive_path)

        config_name = next(
            (name for name, config in configs.items() if config == pending["config"]), None
        )
        if config_name is None:
            config_number = 1
            while f"c{config_number}" in configs:
                config_number += 1
            config_name = f"c{config_number}"
            configs[config_name] = pending["config"]
        entry["config_id"] = config_name
        stages[pending["stage"]] = entry
        for stage_name, stage_entry in stages.items():
            ordered_entry = {
                key: stage_entry[key]
                for key in (
                    "config_id", "input", "areas", "model", "output", "results", "scores",
                    "started_at", "finished_at", "git",
                )
                if key in stage_entry
            }
            stages[stage_name] = {**ordered_entry, **stage_entry}
        used_configs = {stage["config_id"] for stage in stages.values()}
        record["configs"] = {name: config for name, config in configs.items() if name in used_configs}
        temporary_path = None
        try:
            with tempfile.NamedTemporaryFile("w", dir=run_path.parent, delete=False) as temporary_file:
                temporary_path = Path(temporary_file.name)
                yaml.safe_dump(record, temporary_file, sort_keys=False)
            os.replace(temporary_path, run_path)
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)
