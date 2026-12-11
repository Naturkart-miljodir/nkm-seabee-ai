# AGENTS.md

SeaBee segments and detects objects in drone images of the Norwegian coast.
Each pipeline stage reads a YAML file and writes one for the next stage. See
[docs/pipeline.md](docs/pipeline.md).

## Setup and commands

- Install dependencies with `uv sync`.
- Run Python tools with `uv run ...`.
- Install THOR dependencies with `uv sync --extra thor` when needed.

## Imports

- Use absolute `nrseabee` imports for code in `src/nrseabee`.
- Use the installed package. Do not add import-path workarounds such as
  `sys.path` changes or pytest `pythonpath` settings.
- Run package CLIs through their entry points in `pyproject.toml`.

## Tests

- Run relevant tests with `uv run pytest <test paths>`.
- Mark tests that need external data with `external_data`. Pytest excludes
  them by default.

## Code comments

- Explain non-obvious behavior. Keep comments concise.
- Put change history in commit messages or PR descriptions.

## Pipeline constraints

- Pipeline order: preproc → EDA → train → test; then production preproc →
  production → postproc. Postproc requires `production.yaml`, never `test.yaml`:
  test memmaps lack the source raster metadata and nodata mask it needs.
  See [run_all.sh](run_all.sh) for the stage inputs and outputs.
- Each dataset and production image must declare `band_order`. The model
  band order comes from `MODEL.BAND_ORDER`, never from the data. See
  [docs/band_order.md](docs/band_order.md).
- THOR defaults to `USE_FLEX_ATTENTION=1` in
  `src/nrseabee/model/model_thor.py`.
- Set `test_areas` and `val_areas` before preproc. EDA uses train areas only
  for normalization stats. See
  [docs/train_val_test_split.md](docs/train_val_test_split.md).
- Match GeoPackage layer names by substring: `subareas` matches
  `survey_subareas`.
- Store image memmaps as `(channels, height, width)`. `read_memmap` returns
  `(height, width, channels)` for multiband images.
- Class index `255` is unannotated (`ignore_index`).
- Keep `[project.scripts]` in `pyproject.toml` aligned with the CLIs in
  `src/nrseabee`.

## Reference docs

- [docs/pipeline.md](docs/pipeline.md): stages, outputs, and run records.
- [docs/hierarchical_classification.md](docs/hierarchical_classification.md):
  class hierarchy and hierarchical loss functions.
- [docs/band_order.md](docs/band_order.md): dataset and model band order.
- [docs/normalization.md](docs/normalization.md): per-band mean/std.
- [docs/ood.md](docs/ood.md): OOD score statistics.
- [docs/placeholders.md](docs/placeholders.md): placeholder codes for
  classes without children.
- [docs/confusion_matrix_by_level.md](docs/confusion_matrix_by_level.md):
  confusion matrices per hierarchy level.
- [docs/train_val_test_split.md](docs/train_val_test_split.md): split rules.
- [docs/test.md](docs/test.md): test stage and its three config objects.
- [docs/segmentation_glossary.md](docs/segmentation_glossary.md):
  abbreviations, metrics, and class representations.
