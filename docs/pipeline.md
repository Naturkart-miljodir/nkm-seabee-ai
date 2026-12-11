# Segmentation Pipeline

The pipeline turns annotated drone imagery into trained models and prediction
maps. Each stage reads a YAML file and writes an updated YAML file for the
next stage. These files carry paths and metadata; the images and model
weights are stored separately.

Before preprocessing, set the [band order](band_order.md) and
[train/val/test areas](train_val_test_split.md). The commands below use
`-c` for configuration overrides and `-o` for the output YAML.

## Train and test a model

Start with an input YAML that describes the datasets and model. Run the
stages in order, passing each output to the next command:

```bash
uv run nrseabee_seg_preproc -c config.yaml -o preproc.yaml input.yaml
uv run nrseabee_seg_EDA -c config.yaml -o eda.yaml preproc.yaml
uv run nrseabee_seg_train -c config.yaml -o train.yaml eda.yaml
uv run nrseabee_seg_test -c config.yaml -o test.yaml train.yaml
```

Stop this sequence after test. For postprocessing, run the separate
[production sequence](#predict-production-images) below. Pass `production.yaml`
to postprocessing. Test output lacks the source raster metadata and nodata mask
that postprocessing requires.

**Preprocessing** checks the source rasters, extracts subareas, and converts
annotation polygons to pixel labels. It selects and arranges the model's
bands, then writes image and annotation memmaps under `dataset/`.

**EDA** counts class pixels and calculates the training-area statistics used
for [normalization](normalization.md). It writes the statistics into its
output YAML and saves class summaries under `eda/`. These include
`eda_count.txt`, `eda_percent.txt`, `stacked_hist.png`, and `summary.csv`.
Despite its extension, `summary.csv` contains a Markdown table.

**Training** fits the model and validates it after each epoch. Each saved
model zip contains weights, loading files, and the training
[config](#repeat-training).
The [test stage](test.md) then loads a saved model, predicts the test areas,
and writes metrics, confusion matrices, and prediction rasters.

**Postprocessing** converts prediction indices to class codes, replaces
placeholder codes with their parents, and applies the source nodata mask.
It also creates color rasters and legends for viewing the results.

## Predict production images

For production, start with an input YAML that identifies the source images
and saved model. Run preprocessing, production inference, and postprocessing:

```bash
uv run nrseabee_seg_preproc -c config.yaml -o preproc.yaml input.yaml
uv run nrseabee_seg_production -c config.yaml -o production.yaml preproc.yaml
uv run nrseabee_seg_postproc -c config.yaml -o output.yaml production.yaml
```

Production predicts the rasters in tiles. The default
`DATASET.PRODUCTION_TILE_STRIDE_FRACTION` is `0.95`: each tile starts 95%
of a tile width or height after the previous one, giving about 5% overlap.

## Find and interpret the outputs

Test and production write results under
`{DPATH_WORK}/results/{model_id}/{timestamp}/`. Production names its rasters
`{stem}_pred.tif` and `{stem}_pvalue.tif`. The first contains predicted class
indices; the second contains the [OOD p-values](ood.md).

Postprocessed files go under `{DPATH_RESULTS}/{model_id}/{timestamp}/`:

| Output | Content |
|---|---|
| Prediction raster | Class codes stored as `uint32` |
| P-value raster | OOD p-values stored as `float32` |
| Color raster | Three RGB bands stored as `uint8` |
| Colorbar PNG | Class-color legend |

Hierarchical outputs have separate files for each level, with suffixes
`_lev1`, `_lev2`, and `_lev3`.

## Repeat training

Training writes `train_config.yaml` beside its results and includes it in
each model zip. This file holds the training settings, inputs, areas and code
version. Use it as input to repeat training:

```bash
uv run nrseabee_seg_train path/to/train_config.yaml --model-id another_model
```

The stage restores `config` as runtime settings and `inputs` as pipeline
inputs. Additional positional YAML files override inputs; `-c` files override
settings, in command-line order. `--model-id` overrides the saved model ID.
Test and production accept `--model-path FILE` to select a checkpoint. Both
save the absolute checkpoint path in `model.path` in their output handoff.
Architecture, classes, normalization and band order come from the checkpoint.

Referenced files must remain available and unchanged. Saved settings do not
guarantee identical results across code or environment changes. Use a new
model ID to preserve the saved model, or `--force` to overwrite it.

Each model zip contains:

| File | Content |
|---|---|
| `state_dict.pth` | Weights |
| `cfg.yml` | Model settings |
| `meta.yml` | Classes, band order, normalization, and OOD statistics |
| `train_config.yaml` | Training inputs, settings, and code version |

## Record a run

To record a run, set `DPATH_RUN` once in the shared config passed
with `-c` for both training and production:

```yaml
DPATH_RUN: /path/to/runs/survey/
```

Stages write `run.yaml` inside this directory. Relative directories resolve
against the YAML file that sets them. Each output YAML carries the absolute
directory, so later stages can update the same record without `-c`.
An explicit `DPATH_RUN` in a `-c` file overrides the carried value. The last
`-c` file that sets it wins. Omit `DPATH_RUN` to disable run records.

After success, a stage records its times, code version, runtime settings,
and input and output paths. Train adds its areas. Test and production add
checkpoint details. Test also adds `pA`, `mA`, `mIoU`, and `fIU`.
Production preprocessing uses the stage key `preproc_production`.

Reruns preserve replaced entries in numbered archives such as `run_01.yaml`.
A failed stage leaves the record unchanged. Rerunning an earlier stage does
not invalidate later entries; check that their outputs still match the run.

## Find the code

Segmentation stages are in `src/nrseabee/seg_*.py`, with defaults in
`seg_defaults.py`. Models, datasets, and losses are in the `model/`,
`dataset/`, and `loss/` subdirectories. CLI entry points are listed under
`[project.scripts]` in [pyproject.toml](../pyproject.toml).

Detection uses the same CLI pattern, with `det_*.py` modules,
`det_defaults.py`, and `nrseabee_det_*` commands.
