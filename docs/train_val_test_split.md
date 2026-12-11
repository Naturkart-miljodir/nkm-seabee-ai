# Train/Val/Test Split

The split assigns subareas to training, validation, or testing. Set
`test_areas` and `val_areas` under each `datasets.<name>` entry in the
input train YAML. All remaining subareas are used for training.

For example, if a dataset has subareas 1, 2, and 3, these fields assign
area 2 to validation and area 3 to testing. Area 1 remains in training:

```yaml
test_areas: [3]
val_areas: [2]
```

## Set the split before preprocessing

Preprocessing writes all valid subarea memmaps, regardless of their split.
It also converts the numeric IDs to full names, such as
`survey_area_1`, and saves the split in `preproc.yaml`.

EDA reads those lists to calculate normalization statistics from training
areas only. If the split is set too late, test or validation data can enter
those statistics and influence training.

## Change the split

You can reuse the memmaps when only the split changes. Edit `test_areas`
and `val_areas` in `preproc.yaml`, using full subarea names. Then rerun EDA
before training so the statistics reflect the new training areas.
