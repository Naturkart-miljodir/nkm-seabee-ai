# Image Normalization

Normalization puts each band on a scale defined by the training data.
For each pixel, the pipeline subtracts the band's mean and divides by its
standard deviation:

```text
normalized_pixel = (pixel - mean) / std
```

The calculation uses raw raster values. For example, a value of `5000`
with mean `4000` and standard deviation `1000` becomes `1`. There is no
separate division by `255`.

## Use statistics from EDA

Set the [train/val/test split](train_val_test_split.md) before running EDA.
EDA calculates aggregate statistics from training areas only and writes
them to `dataset.band_statistics.aggregate.bands`.

The default configuration tells training to use those statistics:

```yaml
DATASET:
  NORM_MEAN: global_band_statistics
  NORM_STD: global_band_statistics
```

Training saves the selected values as `norm_mean` and `norm_std` in the
model zip. Test and production use those saved values, so the model receives
the same scaling during training and inference.

## Supply explicit values

To use your own statistics, replace both configuration values with lists.
Each list must contain one value per band, in model band order.

To preserve raw pixel values, use a mean of `0` and a standard deviation
of `1` for every band. Empty lists are invalid.

If the training input lacks `band_statistics`, rerun EDA or supply explicit
values.
