# Segmentation Glossary

Use this reference for metrics, data formats, and class representations.
See [pipeline.md](pipeline.md) for commands and outputs.

## Metrics

Metrics exclude pixels whose target is `255`, the unannotated value. The
epoch accuracy and IoU metrics use pixel counts accumulated across batches.
Progress logs also show batch averages, which can differ from the final
epoch values.
Accuracy and IoU reports use percentages from 0 to 100.

| Term | Meaning |
|---|---|
| TP / FP / FN | True positive / false positive / false negative pixel counts |
| `pA` | Pixel accuracy: correct pixels / evaluated pixels |
| `mA` | Mean per-class recall. Recall is the fraction of a class's true pixels predicted correctly. Classes with no target pixels are skipped. |
| IoU | Intersection over union: `TP / (TP + FP + FN)` |
| `mIoU` / `mIU` | Sum of class IoUs divided by the number of classes with target pixels. Zero-union terms contribute zero. |
| `fIU` / `fwIoU` | Mean IoU weighted by target class frequency |
| AUROC | Area under the receiver operating characteristic curve. Validation averages classes with both positive and negative pixels. |
| CE | Cross-entropy loss |
| Dice loss | Loss based on overlap between predictions and targets |
| L1 region loss | Penalty on differences between predicted and target class proportions |

For a given class, a positive pixel belongs to that class and a negative
pixel belongs to another class. AUROC measures how well the model's scores
separate the two groups across decision thresholds.

Hierarchical validation during training reports L3 metrics. See
[placeholders.md](placeholders.md) for partial targets and
[hierarchical_classification.md](hierarchical_classification.md) for loss rules.

## Class representations

The same class has different identifiers in annotations, arrays, and model
outputs. Use the distinction below when comparing a raster value with a
class definition.

| Representation | Meaning |
|---|---|
| Class code | Domain identifier: `10` (L1), `1010` (L2), `101010` (L3) |
| Class index | Zero-based position in `dataset.codes`; stored in annotation memmaps |
| Per-level index | Position within one hierarchy level; returned by hierarchical inference |
| `class_hier_mat` | Binary matrix linking each class to itself and its descendants |
| `class_map` | Lookup table that maps a class index to the index of its parent at each level, or to itself at its own level. Levels without a target map to `255`. |
| Placeholder | Synthetic child added when a class has no child; see [placeholders.md](placeholders.md) |

For `codes = [10, 12, 1010, ...]`, code `1010` has full class index `2`
because it is the third entry. Within the L2 classes, it has index `0`
because it is the first L2 entry. Neither index is the class code itself.

Annotation memmaps use full class indices, with `255` for unannotated pixels.
Hierarchical prediction rasters use per-level indices. Postprocessing
converts prediction indices back to class codes.

## Data and inference

| Term | Meaning |
|---|---|
| MSI / HSI | Multispectral / hyperspectral imagery |
| EDA | Exploratory data analysis: class counts and band statistics |
| CRS | Coordinate reference system |
| Nodata | Invalid source-image value; distinct from annotation index `255` |
| Memmap | Array stored on disk and accessed through memory mapping |
| TTA | Test-time augmentation: combine predictions from transformed copies |
| Stride | Distance between adjacent tile starts; smaller stride means more overlap |
| PCFA | Principal component factor analysis; groups adjacent spectral bands |
| OOD | Out-of-distribution score check; see [ood.md](ood.md) |

Memmaps store images as `(channels, height, width)` in `float32` and annotations
as `(1, height, width)` in `uint8`. `read_memmap()` returns images as
`(height, width, channels)` and annotations as `(height, width)`.

See [band_order.md](band_order.md) for channel order,
[normalization.md](normalization.md) for scaling, and [test.md](test.md) for
runtime config, pipeline state, and saved model config.
