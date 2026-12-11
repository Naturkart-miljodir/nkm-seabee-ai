# Placeholder Codes

Some classes have no finer subdivisions in the annotation data. The model
still needs to represent them because its output channels are all at L3.
Preprocessing solves this by adding synthetic child classes, called
*placeholders*, until each branch reaches L3.

## When placeholders are added

The function `expand_codes_to_all_levels()` checks the collected annotation
codes. It adds a child ending in `99` only when a class has no child at the
next level.

| Existing class | Added codes |
|---|---|
| L1 `12`, with no L2 children | L2 `1299`, then L3 `129999` |
| L2 `1011`, with no L3 children | L3 `101199` |
| L2 `1010`, with real L3 children | None |

A partial label does not itself cause a placeholder to be added. If class
`1010` already has L3 children, a pixel labeled only as `1010` uses that
L2 target.

## What is stored and predicted

The class list in `preproc.yaml` includes the added placeholders. Annotation
memmaps, however, keep the index of each pixel's deepest available label.
Preprocessing does not replace a partial label with a placeholder.

The model has one output channel for every L3 code, including L3
placeholders. It obtains L2 and L1 probabilities by adding child probabilities.
This lets a coarse target train the model even when no finer label is known.

Consider two L2 classes:

- `1010` BROWN has real L3 children. Its L2 probability is their sum, so an
  L2 target trains the group without choosing one fine class.
- `1011` GREEN has only placeholder child `101199`. Its L2 probability
  equals that child's probability, so an L2 target trains the placeholder
  channel indirectly.

This is why a general conversion from L2 targets to L3 placeholders is not
possible: classes such as BROWN have no L3 placeholder.

## How training uses the targets

By default, `MODEL.USE_MULTI_TARG: false` applies cross-entropy (CE) at the
pixel's annotation level. Set it to `true` to also supervise its parents.
For example, an L3 label then contributes targets at L3, L2, and L1.
See [hierarchical_classification.md](hierarchical_classification.md) for the
loss equations.

The optional `MODEL.USE_L1_REGION_LOSS` term compares predicted and target
class proportions. It includes parent labels even when `USE_MULTI_TARG`
is false. However, the term runs at a level only when the batch contains
CE targets at that level.

## How validation and testing differ

During training, validation accuracy, IoU, and AUROC use L3 targets.
Pixels labeled only at L1 or L2 are excluded from those metrics. They can
still contribute to validation loss and [OOD statistics](ood.md).

The separate test stage evaluates each hierarchy level for which a target
is available. Before it builds reports, it replaces placeholder codes with
their parent codes. For the effect on matrix totals, see
[confusion_matrix_by_level.md](confusion_matrix_by_level.md).

Sources: [util_graph.py](../src/nrseabee/utils/util_graph.py),
[seg_pre_processing.py](../src/nrseabee/seg_pre_processing.py),
[yolo_type_loss.py](../src/nrseabee/loss/yolo_type_loss.py),
[seg_04_train.py](../src/nrseabee/seg_04_train.py).
