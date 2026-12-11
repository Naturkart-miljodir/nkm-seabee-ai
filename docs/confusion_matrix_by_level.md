# Confusion Matrices by Level

The [test stage](test.md) saves confusion matrices for each level of the class
hierarchy. Use them to see which classes the model confuses at a coarse,
intermediate, or fine level. Rows contain the true classes; columns contain
the predicted classes. Each cell contains the count for that combination.

Class codes describe a path through the hierarchy. For example, the fine
class `181110` belongs to intermediate class `1811`, which belongs to coarse
class `18`.

| Level | Example code | Output file |
|---|---|---|
| L1: coarse | `18` | `confusion_matrix_level_1.csv` |
| L2: intermediate | `1811` | `confusion_matrix_level_2.csv` |
| L3: fine | `181110` | `confusion_matrix_level_3.csv` |

These files are written automatically for hierarchical models. A level with
no eligible rows or columns is skipped.

## How classes are combined

The test stage first writes `confusion_matrix.csv`, which contains codes
from all three levels. It then groups those counts by the code prefix for
each requested level: two digits for L1, four for L2, and six for L3.

Suppose the true class is `181110` and the model predicts `181210`. These
are different fine classes and belong to different intermediate classes:
`1811` and `1812`. Both belong to coarse class `18`. The comparison therefore
counts as an error at L3 and L2, but as a correct prediction at L1.

When several cells reduce to the same pair of parent codes, their counts
are added together.

## Why totals differ between levels

A comparison is included only when both codes identify a class at the
requested level or deeper. A coarse code cannot supply a finer class.

For example, suppose 115 comparisons have true code `181110` and predicted
code `13`. All 115 contribute to the L1 cell for true class `18` and
predicted class `13`. They are excluded from L2 and L3 because the prediction
does not identify a class at either level.

Such pairs can occur when the test stage replaces a
[placeholder prediction](placeholders.md) with its parent code. For example,
placeholder `139999` becomes `13` before the matrices are built.

Check each matrix's total before comparing results across levels. Finer
matrices can exclude some coarse predictions. Also, the source matrix records
evaluations at several levels, so its counts can include the same pixel
more than once.

## Use an existing CSV

To produce a level matrix without rerunning inference, load the original
CSV and call `aggregate_to_level()`. Convert the row and column codes to
strings so the function can group them by prefix. This example writes L2:

```python
import pandas as pd
from nrseabee.utils.util_metrics import aggregate_to_level

confusion = pd.read_csv("confusion_matrix.csv", index_col=0)
confusion.index = confusion.index.astype(str)
confusion.columns = confusion.columns.astype(str)
aggregate_to_level(confusion, "level_2").to_csv("confusion_matrix_level_2.csv")
```

Source: [util_metrics.py](../src/nrseabee/utils/util_metrics.py).
