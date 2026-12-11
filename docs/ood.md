# Out-of-Distribution Scores

The p-value raster shows how unusual a prediction's model score is compared
with saved scores for that class. A low value means the score is far from
the class mean. Use it to locate predictions that need inspection; it does
not give the probability that a prediction is correct.

## Where the reference scores come from

During training and validation, the pipeline collects scores for each
ground-truth class. In a hierarchical model, a target also contributes to
its parent classes. For example, an L3 annotation can supply score
statistics at L3, L2, and L1.

The score depends on the model and hierarchy level:

| Model or level | Score |
|---|---|
| Flat model or hierarchical L3 | The raw model output, called a logit |
| Hierarchical L2 or L1 | The log of the sum of exponentiated child scores |

These are the values used for OOD statistics. Class probabilities are
computed separately by applying softmax and adding child probabilities.

For each class, the pipeline accumulates the sum, squared sum, and count of
scores. It uses these totals to calculate the mean and standard deviation:

```text
mean = sum / count
std = sqrt(max(0, sum_square / count - mean²))
```

Train and validation statistics are computed separately. Each model zip
stores the selected values as `mean_scr` and `std_scr`. Validation values
take priority when the class has validation pixels and both values are
finite. Otherwise, the pipeline uses training values. Classes absent from
both sets retain zeros.

## How to read the p-value

At inference, the true class is unknown. Test and production therefore
compare each pixel's score with the saved statistics for its **predicted
class**. Hierarchical models do this separately at each level.

```text
standard_score = (score - mean_scr) / std_scr
p_value = 2 * scipy.stats.norm.sf(abs(standard_score))
```

The standard score measures distance from the class mean in standard
deviations. The formula uses both tails of a normal distribution, so scores
far above or far below the mean produce small p-values.

## Current limitations

Inference treats a zero mean as missing statistics and substitutes a standard
score of `4`. A valid class mean of zero therefore receives the same treatment.
The calculation also has no guard against division by a zero standard
deviation.

The saved metadata does not identify whether a class's statistics came from
validation, training, or no data. These cases matter when interpreting a
low p-value.

Sources: [OodScoreAccumulator](../src/nrseabee/utils/util_metrics.py),
[training](../src/nrseabee/seg_04_train.py),
[inference](../src/nrseabee/utils/util_seg.py).
