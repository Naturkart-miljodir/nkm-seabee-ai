# Hierarchical Classification

The class hierarchy describes each pixel at up to three levels: coarse
(L1), intermediate (L2), and fine (L3). A fine class belongs to one parent at
each coarser level. For example, code `181110` belongs to `1811`, which
belongs to `18`.

Codes normally have two, four, and six digits. The code selects levels using
the ranges `<1000`, `1000–99999`, and `≥100000`.

## From annotations to probabilities

An annotation can stop at any level. Preprocessing stores the deepest
available label for each pixel. A pixel labeled only at L2 therefore keeps
its L2 target; it does not need an invented L3 label.

The network produces raw scores, called logits, for L3 classes. Softmax
converts these scores to probabilities. The model then adds the probabilities
of child classes to obtain their parent's probability. This sum is called
*marginalization*.

For example, if an L2 class has two L3 children with probabilities `0.2` and
`0.3`, its probability is `0.5`. Classes without children need
[placeholder codes](placeholders.md) so they can also receive probability
from an L3 output.

## How the loss uses partial labels

`YoloMarginalTypeLoss` uses cross-entropy (CE) to penalize low probability
for the correct class. `MODEL.USE_MULTI_TARG` controls which levels receive
that penalty:

| Setting | Supervision for an L3 annotation |
|---|---|
| `false` (default) | L3 only |
| `true` | L3 and its L2 and L1 parents |

The same rule applies to partial labels. An L2 annotation supervises L2 only
by default, or L2 and L1 when multi-target supervision is enabled.

With multi-target supervision, an L3 target contributes three CE terms:

```text
loss = CE_L1 + CE_L2 + CE_L3
```

Each CE term averages `-log(target_probability)` over valid targets at that
level. A level with no targets contributes zero. The loss adds the three
level means without level weights.

Even with multi-target supervision disabled, an L2 target trains the L3
outputs: increasing the sum of its children's probabilities reduces its loss.

`MODEL.USE_L1_REGION_LOSS` (default `true`) adds a penalty when predicted
class proportions differ from the target proportions. Its target and batch
rules are described in [placeholders.md](placeholders.md).

Sources: [yolo_type_loss.py](../src/nrseabee/loss/yolo_type_loss.py),
[util_graph.py](../src/nrseabee/utils/util_graph.py).
