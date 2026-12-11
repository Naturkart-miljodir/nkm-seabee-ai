# Test Stage

The test stage loads a saved model, predicts the designated test areas, and
compares its predictions with their annotations. It writes prediction and
p-value rasters, classification reports, and confusion matrices.

Run it with the output YAML from training:

```bash
uv run nrseabee_seg_test -c config.yaml -o test.yaml train.yaml
```

Here, `config.yaml` supplies settings for this test run, `train.yaml`
identifies the dataset and model, and `test.yaml` records the test outputs.
Use the separate [production sequence](pipeline.md#predict-production-images)
to produce inputs for postprocessing.

## Select test settings

Three objects appear in `test_model()`. They describe different parts of
the run:

| Object | Source | Purpose |
|---|---|---|
| `cfg` | Defaults plus `-c` overrides | Runtime settings such as device, seeds, tiling, and output paths |
| `idict` | Input pipeline YAML | Dataset paths, test areas, model ID, and classifier type |
| `model_cfg` | `cfg.yml` inside the model zip | The configuration saved during training |

The test stage builds the network from `model_cfg.MODEL` before loading
the weights. This ensures that the architecture matches those weights.
For example, changing the decoder in the runtime config does not change
the saved model's decoder.

The model zip also contains metadata: classes, codes, normalization values,
band order, loss name, and OOD statistics. The test stage reads these values
from the zip so it can interpret the model's inputs and outputs correctly.

## Check the test data

Test memmaps must use the same band order as the saved model. If the orders
differ, rerun preprocessing with the order used to train the model.
Normalization uses the saved model's mean and standard deviation; it does
not compute new statistics from the test images.

For hierarchical models, the test stage evaluates each level with available
targets. See [confusion matrices by level](confusion_matrix_by_level.md) for
how those results are grouped, and [OOD scores](ood.md) for how to interpret
the p-value rasters.

Source: [seg_05_test.py](../src/nrseabee/seg_05_test.py).
