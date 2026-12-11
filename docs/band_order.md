# Band Order

Band order tells the pipeline which measurement each image channel contains.
The source raster and the model can use different orders, so the configuration
describes both.

## Describe the source raster

Set `band_order` for each training dataset and each production image. List
the bands in the order they appear in the raster, using unique Terratorch
names. For a five-band MSI raster stored as near-infrared, red edge, red,
green, and blue, use:

```yaml
band_order: [NIR_BROAD, RED_EDGE_1, RED, GREEN, BLUE]
```
This setting describes the data as it is stored. The pipeline uses the names
to find the channels that the model needs.

## Select the model's bands

`MODEL.BAND_ORDER` defines the channels the model receives, in order. Set it
independently of the source raster. Each source must contain every required
band; extra bands are dropped.

For example, the default MSI model expects red first and near-infrared last.
The raster above already contains all five bands, so preprocessing only
needs to rearrange them.

Use matching band order and checkpoint settings:

| Run | `MODEL.BAND_ORDER` | `MODEL.LOAD_CHECKPOINT` |
|---|---|---|
| Default MSI UNet | `[RED, GREEN, BLUE, RED_EDGE_1, NIR_BROAD]` | `segmentation/MSI_UNET` |
| RGB UNet | `[RED, GREEN, BLUE]` | `segmentation/RGB_UNET` |

Other checkpoint choices are `imagenet` for ImageNet initialization, `none`
for random initialization, and `thor` for THOR.

ImageNet weights are assigned by channel position. For five input channels,
the initial kernels come from `[RED, GREEN, BLUE, BLUE, BLUE]`, regardless
of the configured band names. Training prints this mapping.

## Where reordering happens

Preprocessing rearranges the extracted subareas before writing their memmaps.
EDA, training, and testing then read those bands in the stored order.
If optional PCFA band merging is enabled, the resulting bands receive names
such as `MERGED_BAND_1`.

Training saves the resulting band order in the model zip. Test memmaps must
match that saved order. If they differ, rerun preprocessing with the order
used to train the model.

Production reads source rasters directly and rearranges each tile to the
saved model order. The source must contain all required bands. Retrain
inference models that lack band-order metadata.

Source: [seg_band_order.py](../src/nrseabee/seg_band_order.py).
