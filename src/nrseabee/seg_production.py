# %% LIB
from datetime import datetime
from pathlib import Path

import click
import numpy as np
from tqdm import tqdm
import rasterio
from rasterio.windows import Window
import torch
from yacs.config import CfgNode as CN

from nrseabee.seg_probabilities_export import open_probabilities_export, write_probabilities_tile
from nrseabee.seg_defaults import MODEL_SELECTION_METRICS
from rasterio.enums import Resampling

from nrseabee.utils.util_seg import (
    build_criterion,
    compute_sliding_windows,
    get_level_indices,
    predict_one_img_merge_mode,
    predict_one_img_merge_mode_hier,
    rewrite_as_cog,
)

from nrseabee.utils.util_graph import (
    create_class_hierarchy_matrix,
)
from nrseabee.utils import util_io
from nrseabee.seg_band_order import reorder_to_model_band_order
from nrseabee.utils.util_seg import load_seg_model
from nrseabee.config import load_config
from nrseabee.run_record import finish_run_record, start_run_record
import torchvision.transforms as T


# %% FUNC
def iter_get_tiled_img(*, fpath_img, dataset_band_order, model_band_order, window):
    '''
    window: (col_off, row_off, width, height)
    '''
    with rasterio.open(fpath_img) as f:
        img_tile = f.read(window=Window(*window))
        img_tile = reorder_to_model_band_order(
            img=img_tile,
            dataset_band_order=dataset_band_order,
            model_band_order=model_band_order,
        )
        img_tile = np.moveaxis(img_tile, 0, -1)
        mask_tile = f.read_masks(1, window=Window(*window))
    yield img_tile, mask_tile



# %% MAIN
def predict_raster(dpath_model, dpath_result, idict, cfg):
    print(f"Predictions to be saved in {str(dpath_result)}", flush=True)
    datasetinfo = idict.dataset

    root = Path(datasetinfo.get("root", ""))
    pairs_img = []
    for img_id, image_cfg in idict.dataset.images.items():
        dataset_band_order = list(image_cfg["band_order"])
        fpath_img = Path(image_cfg["image_path"])
        if root and not fpath_img.is_absolute():
            fpath_img = root / fpath_img
        pairs_img.append((img_id, fpath_img, dataset_band_order))

    device = torch.device(cfg.TEST.DEVICE)

    # MODEL
    state_dict, meta, model_cfg = util_io.load_model(dpath_model)
    model_band_order = meta["band_order"]
    n_bands = len(model_band_order)

    # Get normalization from model metadata (required)
    norm_mean = meta["norm_mean"]
    norm_std = meta["norm_std"]
    normalize = T.Normalize(mean=tuple(norm_mean), std=tuple(norm_std))
    print(f"Using normalization from model: mean={norm_mean}, std={norm_std}", flush=True)

    classes = meta["classes"]
    codes = meta["codes"]

    if meta["classifier_type"] == "hierarchical":
        indices_levels = get_level_indices(codes)
        n_levels = len(indices_levels)
        n_classes = len(classes)
        n_classes_highest_level = len(indices_levels[-1])

        class_hier_mat = create_class_hierarchy_matrix(codes)

    else:  # flat
        n_classes = len(meta["classes"])
        n_classes_highest_level = n_classes
        n_levels = 1
        class_hier_mat = None
        indices_levels = None

    model = load_seg_model(
        in_channels=n_bands,
        n_classes=n_classes_highest_level,
        model_cfg=model_cfg.MODEL,
    )

    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    odict = CN()
    odict.images = CN()
    odict.classes =  meta["classes"]
    odict.codes = [int(code) for code in meta["codes"]] #  meta["codes"]
    odict.classifier_type = meta["classifier_type"]
    odict.class_definition_file = meta["class_definition_file"]

    

    # Build loss function
    loss_name = meta["loss_function"]
    criterion = build_criterion(loss_name,
                                class_hier_mat,
                                codes,
                                cfg,
                                device)

    for img_id, fpath_img, dataset_band_order in pairs_img:
        win_size = cfg.DATASET.WIN_SIZE
        
        with rasterio.open(fpath_img) as f:
            raster_h = f.meta["height"]
            raster_w = f.meta["width"]
            min_hw = min(raster_h, raster_w)
            profile = f.profile

        if min_hw < min(win_size):
            win_size = (min_hw, min_hw)
        stride = int(min(win_size) * cfg.DATASET.PRODUCTION_TILE_STRIDE_FRACTION)

        hws_all = compute_sliding_windows((raster_h, raster_w), stride=stride, wsize=win_size)
        print(f"working on: {fpath_img.name} --> {len(hws_all)} tiles", flush=True)

        # Pre-allocate numpy arrays ("buffers") once and reuse across all tiles.
        # predict_one_img_merge_mode_hier zeros them at the start of each call.
        # Without this, ~5 GB of arrays are allocated and freed per tile via
        # mmap/munmap, which triggers millions of page faults per iteration.
        if meta["classifier_type"] == "hierarchical":
            n_classes_list = [len(indices) for indices in indices_levels]
            buffers = (
                [np.zeros((win_size[0], win_size[1], n_classes_list[i]), dtype=np.float32) for i in range(3)],  # pred_classes
                [np.zeros((win_size[0], win_size[1], n_classes_list[i]), dtype=np.float32) for i in range(3)],  # ood_classes
                [np.zeros((win_size[0], win_size[1]), dtype=np.float64) for _ in range(3)],                     # nof_predictions
            )
        else:
            buffers = None

        profile_pred = {
            'driver': 'GTiff',
            'crs': profile["crs"],
            'transform': profile["transform"],
            'dtype': rasterio.uint8,
            'count': n_levels,
            'height': raster_h,
            'width': raster_w,
            'compress': 'none',
            'nodata': 255,
            }
        profile_pvalue = {
            'driver': 'GTiff',
            'crs': profile["crs"],
            'transform': profile["transform"],
            'dtype': rasterio.float32,
            'count': n_levels,
            'height': raster_h,
            'width': raster_w,
            'compress': 'none',
            'nodata': 255,
            }
        # Let GDAL select BigTIFF based on the estimated output size.
        big_tiff_flag = "IF_SAFER"

        fpath_save_certainty = dpath_result / (fpath_img.stem + "_pvalue.tif")
        fpath_save_pred = dpath_result / (fpath_img.stem + "_pred.tif")
        # Boundary width = half the overlap so output tiles don't overlap.
        # Each tile writes only its center crop; the model still sees the
        # full overlapping input for edge context.
        boundary_width = int((min(win_size) - stride) // 2)

        tile_options = dict(blockxsize=256, blockysize=256, tiled=True, BIGTIFF=big_tiff_flag)
        image_info = datasetinfo.images[img_id]
        with (
            open_probabilities_export(cfg, meta, image_info, dpath_result, profile_pred) as softmax_dataset,
            rasterio.open(fpath_save_pred, "w", **profile_pred, **tile_options) as dst_pred,
            rasterio.open(fpath_save_certainty, "w", **profile_pvalue, **tile_options) as dst_pvalue,
        ):
            for i, hw in enumerate(tqdm(hws_all, desc=fpath_img.name)):
                window = (hw[1], hw[0], win_size[1], win_size[0])
                for img, mask in iter_get_tiled_img(
                    fpath_img=fpath_img,
                    dataset_band_order=dataset_band_order,
                    model_band_order=model_band_order,
                    window=window,
                ):

                    # Add 0 to the mask boundary corresponding to the stride to avoid tiling effects
                    mask[:boundary_width, :] = 0
                    mask[-boundary_width:, :] = 0
                    mask[:, :boundary_width] = 0
                    mask[:, -boundary_width:] = 0
                    
                    if mask.any():
                        img_tensor = torch.from_numpy(np.float32(img).transpose((2, 0, 1)))
                        img_tensor = normalize(img_tensor)
                        img = img_tensor.permute(1, 2, 0).numpy()

                        if meta["classifier_type"] == "hierarchical":
                            preds, p_values = predict_one_img_merge_mode_hier(
                                model, img, cfg.TEST, meta, indices_levels, criterion, device, tta=cfg.TEST.TTA,
                                buffers=buffers)
                            preds = np.stack(preds, axis=0)
                            p_values = np.stack(p_values, axis=0)
                        else: # flat
                            pred, p_value = predict_one_img_merge_mode(
                                model, img, cfg.TEST, meta, device, tta=cfg.TEST.TTA)
                            preds = np.expand_dims(pred, 0)
                            p_values = np.expand_dims(p_value, 0)

                        # Set prediction to nodata where mask is 0
                        preds[:, mask == 0] = 255
                        p_values[:, mask == 0] = 255

                        # Write only the center crop (no read-modify-write needed)
                        bw = boundary_width
                        crop_h = win_size[0] - 2 * bw
                        crop_w = win_size[1] - 2 * bw
                        out_window = Window(hw[1] + bw, hw[0] + bw, crop_w, crop_h)
                        dst_pred.write(preds[:, bw:-bw, bw:-bw].astype(np.uint8), window=out_window)
                        dst_pvalue.write(p_values[:, bw:-bw, bw:-bw].astype(np.float32), window=out_window)
                        if softmax_dataset is not None:
                            crop = slice(boundary_width, -boundary_width)
                            write_probabilities_tile(softmax_dataset, out_window, buffers, mask, (crop, crop))



        # Recompress as LZW COG with overviews
        rewrite_as_cog(fpath_save_pred, Resampling.nearest)
        rewrite_as_cog(fpath_save_certainty, Resampling.average)

        print(f"saved: {fpath_save_pred}", flush=True)
        print(f"saved: {fpath_save_certainty}", flush=True)

        odict.images[img_id] = datasetinfo.images[img_id]
        odict.images[img_id].prediction_path = str(fpath_save_pred)
        odict.images[img_id].certainty_path = str(fpath_save_certainty)

    return odict

@click.command()
@click.argument("input", nargs=-1)
@click.option("--output", "-o", default=None,
              help="Filename to write output config")
@click.option("--config", "-c", default=None, multiple=True,
              type=click.Path(dir_okay=False))
@click.option("--model-id", "-m", help="Unique name for output model")
@click.option("--model-path", default=None, type=click.Path(exists=True, dir_okay=False),
              help="Checkpoint zip to use instead of the one found by model id")
def cli(input, output, config, model_id, model_path):
    cfg, idict = load_config("production", input_paths=input, config_paths=config)

    if model_id is None:
        model_id = idict.get("model", CN()).get("id")
    assert model_id is not None, "'model_id' is required"
    idict.setdefault("model", CN()).id = model_id
    if model_path is not None:
        idict.model.path = str(Path(model_path).resolve())

    ts = datetime.now().strftime("%Y-%m-%d-%H%M%S")
    metric = cfg.TEST.MODEL_SELECTION_METRIC
    allowed_metrics = MODEL_SELECTION_METRICS
    if metric not in allowed_metrics:
        raise click.ClickException(
            f"TEST.MODEL_SELECTION_METRIC must be one of {allowed_metrics}, got '{metric}'")
    dpath_model = util_io.resolve_model_path(idict.model, metric, cfg).resolve()
    idict.model.path = str(dpath_model)
    dpath_result = Path(cfg.DPATH_WORK) / "results" / model_id / ts
    dpath_result.mkdir(parents=True, exist_ok=False)
    network = idict.get("model", CN()).get("network", cfg.MODEL.NAME)
    idict.setdefault("model", CN()).network = network
    run_record = start_run_record("production", cfg, idict, input[0], output)

    odict = predict_raster(dpath_model, dpath_result, idict, cfg)
    idict.dataset.images = odict.images
    idict.dataset.classes = odict.classes
    idict.dataset.codes = odict.codes
    idict.model.classifier_type = odict.classifier_type
    idict.class_definition_file = odict.class_definition_file

    if output is not None:
        with open(output, "w") as fid:
            fid.write(idict.dump())

    finish_run_record(run_record, results=dpath_result)


if __name__ == "__main__":
    cli()
