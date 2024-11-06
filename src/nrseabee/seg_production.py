# %% LIB
from datetime import datetime
from pathlib import Path

import click
import numpy as np
import rasterio
from rasterio.windows import Window
from PIL import Image
import torch
from yacs.config import CfgNode as CN

from nrseabee.seg_defaults import get_cfg_defaults
from nrseabee.utils.util_seg import compute_sliding_windows, predict_one_img_merge_mode
from nrseabee.utils import util_io

import scipy.signal as signal

# %% FUNC
def iter_get_tiled_img(fpath_img, bands, window):
    '''
    window: (col_off, row_off, width, height)
    '''
    with rasterio.open(fpath_img) as f:
        img_tile = np.dstack([f.read(b, window=Window(*window)) for b in bands])
        mask_tile = f.read_masks(1, window=Window(*window))
    yield img_tile, mask_tile


def load_model(in_channels, n_classes, model_name, backbone="resnet50", pretrained_local=True):
    if model_name == "unet":
        from nrseabee.model.model_UNET import ResUNET
        model = ResUNET(in_channels=in_channels, n_classes=n_classes, pretrained_local=pretrained_local, backbone=backbone)
    elif model_name == "deeplab":
        from nrseabee.model.model_DeepLabV3Plus import DeepLabV3Plus
        model = DeepLabV3Plus(in_channels=in_channels, n_classes=n_classes, planes_aspp=128, planes_final=128, pretrained_local=pretrained_local)
    elif model_name == "ddcm":
        from nrseabee.model.model_DDCM import DDCM_R50_Seabee
        model = DDCM_R50_Seabee(in_channels=in_channels, n_classes=n_classes, pretrained_local=pretrained_local, backbone=backbone)
    else:
        raise ValueError(f"{model_name} is not supported")
    return model


# %% MAIN
def predict_raster(dpath_model, dpath_result, idict, cfg):
    print(f"Predictions to be saved in {str(dpath_result)}")
    datasetinfo = idict.dataset

    pairs_img = [(img_id, Path(k["image_path"]) )for img_id, k in idict.dataset.images.items()]

    with rasterio.open(pairs_img[0][1]) as f:
        n_bands = f.count

    if n_bands == 3:
        cfg.TRAIN.PRE_NORM = True
        mean = cfg.DATASET.MEAN
        std = cfg.DATASET.STD
    else:
        cfg.TRAIN.PRE_NORM = False

    if n_bands == 5:
        bands = [3, 4, 5, 2, 1]
    else:
        bands = [i for i in range(1, n_bands+1)]

    device = torch.device(cfg.TEST.DEVICE)

    # %% MODEL
    state_dict, meta, model_cfg = util_io.load_model(dpath_model)
    model = load_model(
        in_channels=n_bands,
        n_classes=len(meta["classes"]),
        model_name=idict.model.network,
        backbone=model_cfg.MODEL.BACKBONE,
        pretrained_local=model_cfg.MODEL.PRETRAINED
    )

    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    odict = CN()
    odict.images = CN()
    odict.classes = meta["classes"]
    odict.codes = meta["codes"]
    win_size = cfg.DATASET.WIN_SIZE
    for img_id, fpath_img in pairs_img:
        with rasterio.open(fpath_img) as f:
            raster_h = f.meta["height"]
            raster_w = f.meta["width"]
            min_hw = min(raster_h, raster_w)
            profile = f.profile

        if min_hw < min(win_size):
            win_size = (min_hw, min_hw)
        stride = int(min(win_size)*0.95)

        hws_all = compute_sliding_windows((raster_h, raster_w), stride=stride, wsize=win_size)
        print(f"working on: {fpath_img.name} --> {len(hws_all)} tiles")

        profile_pred = {
            'driver': 'GTiff',
            'crs': profile["crs"],
            'transform': profile["transform"],
            'dtype': rasterio.uint8,
            'count': 1,
            'height': raster_h,
            'width': raster_w,
            'compress': 'lzw',
            'nodata': 255,
            }
        profile_pvalue = {
            'driver': 'GTiff',
            'crs': profile["crs"],
            'transform': profile["transform"],
            'dtype': rasterio.float32,
            'count': 1,
            'height': raster_h,
            'width': raster_w,
            'compress': 'lzw', 
            'nodata': 255,
            }
        big_tiff_flag = "NO"
        if raster_h * raster_w > 4e8:
            big_tiff_flag = "YES"

        fpath_save_certainty = dpath_result / (fpath_img.stem + "_pvalue.tif")
        fpath_save_pred = dpath_result / (fpath_img.stem + "_pred.tif")
        with (rasterio.open(fpath_save_pred, "w", **profile_pred, 
                            blockxsize=256, blockysize=256, tiled=True, BIGTIFF=big_tiff_flag) as dst_pred,
              rasterio.open(fpath_save_certainty, "w", **profile_pvalue, 
                            blockxsize=256, blockysize=256, tiled=True, BIGTIFF=big_tiff_flag) as dst_pvalue):
            for i, hw in enumerate(hws_all):
                window = (hw[1], hw[0], win_size[1], win_size[0])
                for img, mask in iter_get_tiled_img(fpath_img, bands, window=window):
                    p_value_save = np.zeros((1, win_size[0], win_size[1])).astype(np.float32)
                    pred_save = np.zeros((1, win_size[0], win_size[1])).astype(np.uint8)
                    if mask.any():
                        
                        if cfg.TRAIN.PRE_NORM:
                            img = (np.float32(img) / 255.)
                            img = (img - mean) / std
                        pred, p_value = predict_one_img_merge_mode(
                            model, img, cfg.TEST, meta, device)

                        pred_save[0] = pred.astype(np.uint8)
                        dst_pred.write(pred_save, window=Window(*window))
                        p_value_save[0] = p_value.astype(np.float32)
                        dst_pvalue.write(p_value_save, window=Window(*window))
                        
                if i % 10 == 0:
                    print(f"{i}/{len(hws_all)}")

        print(f"saved: {fpath_save_pred}")
        print(f"saved: {fpath_save_certainty}")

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
def cli(input, output, config, model_id):
    cfg = get_cfg_defaults()

    for c in config:
        cfg.merge_from_file(c)

    with open(input[0]) as fid:
        idict = CN.load_cfg(fid)
    for ifile in input[1:]:
        idict.merge_from_file(ifile)

    if model_id is None:
        model_id = idict.get("model", CN()).get("id")
    assert model_id is not None, "'model_id' is required"

    ts = datetime.now().strftime("%Y-%m-%d-%H%M")
    dpath_model = util_io.import_model(model_id, cfg)
    dpath_result = Path(cfg.DPATH_WORK) / "results" / model_id / ts
    dpath_result.mkdir(parents=True, exist_ok=False)
    network = idict.get("model", CN()).get("network", cfg.MODEL.NAME)
    idict.setdefault("model", CN()).network = network

    odict = predict_raster(dpath_model, dpath_result, idict, cfg)
    idict.dataset.images = odict.images
    idict.dataset.classes = odict.classes
    idict.dataset.codes = odict.codes

    if output is not None:
        with open(output, "w") as fid:
            fid.write(idict.dump())

if __name__ == "__main__":
    cli()
