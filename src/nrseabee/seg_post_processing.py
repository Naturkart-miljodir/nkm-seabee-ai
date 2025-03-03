from pathlib import Path
from datetime import datetime

import rasterio
from rasterio.windows import Window
import click
from yacs.config import CfgNode as CN
import numpy as np

from nrseabee.seg_defaults import get_cfg_defaults
from nrseabee.utils.util_seg import compute_sliding_windows


# %%
def convert2code_raster_mask_nodata(dpath_result, idict, cfg):
    codes = idict.dataset.codes
    win_size = cfg.DATASET.WIN_SIZE

    for imid, iminfo in idict.dataset.images.items():
        fpath_pred = Path(iminfo.prediction_path)
        fpath_img = Path(iminfo.image_path)
        fpath_certainty = Path(iminfo.certainty_path)

        with rasterio.open(fpath_img) as f:
            raster_h = f.meta["height"]
            raster_w = f.meta["width"]
            profile = f.profile

        min_hw = min(raster_h, raster_w)
        if min_hw < min(win_size):
            win_size = (min_hw, min_hw)
        stride = int(min(win_size))

        hws_all = compute_sliding_windows((raster_h, raster_w), stride=stride, wsize=win_size)

        fpath_out_pred = Path(dpath_result) / fpath_img.name
        fpath_out_certainty = Path(dpath_result) / fpath_certainty.name

        profile_pred = {
            'driver': 'GTiff',
            'crs': profile["crs"],
            'transform': profile["transform"],
            'dtype': rasterio.uint32,
            'count': 1,
            'height': raster_h,
            'width': raster_w,
            'compress': 'lzw',
            'nodata': 0,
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

        with (rasterio.open(fpath_out_pred, "w", **profile_pred, 
                            blockxsize=256, blockysize=256, tiled=True, BIGTIFF=big_tiff_flag) as dst_pred,
              rasterio.open(fpath_out_certainty, "w", **profile_pvalue, 
                            blockxsize=256, blockysize=256, tiled=True, BIGTIFF=big_tiff_flag) as dst_pvalue,
              rasterio.open(fpath_pred, "r") as src_pred,
              rasterio.open(fpath_certainty, "r") as src_certainty,
              rasterio.open(fpath_img, "r") as src_img):
            
            print(f"Converting {fpath_pred}")
            for i, hw in enumerate(hws_all):
                window = (hw[1], hw[0], win_size[1], win_size[0])
                mask = src_img.read_masks(1, window=Window(*window))

                pred = src_pred.read(1, window=Window(*window))
                certainty = src_certainty.read(1, window=Window(*window))
        
                pred_code = np.zeros_like(pred).astype(np.uint32)
                for i, code in enumerate(codes):
                    pred_code[pred == i] = code
                
                pred_code[mask == 0] = 0
                dst_pred.write(np.expand_dims(pred_code, 0), window=Window(*window))

                certainty[mask == 0] = 255
                dst_pvalue.write(np.expand_dims(certainty, 0), window=Window(*window))

        print(f"Saved coded prediction at {fpath_out_pred}")
        print(f"Saved certainty at {fpath_out_certainty}")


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
    dpath_result = Path(cfg.DPATH_RESULTS) / model_id / ts
    dpath_result.mkdir(parents=True, exist_ok=False)

    convert2code_raster_mask_nodata(dpath_result, idict, cfg)

    if output is not None:
        with open(output, "w") as fid:
            fid.write(idict.dump())

if __name__ == "__main__":
    cli()

