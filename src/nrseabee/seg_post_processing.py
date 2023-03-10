import rasterio
from datetime import datetime
from pathlib import Path
from nrseabee.seg_defaults import get_cfg_defaults
from yacs.config import CfgNode as CN
import click
import numpy as np
from matplotlib.colors import to_hex, to_rgb
import os


def georeference_output(dpath_result, idict, cfg):

    # colors = idict.dataset.colors
    # col_mat = np.zeros((len(colors), 3))
    codes = idict.dataset.codes
    # col_mat = {}
    # for code, col in zip(codes,colors):
    #     r,g,b = to_rgb(col)
    #     # col_mat[i, :] = np.array(to_rgb(col))
    #     col_mat[code] = (int(r*255), int(g*255), int(b*255), 255)
    # col_mat[0] = (255, 255, 255, 255)
    output_path = Path(cfg.DPATH_RESULTS)
    Path.mkdir(output_path, parents=True, exist_ok=True)
    for imid, iminfo in idict.dataset.images.items():
        pred_img_fn = iminfo.prediction_path
        
        img_fn = Path(idict.dataset.root) / iminfo.image_path
        with rasterio.open(img_fn, "r") as src:
            profile = src.profile
            img = src.read(1)
            nodata = src.nodata
        
        with rasterio.open(pred_img_fn, "r") as src:
            pred_img = src.read()
        pred_img[0][img == nodata] = idict.dataset.ignore_index
        pred_img_code = np.zeros_like(pred_img).astype(np.uint16)
        for i, code in enumerate(codes):
            pred_img_code[pred_img == i] = code
        pred_img_code[pred_img == 255] = 0
   
        profile.update(count=1, dtype=np.uint16, nodata=idict.dataset.ignore_index)
        out_img_name = "predictions_" + imid + ".tif"
        output_fn = Path(output_path) / out_img_name
        print(output_fn)

        with rasterio.open(output_fn, "w", **profile) as dst:
            dst.write(pred_img_code)
            # dst.write_colormap(1, col_mat)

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
    dpath_result = Path(cfg.DPATH_WORK) / "results" / model_id / ts
    dpath_result.mkdir(parents=True, exist_ok=False)

    georeference_output(dpath_result, idict, cfg)

    if output is not None:
        with open(output, "w") as fid:
            fid.write(idict.dump())