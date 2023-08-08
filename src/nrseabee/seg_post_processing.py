from pathlib import Path
from datetime import datetime

import rasterio
import click
from yacs.config import CfgNode as CN
import numpy as np

from nrseabee.seg_defaults import get_cfg_defaults


# %%
def convert2code_raster_mask_nodata(dpath_result, idict, cfg):
    codes = idict.dataset.codes

    for imid, iminfo in idict.dataset.images.items():
        fpath_pred = Path(iminfo.prediction_path)
        fpath_img = Path(iminfo.image_path)
        fpath_certainty = Path(iminfo.certainty_path)
        fpath_entropy = Path(iminfo.entropy_path)
        print(f"Converting {fpath_pred}")

        with rasterio.open(fpath_img, "r") as src:
            profile = src.profile
            mask = src.read_masks(1)

        with rasterio.open(fpath_pred, "r") as src:
            pred = src.read(1)

        with rasterio.open(fpath_certainty, "r") as src:
            certainty = src.read(1)

        with rasterio.open(fpath_entropy, "r") as src:
            entropy = src.read(1)

        pred_code = np.zeros_like(pred).astype(np.uint32)
        for i, code in enumerate(codes):
            pred_code[pred == i] = code

        pred_code[mask == 0] = 0

        profile.update(count=1, dtype=np.uint32, nodata=0)
        fpath_output = Path(dpath_result) / fpath_img.name

        with rasterio.open(fpath_output, "w", **profile) as dst:
            dst.write(pred_code, 1)
            print(f"Saved coded prediction at {fpath_output}")

        profile.update(count=1, dtype=np.float32, nodata=255)
        fpath_output = Path(dpath_result) / fpath_certainty.name
        certainty[mask == 0] = 255
        with rasterio.open(fpath_output, "w", **profile) as dst:
            dst.write(certainty, 1)
            print(f"Saved certainty at {fpath_output}")

        fpath_output = Path(dpath_result) / fpath_entropy.name
        entropy[mask == 0] = 255
        with rasterio.open(fpath_output, "w", **profile) as dst:
            dst.write(entropy, 1)
            print(f"Saved entropy at {fpath_output}")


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

