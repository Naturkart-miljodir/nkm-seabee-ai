from contextlib import ExitStack
from pathlib import Path
from datetime import datetime
import shutil

import rasterio
from rasterio.enums import Resampling
from rasterio.windows import Window
from PIL import ImageColor
import click
from yacs.config import CfgNode as CN
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from nrseabee.utils.util_seg import (
    compute_sliding_windows,
    get_level_indices,
    remove_helper_classes,
    rewrite_as_cog,
)
from nrseabee.config import load_config
from nrseabee.run_record import finish_run_record, start_run_record

STYLE_DIR = Path(__file__).resolve().parent / "styles"
SEGMENTATION_STYLE_PATH = STYLE_DIR / "qgis_seabee_segmentation_style.qml"
CERTAINTY_STYLE_PATH = STYLE_DIR / "qgis_seabee_certainty_style.qml"


def write_style_sidecar(raster_path, style_path):
    """Copy a QGIS .qml so it sits next to raster_path with a matching stem."""
    sidecar = Path(raster_path).with_suffix(".qml")
    if not style_path.is_file():
        print(f"WARNING: style file not found, skipping sidecar: {style_path}")
        return None
    shutil.copy(style_path, sidecar)
    return sidecar


def load_code_to_color(class_def_file):
    """Return code -> RGB from the class definition CSV, or None if it is unavailable."""
    if class_def_file is None or not Path(class_def_file).is_file():
        print(f"WARNING: class definition file not found ({class_def_file}). "
              "Skipping color image and colorbar.")
        return None
    df_col = pd.read_csv(class_def_file, sep=",")
    return {
        int(row["code"]): ImageColor.getrgb(row["colour"])
        for _, row in df_col.iterrows()
    }


def save_colorbar_image(codes, classes, code_to_color, output_path):
    """Save a simple legend image showing each class color."""
    class_names = []
    rgb_colors = []
    for code, cls in zip(codes, classes):
        color = code_to_color.get(int(code))
        if color is None:
            continue
        class_names.append(str(cls))
        rgb_colors.append(color)

    if not class_names:
        return False

    fig_height = max(1.0, 0.4 * len(class_names))
    fig, ax = plt.subplots(figsize=(4, fig_height))
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, len(class_names))

    for idx, (name, color) in enumerate(zip(class_names, rgb_colors)):
        y = len(class_names) - idx - 1
        rgb = np.array(color) / 255.0
        ax.add_patch(Rectangle((0, y + 0.1), 0.2, 0.8,
                               facecolor=rgb, edgecolor="black", linewidth=0.5))
        ax.text(0.25, y + 0.5, name, va="center", ha="left", fontsize=10)

    fig.tight_layout()
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return True


# %%
def convert2code_raster_mask_nodata(dpath_result, idict, cfg):

    win_size = cfg.DATASET.WIN_SIZE
    datasetinfo = idict.dataset
    if idict.model.classifier_type == "hierarchical":
        indices_codes = get_level_indices(datasetinfo["codes"])
        n_levels = len(indices_codes)
    else:  # flat
        n_levels = 1

    for imid, iminfo in datasetinfo.images.items():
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

        profile_col = {
            'driver': 'GTiff',
            'crs': profile["crs"],
            'transform': profile["transform"],
            'dtype': rasterio.uint8,
            'count': 3,
            'height': raster_h,
            'width': raster_w,
            'compress': 'lzw',
            'nodata': 255,
            }

        big_tiff_flag = "NO"
        if raster_h * raster_w > 4e8:
            big_tiff_flag = "YES"

        for lev in range(1, n_levels+1):
            if idict.model.classifier_type == "hierarchical":
                lev_ext = f"_lev{lev}"
                codes = [datasetinfo.codes[i] for i in indices_codes[lev-1]]
                classes = [datasetinfo.classes[i] for i in indices_codes[lev-1]]
            else:
                lev_ext = ""
                codes = datasetinfo.codes
                classes = datasetinfo.classes

            code_to_color = load_code_to_color(idict.get("class_definition_file"))
            colorbar_saved_levels = set()

            # Output filenames
            fpath_out_pred = Path(dpath_result) / fpath_img.name
            fpath_out_certainty = Path(dpath_result) / fpath_certainty.name
            out_col_fn = fpath_img.stem + "_color.tif"
            fpath_out_col = Path(dpath_result) / out_col_fn
            fpath_out_col = fpath_out_col.with_name(fpath_out_col.stem +
                                                    lev_ext +
                                                    fpath_out_col.suffix)
            fpath_out_pred = fpath_out_pred.with_name(fpath_out_pred.stem +
                                                        lev_ext +
                                                        fpath_out_pred.suffix)
            fpath_out_certainty = fpath_out_certainty.with_name(fpath_out_certainty.stem +
                                                                lev_ext +
                                                                fpath_out_certainty.suffix)
            tile_options = dict(blockxsize=256, blockysize=256, tiled=True, BIGTIFF=big_tiff_flag)
            with ExitStack() as stack:
                dst_pred = stack.enter_context(
                    rasterio.open(fpath_out_pred, "w", **profile_pred, **tile_options))
                dst_pvalue = stack.enter_context(
                    rasterio.open(fpath_out_certainty, "w", **profile_pvalue, **tile_options))
                dst_col = None
                if code_to_color is not None:
                    dst_col = stack.enter_context(
                        rasterio.open(fpath_out_col, "w", **profile_col, **tile_options))
                src_pred = stack.enter_context(rasterio.open(fpath_pred, "r"))
                src_certainty = stack.enter_context(rasterio.open(fpath_certainty, "r"))
                src_img = stack.enter_context(rasterio.open(fpath_img, "r"))

                print(f"Converting {fpath_pred}")

                for i, hw in enumerate(hws_all):
                    window = (hw[1], hw[0], win_size[1], win_size[0])
                    mask = src_img.read_masks(1, window=Window(*window))

                    pred = src_pred.read(lev, window=Window(*window))
                    certainty = src_certainty.read(lev, window=Window(*window))

                    pred_code = np.zeros_like(pred).astype(np.uint32)
                    for i, code in enumerate(codes):
                        pred_code[pred == i] = code

                    _, _, pred_code, _ = remove_helper_classes(codes, classes, predictions=pred_code)

                    pred_code[mask == 0] = 0
                    dst_pred.write(np.expand_dims(pred_code, 0), window=Window(*window))

                    certainty[mask == 0] = 255
                    dst_pvalue.write(np.expand_dims(certainty, 0), window=Window(*window))

                    if dst_col is None:
                        continue
                    col_img = np.zeros((3, pred.shape[0], pred.shape[1])).astype(np.uint8)
                    col_img[0, :, :] = 255
                    col_img[1, :, :] = 255
                    col_img[2, :, :] = 255
                    codes_in_img = np.unique(pred_code)
                    for code in codes_in_img:
                        rgb_color = code_to_color.get(int(code))
                        if rgb_color is None:
                            continue
                        col_img[0, pred_code == code] = rgb_color[0]
                        col_img[1, pred_code == code] = rgb_color[1]
                        col_img[2, pred_code == code] = rgb_color[2]
                    dst_col.write(col_img, window=Window(*window))
            # Make COGs with overviews
            rewrite_as_cog(fpath_out_pred, Resampling.nearest)
            rewrite_as_cog(fpath_out_certainty, Resampling.average)
            if code_to_color is not None:
                rewrite_as_cog(fpath_out_col, Resampling.nearest)
            write_style_sidecar(fpath_out_pred, SEGMENTATION_STYLE_PATH)
            write_style_sidecar(fpath_out_certainty, CERTAINTY_STYLE_PATH)

            if code_to_color is not None and lev not in colorbar_saved_levels:
                colorbar_path = Path(dpath_result) / f"colorbar{lev_ext}.png"
                saved = save_colorbar_image(codes=codes, classes=classes, code_to_color=code_to_color, output_path=colorbar_path)
                if saved:
                    print(f"Saved colorbar image at {colorbar_path}")
                    colorbar_saved_levels.add(lev)

        print(f"Saved coded prediction at {fpath_out_pred}")
        print(f"Saved certainty at {fpath_out_certainty}")
        if code_to_color is not None:
            print(f"Saved color image at {fpath_out_col}")





@click.command()
@click.argument("input", nargs=-1)
@click.option("--output", "-o", default=None,
              help="Filename to write output config")
@click.option("--config", "-c", default=None, multiple=True,
              type=click.Path(dir_okay=False))
@click.option("--model-id", "-m", help="Unique name for output model")
def cli(input, output, config, model_id):
    cfg, idict = load_config("postproc", input_paths=input, config_paths=config)

    if model_id is None:
        model_id = idict.get("model", CN()).get("id")
    assert model_id is not None, "'model_id' is required"
    idict.setdefault("model", CN()).id = model_id

    ts = datetime.now().strftime("%Y-%m-%d-%H%M%S")
    dpath_result = Path(cfg.DPATH_RESULTS) / model_id / ts
    dpath_result.mkdir(parents=True, exist_ok=False)
    run_record = start_run_record("postproc", cfg, idict, input[0], output)

    convert2code_raster_mask_nodata(dpath_result, idict, cfg)

    if output is not None:
        with open(output, "w") as fid:
            fid.write(idict.dump())

    finish_run_record(run_record, results=dpath_result)


if __name__ == "__main__":
    cli()
