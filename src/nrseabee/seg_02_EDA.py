# %% LIB
from pathlib import Path
from typing import Union
import random

import click
import numpy as np
import pandas as pd
import rasterio
from PIL import Image
from tabulate import tabulate

from nrseabee.seg_defaults import get_cfg_defaults
from nrseabee.utils.util_seg import show_ImgAndGt, plot_stacked_hist


# %% FUNC
def read_tiff_with_rasterio(fpath: Union[str, Path], bands: list = None) -> np.ndarray:
    "bands=None: read all bands"
    with rasterio.open(fpath) as f:
        if bands is None:
            img = np.squeeze((np.moveaxis(f.read(), 0, -1)))
        else:
            img = np.dstack(([f.read(_) for _ in bands]))
    return img


def read_pngGT_as_uint(fpath: Union[str, Path]) -> np.ndarray:
    with Image.open(fpath) as f:
        gt = np.asarray(f, dtype=np.uint8)
    return gt


def perform_and_save_EDA(fpaths_gt: list, fpaths_img: list, bins: np.ndarray, classes: list) -> pd.DataFrame:
    dictIm = {}
    for fpath_gt, fpath_img in zip(fpaths_gt, fpaths_img):
        bnameIm = fpath_img.stem
        print(f"checking: {bnameIm}")

        img = read_tiff_with_rasterio(fpath_img, bands=None)
        mean, std = img.mean(axis=(0, 1)), img.std(axis=(0, 1))
        dictIm.setdefault(bnameIm, {"shape": img.shape, "mean": np.round(mean, 0).tolist(), "std": np.round(std, 0).tolist()})

        gt = read_pngGT_as_uint(fpath_gt)
        hist = np.histogram(gt.ravel(), bins=bins, density=False)[0]
        dictIm[bnameIm].update(dict(zip(classes, hist)))

    dfEDA = pd.DataFrame.from_dict(dictIm, orient="index")
    for key in classes:
        dfEDA[key] = dfEDA[key].astype(int)
    return dfEDA


def eda(cfg):
    opt = cfg.DATASET
    print(opt)
    dpath_save = Path(cfg.DPATH_SAVE)
    dpath_save.mkdir(exist_ok=True)

    # isok = input("cfg.DATASET looks ok? Type 1 for yes, 0 for no: ")
    # if not bool(isok):
        # raise Exception("Abort!")
    bins = np.arange(0-0.5, len(opt.CLASSES)+0.5)
    fpaths_img = sorted(Path(opt.DPATH_IMG).glob("*.tif"))
    fpaths_gt = sorted(Path(opt.DPATH_GT).glob("*.png"))

    if cfg.EDA.SHOW_RANDOM:
        k = random.choice(range(len(fpaths_img)))
        img = read_tiff_with_rasterio(fpaths_img[k], bands=cfg.DATASET.BANDS)
        gt = read_pngGT_as_uint(fpaths_gt[k])
        text = f"{fpaths_img[k].name}"
        show_ImgAndGt(img, gt, bins, opt, text)

    print("performing EDA...")
    dfEDA = perform_and_save_EDA(fpaths_gt, fpaths_img, bins, opt.CLASSES)

    hists = dfEDA.iloc[:, 3:].to_numpy()
    dict_summary = dict(zip(opt.CLASSES, np.round(hists.sum(axis=0)/hists.sum()*100, 2)))
    print(dict_summary)
    if cfg.EDA.PLOT_HISTS:
        plot_stacked_hist(hists, dfEDA.index.tolist(), opt.CLASSES)

    fpath_csv = dpath_save / "summary.csv"
    dfEDA.to_csv(fpath_csv)
    print(tabulate(dfEDA, headers="keys", tablefmt="psql"))
    print(f"Report is written to: {fpath_csv}")


# %% MAIN
def main(cfg):
    cfg = get_cfg_defaults()
    cfg.merge_from_file(args.config)
    cfg.freeze()
    eda(cfg)


@click.command()
@click.argument("input_config", nargs=-1)
@click.option("--output", "-o", default=None,
              help="Filename to write output config")
@click.option("--show-random", type=bool, default=None, is_flag=True)
@click.option("--plot-hists", type=bool, default=None, is_flag=True)
def cli(input_config, output, show_random, plot_hists):
    cfg = get_cfg_defaults()
    for c in input_config:
        cfg.merge_from_file(c)

    if show_random is not None:
        cfg.EDA.SHOW_RANDOM = show_random
    if plot_hists is not None:
        cfg.EDA.PLOT_HISTS = plot_hists
    eda(cfg)
    #  print(cfg)

    if output is not None:
        with open(output, "w") as fid:
            fid.write(cfg.dump())

# %% ARGS
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Perform basic image and GT check and report as summary.csv.")
    parser.add_argument("--bands", "-b", required=True, type=int, nargs="+", help="type the bands for RGB, eg. 1 2 3")
    parser.add_argument("--config", "-c", required=True, type=str, metavar="config.yaml", help="specify path to config file")
    parser.add_argument("--show_random", action="store_true", help="type --show_random if want to visualize a random img&GT pair")
    args = parser.parse_args()

    main(args)
