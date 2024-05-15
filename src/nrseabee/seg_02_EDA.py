# %% LIB
from pathlib import Path
from typing import Union
import random

import click
import numpy as np
import pandas as pd
import rasterio
from PIL import Image
Image.MAX_IMAGE_PIXELS = 1073741824
from tabulate import tabulate
from yacs.config import CfgNode as CN

from nrseabee.seg_defaults import get_cfg_defaults
from nrseabee.utils.util_seg import plot_stacked_hist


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

def read_mmap(fpath: Union[str, Path], shape: tuple, dtype: np.dtype):
    img = np.memmap(fpath, dtype=dtype, mode="r", shape=shape)
    img = np.squeeze((np.moveaxis(img, 0, -1)))
    return img


def perform_and_save_EDA(
        dataset: CN,
        bins: np.ndarray,
        classes: list,
        ignore_index: 255
) -> pd.DataFrame:
    dictIm = {}

    hists = []

    img_class_values = {}
    for b in range(1, dataset["n_bands"] +1 ):
        cl_dict = {}
        for cl in classes:
            area_dict ={}
            for img_id, img_info in dataset.images.items():
                area_dict[img_id] = 0
            cl_dict[cl] = area_dict 
        img_class_values[b] = cl_dict

    for img_id, img_info in dataset.images.items():
        fpath_img = img_info.mmap_path
        fpath_gt = img_info.mmap_annotation_path

        if dataset.get("root") is not None:
            fpath_img = Path(dataset.root) / fpath_img
            fpath_gt = Path(dataset.root) / fpath_gt

        bnameIm = fpath_img.stem
        print(f"checking: {bnameIm}")

        # img = read_tiff_with_rasterio(fpath_img, bands=None)

        # gt = read_pngGT_as_uint(fpath_gt)

        img = read_mmap(fpath_img, 
                        shape=(dataset.n_bands, img_info.height, img_info.width), 
                        dtype=np.float32)
        gt = read_mmap(fpath_gt, 
                       shape=(1, img_info.height, img_info.width), 
                       dtype=np.uint8)

        for cl in np.unique(gt):
            if cl != ignore_index:
                ind = np.where(gt == cl)
                for b in range(0, dataset["n_bands"]):
                    img_b = img[:, :, b]
                    mean_b = img_b[ind].mean()
                    img_class_values[b+1][classes[cl]][img_id] = mean_b
        
        assert (gt != ignore_index).any(), str(bnameIm) + " has only ignore_values! ABORT! Remove bad subarea!"
        hist = np.histogram(gt.ravel(), bins=bins, density=False)[0]
        hist_perc = np.round(hist / hist.sum() * 100, 2)
        hists.append(hist)

        dictIm.setdefault(bnameIm, {"shape": img.shape})
        dictIm[bnameIm].update(dict(zip(classes, hist)))
        dictIm[bnameIm].update(dict(zip([c + "(%)" for c in classes], hist_perc)))

    dfEDA = pd.DataFrame.from_dict(dictIm, orient="index")
    return dfEDA, hists


def eda(dataset, cfg):
    dpath_eda = Path(cfg.DPATH_WORK) / "eda"
    dpath_eda.mkdir(exist_ok=True)

    bins = np.arange(0 - 0.5, len(dataset.classes) + 0.5)
    ignore_index = cfg.DATASET.IGNORE_INDEX
    print("performing EDA...")
    dfEDA, hists = perform_and_save_EDA(dataset, bins, dataset.classes, ignore_index)

    fpath_hist = dpath_eda / "stacked_hist.png"
    plot_stacked_hist(fpath_hist, hists, dfEDA.index.tolist(), dataset.classes)

    # without IGNORE class
    df_tmp = dfEDA.loc[:, dataset.classes]
    df_tmp["sum"] = df_tmp.sum(axis=1)
    a = df_tmp.iloc[:, :-1].div(df_tmp["sum"], axis=0) * 100

    bnamesTest = [
        Path(dataset.images[k]["mmap_annotation_path"]).stem
        for k in dataset.images.keys()
        if k in dataset.test_areas
    ]
    bnamesTrain = [
        Path(dataset.images[k]["mmap_annotation_path"]).stem
        for k in dataset.images.keys()
        if k not in dataset.test_areas + dataset.val_areas
    ]

    dfTest = dfEDA.loc[bnamesTest, dataset.classes]
    dfTest.loc["Test (%)"] = (
        dfTest.sum(axis=0).div(dfTest.sum(axis=1).sum(), axis=0) * 100
    )

    dfTrain = dfEDA.loc[bnamesTrain, dataset.classes]
    dfTrain.loc["Train (%)"] = (
        dfTrain.sum(axis=0).div(dfTrain.sum(axis=1).sum(), axis=0) * 100
    )

    df_check = pd.concat([dfTrain.loc["Train (%)"], dfTest.loc["Test (%)"]], axis=1).T
    for k in df_check.columns:
        a = df_check.loc["Train (%)", k]
        b = df_check.loc["Test (%)", k]
        if a < b * 0.1:
            print(f"Warning: class {k} is {a:.2f}% in Train, but {b:.2f}% in Test!!")

    dfEDA.iloc[:,1+len(dataset.classes)].to_markdown(dpath_eda / "eda_count.txt")
    dfEDA.iloc[:,-len(dataset.classes):].to_markdown(dpath_eda / "eda_percent.txt")
    fpath_report = dpath_eda / "summary.csv"
    dfEDA.to_markdown(fpath_report)
    print(f"Report is written to: {fpath_report}")
    print(tabulate(dfEDA.iloc[:,-len(dataset.classes):], headers="keys", tablefmt="psql"))


# %% CLI
@click.command()
@click.argument("input", nargs=-1,
                type=click.Path(exists=True, dir_okay=False))
@click.option("--output", "-o", default=None,
              type=click.Path(dir_okay=False),
              help="Filename to write output")
@click.option("--config", "-c", default=None, multiple=True,
              type=click.Path(dir_okay=False))
def cli(input, output, config):
    cfg = get_cfg_defaults()
    for c in config:
        cfg.merge_from_file(c)

    with open(input[0]) as fid:
        idict = CN.load_cfg(fid)

    for ifile in input[1:]:
        idict.merge_from_file(ifile)

    eda(idict.dataset, cfg)

    if output is not None:
        with open(output, "w") as fid:
            fid.write(idict.dump())

# %% ARGS
if __name__ == "__main__":
    def main(cfg):
        cfg = get_cfg_defaults()
        cfg.merge_from_file(args.config)
        cfg.freeze()
        eda(cfg)

    import argparse

    parser = argparse.ArgumentParser(description="Perform basic image and GT check and report as summary.csv.")
    parser.add_argument("--bands", "-b", required=True, type=int, nargs="+", help="type the bands for RGB, eg. 1 2 3")
    parser.add_argument("--config", "-c", required=True, type=str, metavar="config.yaml", help="specify path to config file")
    parser.add_argument("--show_random", action="store_true", help="type --show_random if want to visualize a random img&GT pair")
    args = parser.parse_args()

    main(args)
