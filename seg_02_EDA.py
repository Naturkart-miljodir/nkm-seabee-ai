# %% LIB
import os
import glob
import argparse
import random

import numpy as np
import pandas as pd
import rasterio
from PIL import Image
from tabulate import tabulate

from config_defaults import get_cfg_defaults
from utils.util import show_ImgAndGt, plot_stacked_hist

# %% FUNC
def read_tiff_with_rasterio(fpath_tif, bands=None):
    "bands=None: read all bands"
    ds = rasterio.open(fpath_tif)
    if bands is None:
        img = np.squeeze((np.moveaxis(ds.read(), 0, -1))) # -> (h,w,c)
    else:
        img = np.dstack(([ds.read(_) for _ in bands]))
    return img

def read_pngGT_as_uint(fpath):
    gt = np.asarray(Image.open(fpath), dtype=np.uint8)
    return gt

def perform_and_save_EDA(fpath_gts, fpath_imgs, bins, classes):
    dictIm={}
    for fpath_gt, fpath_img in zip(fpath_gts, fpath_imgs):
        assert os.path.isfile(fpath_img), f"{fpath_img} is not a file!"
        assert os.path.isfile(fpath_gt), f"{fpath_gt} is not a file!"
        bnameIm = os.path.basename(fpath_img)
        print(f"checking: {fpath_img}")

        img = read_tiff_with_rasterio(fpath_img, bands=None)
        mean, std = img.mean(axis=(0,1)), img.std(axis=(0,1))
        dictIm.setdefault(bnameIm, {"shape": img.shape, "mean": np.round(mean,0).tolist(), "std": np.round(std, 0).tolist()})

        # GT
        gt = read_pngGT_as_uint(fpath_gt)
        hist = np.histogram(gt.ravel(), bins=bins, density=False)[0]
        dictIm[bnameIm].update(dict(zip(classes, hist)))

    dfEDA = pd.DataFrame.from_dict(dictIm, orient="index")
    for key in classes:
        dfEDA[key] = dfEDA[key].astype(int)
    return dfEDA

# %% MAIN
def main(args):
    cfg = get_cfg_defaults()
    cfg.merge_from_file(args.yaml)
    cfg.freeze()
    opt = cfg.DATASET
    print(opt)

    fpath_csv = os.path.join(cfg.DPATH_SAVE,"summary.csv")
    print(f"EDA result to be save: {fpath_csv}")

    isok = input("cfg.DATASET looks ok? Type 1 for yes, 0 for no: ")
    if bool(isok):
        os.makedirs(cfg.DPATH_SAVE, exist_ok=True)
        bins = np.arange(0-0.5, len(opt.CLASSES)+0.5)

        bnamesIm = [os.path.basename(_) for _ in glob.glob(opt.DPATH_IMG + "*.tif")]
        fpath_imgs = [os.path.join(opt.DPATH_IMG, _) for _ in bnamesIm]
        fpath_gts = [os.path.join(opt.DPATH_GT, os.path.splitext(_)[0]+".png") for _ in bnamesIm]

        if args.show_random:
            k = random.choice(range(len(bnamesIm)))
            img = read_tiff_with_rasterio(fpath_imgs[k], bands=args.bands)
            gt = read_pngGT_as_uint(fpath_gts[k])
            text=f"{os.path.basename(fpath_imgs[k])}"
            show_ImgAndGt(img, gt, bins, opt, text)

        print("performing EDA...")
        dfEDA = perform_and_save_EDA(fpath_gts, fpath_imgs, bins, opt.CLASSES)

        hists = dfEDA.iloc[:,3:].to_numpy()
        plot_stacked_hist(hists, dfEDA.index.tolist(), opt.CLASSES)
        dict_summary = dict(zip(opt.CLASSES, np.round(hists.sum(axis=0)/hists.sum()*100, 2)))
        dfEDA.to_csv(fpath_csv)
        print(f"Report is written to: {fpath_csv}")
        print(tabulate(dfEDA, headers="keys", tablefmt="psql"))
        print(dict_summary)
    else:
        raise Exception("Abort!")

# %% ARGS
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Perform basic image and GT check and save the summary as summary.csv.")
    parser.add_argument("-bands", required=True, type=int, nargs="+", help="type the bands for RGB, eg. 1 2 3")
    parser.add_argument("-yaml", required=True, type=str, help="./config.yaml")
    parser.add_argument("--show_random", action="store_true", help="use this flag if want to show a random img&GT pair")
    args = parser.parse_args()

    main(args)


