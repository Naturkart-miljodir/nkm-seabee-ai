# %% LIB
import argparse
import os, glob
import shutil

import numpy as np
import rasterio
from PIL import Image
# import matplotlib.pyplot as plt
# import matplotlib.colors as mcolors

from config_defaults import get_cfg_defaults

# import sys, importlib
# importlib.reload(sys.modules["sb2021_config"])

# %% FUNC
def copy_common_imgs(bnamesCommon, dpath_src, dpath_dst):
    os.makedirs(dpath_dst, exist_ok=True)
    for bname in bnamesCommon:
        shutil.copy(os.path.join(dpath_src, bname), dpath_dst)
        print(f"Copied Img: {dpath_dst+bname}")
    return None

def save_common_gts(bnamesCommon, dpath_src, dpath_dst):
    "GT SAME filename as img, but as png, dtype:_np.uint8 [0,255]"
    os.makedirs(dpath_dst, exist_ok=True)
    for bname in bnamesCommon:
        fpath_tif = os.path.join(dpath_src, os.path.splitext(bname)[0]+"_man_class.tif")
        ds = rasterio.open(fpath_tif)
        gt = np.squeeze((np.moveaxis(ds.read(), 0, -1))) # -> (h,w,c)
        fpath_out = os.path.join(dpath_dst, os.path.splitext(bname)[0]+".png")
        (Image.fromarray(np.asarray(gt+1, dtype=np.uint8))).save(fpath_out)
        print(f"Saved GT: {fpath_out}")
    return None


# %% MAIN:RENAME GT & -> PNG
# Find common matching img & GT based and save them to cfg.DATASET.DPATH_IMG and DPATH_GT. The images are kept as tiff unchanged, but the GTs are saved to png (uint8), since it's only 1 channel"
parser = argparse.ArgumentParser()
parser.add_argument("-yaml", help="YAML config file")
args = parser.parse_args()

cfg = get_cfg_defaults()
if args.yaml is not None:
    cfg.merge_from_file(args.yaml)

DPATH_IMG = cfg.DATASET.DPATH_ORG_IMG
DPATH_GT = cfg.DATASET.DPATH_ORG_GT

bnamesIm = [os.path.basename(_) for _ in glob.glob(DPATH_IMG+"*.tif")]
bnamesGT = [os.path.basename(_) for _ in glob.glob(DPATH_GT+"*.tif")]
bnamesCommon = [_ for _ in bnamesIm if os.path.splitext(_)[0] in ["_".join(_.split(".")[0].split("_")[:5]) for _ in bnamesGT]]
print(f"Found {len(bnamesCommon)} common img & gt")

copy_common_imgs(bnamesCommon, dpath_src=DPATH_IMG, dpath_dst=cfg.DATASET.DPATH_IMG)
save_common_gts(bnamesCommon, dpath_src=DPATH_GT, dpath_dst=cfg.DATASET.DPATH_GT)

