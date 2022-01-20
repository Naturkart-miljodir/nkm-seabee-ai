# %% LIB
import shutil
from pathlib import Path
from typing import List

import numpy as np
import rasterio
from PIL import Image

from config_defaults import get_cfg_defaults

# %% FUNC
def copy_common_imgs(fpaths_img_org: List[Path], dpath_dst: Path):
    "copy the original images to a dataset image folder"
    dpath_dst.mkdir(exist_ok=True)
    for fpath in fpaths_img_org:
        shutil.copy(fpath, dpath_dst / fpath.name)
        print(f"Img: {str(fpath)} --> {str(dpath_src / fpath.name)}")

def save_common_gts(fpaths_gt_org: List[Path], fpaths_img_org: List[Path], dpath_dst: Path):
    "copy GT SAME filename as img, but as png, dtype: np.uint8 [0,255] to ensure the labels>=0"
    dpath_dst.mkdir(exist_ok=True)
    for fpath, fpath_img in zip(fpaths_gt_org, fpaths_img_org):
        with rasterio.open(fpath, "r") as f:
            gt = np.squeeze((np.moveaxis(f.read(), 0, -1))) # -> (h,w,c)

        fpath_out = dpath_dst / (fpath_img.stem + ".png")
        (Image.fromarray(np.asarray(gt+1, dtype=np.uint8))).save(fpath_out)
        print(f"GT: {str(fpath)} --> {str(fpath_out)}")


# %% MAIN:RENAME GT & -> PNG
def main(args):
    "Find common matching img & GT based and save them to cfg.DATASET.DPATH_IMG and DPATH_GT. The images are kept as tiff unchanged, but the GTs are saved to png (uint8), since it's only 1 channel"
    cfg = get_cfg_defaults()
    if args.yaml is not None:
        cfg.merge_from_file(args.yaml)

    fpaths_img_org = sorted(Path(cfg.DATASET.DPATH_ORG_IMG).glob("*.tif"))
    fpaths_gt_org = sorted(Path(cfg.DATASET.DPATH_ORG_GT).glob("*.tif"))
    assert len(fpaths_img_org) == len(fpaths_gt_org), "Nr. of images and gts don't match!"
    # print(f"Found {len(bnamesCommon)} common img & gt")

    copy_common_imgs(fpaths_img_org, Path(cfg.DATASET.DPATH_IMG))
    save_common_gts(fpaths_gt_org, fpaths_img_org, Path(cfg.DATASET.DPATH_GT))

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("yaml", type=str, help="path/to/config.yaml")
    args = parser.parse_args()

    main(args)

