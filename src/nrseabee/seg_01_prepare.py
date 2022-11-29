# %% LIB
import shutil
from pathlib import Path
from typing import List

import click
import numpy as np
import rasterio
from PIL import Image

from nrseabee.seg_defaults import get_cfg_defaults

# %% FUNC
def copy_common_imgs(fpaths_img_org: List[Path], dpath_dst: Path) -> None:
    "copy the original images to a dataset image folder"
    dpath_dst.mkdir(exist_ok=True, parents=True)
    for fpath in fpaths_img_org:
        shutil.copy(fpath, dpath_dst / fpath.name)
        print(f"Img: {str(fpath)} --> {str(dpath_dst / fpath.name)}")


def save_common_gts(fpaths_gt_org: List[Path], fpaths_img_org: List[Path], dpath_dst: Path) -> None:
    "copy GT SAME filename as img, but as png, dtype: np.uint8 [0,255] to ensure the labels>=0. N.B.! It is assumed, (not checked!) that the list gts and imgs matches in the right order."
    dpath_dst.mkdir(exist_ok=True)
    dpath_dst.mkdir(exist_ok=True, parents=True)
    for fpath, fpath_img in zip(fpaths_gt_org, fpaths_img_org):
        with rasterio.open(fpath, "r") as f:
            gt = np.squeeze((np.moveaxis(f.read(), 0, -1)))  # -> (h,w,c)
            assert len(gt.shape) == 2, f"The gt has a wrong shape: {gt.shape}, instead of (H,W)"

        fpath_out = dpath_dst / (fpath_img.stem + ".png")
        (Image.fromarray(np.asarray(gt+1, dtype=np.uint8))).save(fpath_out)
        print(f"GT: {str(fpath)} --> {str(fpath_out)}")


def seg_prepare(cfg):
    for dpath_img, dpath_gt in zip(cfg.DATASET.DPATHS_ORG_IMG, cfg.DATASET.DPATHS_ORG_GT):
        print(f"Processing images: {dpath_img}, gts: {dpath_gt}")
        fpaths_img_org = sorted(Path(dpath_img).glob("*.tif"))
        fpaths_gt_org = sorted(Path(dpath_gt).glob("*.tif"))
        assert len(fpaths_img_org) == len(fpaths_gt_org), "Nrs. of images and gts mismatch!"
        print(f"Found {len(fpaths_img_org)} images")

        copy_common_imgs(fpaths_img_org, Path(cfg.DATASET.DPATH_IMG))
        save_common_gts(fpaths_gt_org, fpaths_img_org, Path(cfg.DATASET.DPATH_GT))


# %% MAIN:RENAME GT & -> PNG
def main(args):
    """Find common matching img & GT based and save them to cfg.DATASET.DPATH_IMG
    and DPATH_GT. The images are kept as tiff unchanged, but the GTs are saved to
    png (uint8), since it's only 1 channel"""
    cfg = get_cfg_defaults()
    cfg.merge_from_file(args.config)
    seg_prepare(cfg)


@click.command()
@click.argument("input_config", nargs=-1)
@click.option("--output", "-o", default=None,
              help="Filename to write output config")
def cli(input_config, output):
    cfg = get_cfg_defaults()
    for c in input_config:
        cfg.merge_from_file(c)

    seg_prepare(cfg)

    if output is not None:
        with open(output, "w") as fid:
            fid.write(cfg.dump())


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Prepare the dataset by copying original images to DATASET.DPATH_IMG and convert gts to png and saved to DATASET.DPATH_GT, according to the settings in config yaml file.")
    parser.add_argument("--config", "-c", type=str, required=True, metavar="config.yaml", help="specify path to config file")
    args = parser.parse_args()

    main(args)
