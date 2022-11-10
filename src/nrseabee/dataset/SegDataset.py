# %% LIB
from typing import MutableMapping, Sequence, Callable, Optional
import random
from pathlib import Path

import numpy as np
from PIL import Image
import rasterio

import torch
from torch.utils.data import Dataset
import torchvision.transforms as T

# TODO move to utils
def read_tiff(fpath: Path, bands: list) -> np.ndarray:
    with rasterio.open(fpath) as f:
        img = np.dstack(([f.read(b) for b in bands]))
    return img


def read_png(fpath: Path) -> np.ndarray:
    with Image.open(fpath) as f:
        gt = np.asarray(f, dtype=np.uint8)
    return gt

# %% BASE DATASET
class BaseSegmDataset(Dataset):
    def __init__(self, fpath_txt, opt, ignore_index=255, aug=None, **kwargs):
        '''
        opt: cfg.TRAIN
        aug: A.Compose()
        Assume: image uint8
        "'''
        self.parse_input_list(fpath_txt, **kwargs)
        self.size = opt.SIZE
        self.n_samples = opt.N_SAMPLES
        self.ignore_index = ignore_index
        self.pre_norm = opt.PRE_NORM
        self.normalize = T.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))

        self.aug = aug

    def parse_input_list(self, fpath_txt, max_nimages=-1, start_idx=-1, end_idx=-1):
        if isinstance(fpath_txt, list):
            self.list_img = fpath_txt
        elif isinstance(fpath_txt, str):
            with open(fpath_txt) as f:
                self.list_img = [line.rstrip() for line in f]

        if max_nimages > 0:
            self.list_img = self.list_img[:max_nimages]
        if start_idx >= 0 and end_idx >= 0:
            self.list_img = self.list_img[start_idx:end_idx]
        self.n_imgs = len(self.list_img)
        assert self.n_imgs > 0
        print(f'{self.n_imgs} images')

    def apply_augmentation(self, img, gt):
        valid_crop = False
        while valid_crop == False:
            auged = self.aug(image=img, mask=gt)
            if not np.all(auged["mask"] == self.ignore_index):
                valid_crop = True
        return auged

    def tensorize_img_gt(self, img, gt):
        "normalize if true & C==3"
        img = (np.float32(img) / 255.).transpose((2,0,1))
        if self.pre_norm and img.shape[0] == 3:
            img = self.normalize(torch.from_numpy(img.copy()))
        else:
            img = torch.from_numpy(img.copy())
        gt = torch.from_numpy(gt.astype("int64"))
        return img, gt

# %% TRAIN DATASET
class TrainSegmDataset(BaseSegmDataset):
    '''
    Assume: img & gt file names are the same!
    '''
    def __init__(self, dpath_img: str, dpath_gt: str, fpath_txt: Path, opt: dict, 
                ignore_index: int = 255, aug: Optional[Sequence[Callable]] = None, 
                cache: bool=True, **kwargs) -> None:
        super().__init__(fpath_txt, opt, ignore_index, aug, **kwargs)
        self.dpath_img = Path(dpath_img)
        self.dpath_gt = Path(dpath_gt)
        self.bands = opt.BANDS
        self.ignore_index = ignore_index

        self.cache = cache
        if self.cache:
            self.img_cache_ = {}
            self.gt_cache_ = {}

    def __getitem__(self, i):
        idx = random.choice(np.arange(self.n_imgs))

        if idx in self.img_cache_.keys():
            img = self.img_cache_[idx]
        else:
            fpath_img = self.dpath_img / (self.list_img[idx] + ".tif")
            fpath_gt = self.dpath_gt / (self.list_img[idx] +".png")

            img = read_tiff(fpath_img, self.bands)

            if self.cache:
                self.img_cache_[idx] = img

        if idx in self.gt_cache_.keys():
            gt = self.gt_cache_[idx]
        else:
            gt = read_png(fpath_gt)
            assert(len(gt.shape) == 2), "GT shape != 2"
            assert(img.shape[0] == gt.shape[0]), "GT shape mismatches!"
            assert(img.shape[1] == gt.shape[1]), "GT shape mismatches!"
            if self.cache:
                self.gt_cache_[idx] = gt

        if self.aug is not None:
            auged = super().apply_augmentation(img, gt)
            img, gt = super().tensorize_img_gt(auged["image"], auged["mask"])
        else:
            img, gt = super().tensorize_img_gt(img, gt)
        return img, gt

    def __len__(self):
        return self.n_samples

# %% END
