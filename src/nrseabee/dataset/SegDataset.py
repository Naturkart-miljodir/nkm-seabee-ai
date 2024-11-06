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

from nrseabee.utils.util_io import read_tiff, read_memmap


# %% BASE DATASET
class BaseSegmDataset(Dataset):
    def __init__(
        self,
        datasetinfo,
        img_ids,
        n_samples,
        pre_norm,
        ignore_index=255,
        aug=None,
        **kwargs
    ):
        '''
        opt: cfg.TRAIN
        aug: A.Compose()
        Assume: image uint8
        "'''
        #  self.parse_input_list(fpath_txt, **kwargs)
        self.datasetinfo = datasetinfo
        self.img_ids = img_ids
        self.n_samples = n_samples
        self.ignore_index = ignore_index
        self.pre_norm = pre_norm
        self.normalize = T.Normalize(
            mean=(0.485, 0.456, 0.406),
            std=(0.229, 0.224, 0.225)
        )

        self.aug = aug

    def apply_augmentation(self, img, gt):
        valid_crop = False
        while valid_crop == False:
            auged = self.aug(image=img, mask=gt)
            if not np.all(auged["mask"] == self.ignore_index):
                valid_crop = True
        return auged

    def tensorize_img_gt(self, img, gt):
        "normalize if true & C==3"
        img = np.float32(img).transpose((2,0,1))
        if self.pre_norm and img.shape[0] == 3:
            img = np.float32(img) / 255.0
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
    def __init__(
        self,
        datasetinfo: dict,
        img_ids: Sequence[str],
        n_samples: int,
        pre_norm: bool,
        ignore_index: int = 255,
        aug: Optional[Sequence[Callable]] = None,
        cache: bool = True,
        **kwargs
    ) -> None:

        super().__init__(
            datasetinfo,
            img_ids,
            n_samples,
            pre_norm,
            ignore_index,
            aug,
            **kwargs
        )

        self.bands = datasetinfo.bands
        self.cache = cache
        self.img_cache = {}
        self.gt_cache = {}

    def __getitem__(self, i):
        # Get a random image id
        imid = np.random.choice(
            list(self.img_ids)
        )
        imginfo = self.datasetinfo.images[imid]
        # fpath_img = imginfo.image_path
        # fpath_gt = imginfo.annotation_path
        fpath_mmap = imginfo.mmap_path
        fpath_mmap_gt = imginfo.mmap_annotation_path
        height = imginfo.height
        width = imginfo.width
        n_bands = self.datasetinfo.get("n_bands")
        root = self.datasetinfo.get("root")
        if self.datasetinfo.get("root") is not None:
            fpath_mmap = Path(root) / fpath_mmap
            fpath_mmap_gt = Path(root) / fpath_mmap_gt

        if imid in self.img_cache:
            img = self.img_cache[imid]
        else:
            # img = read_tiff(fpath_img, self.bands)
            img = read_memmap(fpath_mmap, (n_bands, height, width), np.float32)
            if self.cache:
                self.img_cache[imid] = img
        if imid in self.gt_cache:
            gt = self.gt_cache[imid]
        else:
            # gt = read_tiff(fpath_gt)
            gt = read_memmap(fpath_mmap_gt, (1, height, width), np.uint8)
            gt = gt.astype(int)
            if self.cache:
                self.gt_cache[imid] = gt

        assert len(gt.shape) == 2, "GT shape != 2"
        assert img.shape[0] == gt.shape[0], "GT shape mismatches!"
        assert img.shape[1] == gt.shape[1], "GT shape mismatches!"

        if self.aug is not None:
            auged = self.apply_augmentation(img, gt)
            img, gt = self.tensorize_img_gt(
                auged["image"], auged["mask"]
            )
        else:
            img, gt = self.tensorize_img_gt(img, gt)
        
        bands_np = np.array(self.bands) - 1
        img = img[bands_np, :, :]

        return img, gt


    def __len__(self):
        return self.n_samples

# %% END
