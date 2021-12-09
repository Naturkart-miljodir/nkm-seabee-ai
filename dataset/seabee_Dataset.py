# %% LIB
import os
import random

import numpy as np
from PIL import Image
import rasterio
# import cv2
# from osgeo import gdal
# import skimage.io as io
# from skimage import exposure

import torch
from torch.utils.data import Dataset
import torchvision.transforms as T
import albumentations as A
# from albumentations import (Compose, RandomSizedCrop, HorizontalFlip, VerticalFlip, RandomRotate90, ShiftScaleRotate, Transpose, CoarseDropout, MedianBlur) # ChannelShuffle, CenterCrop, Blur, HueSaturationValue, CLAHE, RandomBrightness, RandomResizedCrop, RandomContrast, ElasticTransform, PadIfNeeded, GridDistortion)

# %% BASE DATASET 
class BaseSegmDataset(Dataset):
    def __init__(self, fpath_txt, opt, aug=None, **kwargs):
        '''
        opt: cfg.TRAIN
        aug: A.Compose()
        Assume: image uint8
        "'''
        self.parse_input_list(fpath_txt, **kwargs)
        self.size = opt.SIZE
        self.n_samples = opt.N_SAMPLES

        self.pre_norm = opt.PRE_NORM
        # if self.pre_norm:
            # mean = [123.675, 116.28, 103.53] # RGB
            # std = [58.395, 57.120, 57.375]
        self.normalize = T.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)) # torchvision.transform takes in PIL or tensor, RGB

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
        auged = self.aug(image=img, mask=gt)
        return auged

    # def normalize(self, img):
        # # self.normalize = A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)) # takes care of max_value=255
        # # return self.normalize(img)
        # img = (img-mean)/std
        # return img

    def tensorize_img_gt(self, img, gt):
        "normalize if true & C==3"
        # img = (np.float32(img) / (255.0 if img.dtype==np.uint8 else 1)).transpose((2,0,1))
        img = (np.float32(img) / 255.).transpose((2,0,1))#C,H,W
        if self.pre_norm and img.shape[0]==3:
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
    def __init__(self, dpath_img, dpath_gt, fpath_txt, opt, aug=None, cache=True, **kwargs):
        super().__init__(fpath_txt, opt, aug, **kwargs) # init: self.list_img, n_samples, size, normalize, n_imgs
        self.dpath_img = dpath_img
        self.dpath_gt = dpath_gt
        self.bands = opt.BANDS

        self.cache = cache
        if self.cache:
            self.img_cache_ = {}
            self.gt_cache_ = {}

    def __getitem__(self, i):
        idx = random.choice(np.arange(self.n_imgs))

        if idx in self.img_cache_.keys():
            img = self.img_cache_[idx]
        else:
            fpath_img = os.path.join(self.dpath_img, self.list_img[idx])
            # fpath_gt = os.path.join(self.dpath_gt, self.list_img[idx])
            fpath_gt = os.path.join(self.dpath_gt, os.path.splitext(self.list_img[idx])[0]+".png")

            # ds=gdal.Open(fpath_img, gdal.GA_ReadOnly) # ds.RasterCount -> 8 bands
            # img =np.take((np.moveaxis(ds.ReadAsArray(), 0, -1)), self.chIDs, axis=2)
            # img = np.asarray(Image.open(fpath_img).convert("RGB"))
            ds = rasterio.open(fpath_img)
            img = np.dstack(([ds.read(_) for _ in self.bands]))
            if self.cache:
                self.img_cache_[idx] = img

        if idx in self.gt_cache_.keys():
            gt = self.gt_cache_[idx]
        else:
            gt = np.asarray(Image.open(fpath_gt), dtype=np.uint8)
            assert(len(gt.shape) == 2), "GT shape != 2"
            assert(img.shape[0] == gt.shape[0]), "GT shape mismatches!"
            assert(img.shape[1] == gt.shape[1]), "GT shape mismatches!"
            if self.cache:
                self.gt_cache_[idx] = gt

        if self.aug is not None:
            auged = super().apply_augmentation(img, gt) # -> "image": uint8
            img, gt = super().tensorize_img_gt(auged["image"], auged["mask"])
        else:
            img, gt = super().tensorize_img_gt(img, gt)
        return img, gt

    def __len__(self):
        return self.n_samples

# %% TRY DATASET
# fpath_img="/home/yil/Data/seabee/oslofjord/images/ne_akeroya_5cm_area_1.png"
# img=Image.open("/home/yil/Data/seabee/oslofjord/images/ne_akeroya_5cm_area_1.png").convert("RGB")
# gt=np.asarray(Image.open("/home/yil/Data/seabee/oslofjord/masks/ne_akeroya_5cm_area_1.png"))

# import matplotlib.pyplot as plt
# def visualize(im_t, gt_t):
    # fig, axs = plt.subplots(1,2, figsize=(10,5))
    # axs[0].imshow(im_t.numpy().transpose((1,2,0)))
    # axs[1].imshow(gt_t.numpy())
    # plt.tight_layout()
    # plt.show()

# aug = A.Compose([
    # # A.RandomSizedCrop(height=size[0], width=size[1], p=1.0),
    # A.RandomCrop(height=cfg.TRAIN.SIZE[0], width=cfg.TRAIN.SIZE[1], p=1.0),
    # A.VerticalFlip(p=0.5),
    # A.HorizontalFlip(p=0.5),
    # A.RandomRotate90(p=0.5),
    # A.Transpose(p=0.5),
    # A.ShiftScaleRotate(p=0.2, rotate_limit=10, scale_limit=0.1),
    # A.MedianBlur(p=0.2),
    # A.CoarseDropout(p=0.2)
# ])
# auged = aug(image=img)
# img_auged=auged["image"]
# img_auged.dtype
# plt.imshow(img_auged)
# plt.show()

# fpath_txt = os.path.join("/home/yil/Data/seabee/oslofjord/output/202162114/", cfg.DATASET.LIST_TRAIN)

# # a = BaseSegmDataset(fpath_txt=fpath_txt, aug=aug, opt=cfg.TRAIN) 
# cfg.TRAIN.PRE_NORM=False
# cfg.TRAIN.PRE_NORM=True
# b = TrainSegmDataset(dpath_img=cfg.DATASET.DPATH_IMG, dpath_gt = cfg.DATASET.DPATH_GT, fpath_txt=fpath_txt, opt=cfg.TRAIN, aug=aug)
# im_t, gt_t = next(iter(b))
# visualize(im_t, gt_t)

# %% END
