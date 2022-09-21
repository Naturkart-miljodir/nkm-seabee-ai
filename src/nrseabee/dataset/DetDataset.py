# %% LIB
# ref: https://github.com/facebookresearch/detectron2/issues/1885 
from typing import List, MutableMapping, Sequence, Callable, Optional
import itertools
import math
from math import ceil
from collections import defaultdict
import warnings
import os
import random
from pathlib import Path

import numpy as np
from PIL import Image
from matplotlib import pyplot as plt
from tabulate import tabulate

import torch
from torch.utils.data import Dataset
import torchvision.transforms as T


# %% FUNC
def collate_fn(batch):
    return tuple(zip(*batch))

def read_image_to_rgb_numpy(fpath):
    '''
    Convert PIL image to numpy array of RGB format. Expand the last dimension if the input is greyscale.
    Return:
        img: np.uint8, (H,W,3)

    References:
        https://github.com/facebookresearch/detectron2/blob/b675879664a58546adaa99420e78abac09458dde/detectron2/data/detection_utils.py#L60
    '''
    with open(fpath, "rb") as f:
        img = Image.open(f)
        img = _apply_exif_orientation(img)
        img = np.asarray(img.convert("RGB"))
        if len(img.shape) <= 2:
            img = np.expand_dims(img, -1)
        return img

def _apply_exif_orientation(image):
    _EXIF_ORIENT = 274
    """
    Applies the exif orientation correctly.
    This code exists per the bug:
      https://github.com/python-pillow/Pillow/issues/3973
    with the function `ImageOps.exif_transpose`. The Pillow source raises errors with
    various methods, especially `tobytes`
    Function based on:
      https://github.com/wkentaro/labelme/blob/v4.5.4/labelme/utils/image.py#L59
      https://github.com/python-pillow/Pillow/blob/7.1.2/src/PIL/ImageOps.py#L527
    Args:
        image (PIL.Image): a PIL image
    Returns:
        (PIL.Image): the PIL image with exif orientation applied, if applicable
    """
    if not hasattr(image, "getexif"):
        return image

    try:
        exif = image.getexif()
    except Exception:
        exif = None

    if exif is None:
        return image

    orientation = exif.get(_EXIF_ORIENT)

    method = {
        2: Image.FLIP_LEFT_RIGHT,
        3: Image.ROTATE_180,
        4: Image.FLIP_TOP_BOTTOM,
        5: Image.TRANSPOSE,
        6: Image.ROTATE_270,
        7: Image.TRANSVERSE,
        8: Image.ROTATE_90,
    }.get(orientation)

    if method is not None:
        return image.transpose(method)
    return image


# %% BASE DATASET 
class BaseDetDataset(Dataset):
    def __init__(self, cfg: MutableMapping, mode: str="train") -> None:
    # def __init__(self, fpaths_coco: List[str], dpaths_img: List[str], classes: List[str], opt: MutableMapping) -> None:
        '''
        Create a combined dataset list from (multiple) COCO files.

        Args:
            cfg:

        Return:
            datasets: list[dict], each dict contains information about one image.  "fpath_img", "height", "width", "img_id", "annotations": {"bbox" (XYWH), "category_id", "segmentation"}, similar to detectron2's dataset format.
            N.B. category_id: it ensures [1, N]

        Ref:
            https://github.com/facebookresearch/detectron2/blob/main/detectron2/data/datasets/coco.py
        '''
        from pycocotools.coco import COCO

        if mode == "train":
            self.dpaths_img = [Path(_) for _ in cfg.DATASET.TRAIN.DPATHS_IMG]
            self.fpaths_coco = cfg.DATASET.TRAIN.FPATHS_COCO
        elif mode == "val":
            self.dpaths_img = [Path(_) for _ in cfg.DATASET.VAL.DPATHS_IMG]
            self.fpaths_coco = cfg.DATASET.VAL.FPATHS_COCO
        else:
            self.dpaths_img = [Path(_) for _ in cfg.DATASET.TEST.DPATHS_IMG]
            self.fpaths_coco = cfg.DATASET.TEST.FPATHS_COCO

        self.classes = cfg.DATASET.CLASSES
        self.cocos = [COCO(_) for _ in self.fpaths_coco]
        self.id_map = None
        self.mode = mode
        dict_catId = defaultdict(str)

        for i, coco in enumerate(self.cocos):
            for cat in coco.dataset["categories"]:
                if dict_catId[cat["id"]] == cat["name"]:
                    break
                elif not dict_catId[cat["id"]]:
                    dict_catId[cat["id"]] = cat["name"]
                else:
                    raise ValueError(f"Found different category names for the same catId. Check {fpaths_coco[i]}!")
        assert len(dict_catId) == len(self.classes), "The number of classes mismatches what's in the configure yaml file! Make sure the yaml file contains ALL classes present in your coco files."
        self.dict_catId = {k: dict_catId[k] for k in sorted(dict_catId)}

        cat_ids = list(self.dict_catId.keys())
        if not (min(cat_ids) == 1 and max(cat_ids) == len(cat_ids)):
            warnings.warn(" Category ids in annotations are not in [1, #categories]! A mapping is applied.")
            self.id_map = {v: i for i, v in enumerate(cat_ids, 1)}
            self.dict_catId = {self.id_map[k]: v for k, v in self.dict_catId.items()}
            self.dict_catId = {k: dict_catId[k] for k in sorted(dict_catId)}

        self.make_dataset_dicts()

    def make_dataset_dicts(self):
        print("creating dataset_dicts...")
        dataset_dicts = []
        for i, coco in enumerate(self.cocos):
            if self.mode != 'test':
                # ALWAYS remove no obj. when not inference mode (no loss)
                imgIds = list(set([_["image_id"] for _ in coco.dataset["annotations"]]))
                if len(imgIds) != len(coco.getImgIds()):
                    warnings.warn(f"{self.fpaths_coco[i]} contains image without any object! They will be removed!")

                imgs = coco.loadImgs(imgIds)
                anns = [coco.imgToAnns[_] for _ in imgIds]
            else:
                imgs = coco.loadImgs(coco.getImgIds())
                anns = [coco.imgToAnns[_] for _ in coco.getImgIds()]

            # check valid_anns:
            num_valid_anns = sum([len(_) for _ in anns])
            num_anns = len(coco.anns)
            if num_valid_anns < num_anns:
                warnings.warn(f"{self.fpaths_coco[i]} contains {num_anns} annotations, but only {num_valid_anns} of them match to images in the file.")

            for dict_img, list_ann in zip(imgs, anns):
                record = {}
                record["fpath_img"] = str(self.dpaths_img[i] / dict_img["file_name"])
                record["height"] = dict_img["height"]
                record["width"] = dict_img["width"]

                objs = []
                for anno in list_ann:
                    assert anno["image_id"] == dict_img["id"], f"image_id in annotation mismatch. {self.fpaths_coco[i]} is buggy!"
                    assert anno.get("ignore", 0) == 0, '"ignore" in COCO json file is not supported.'

                    obj = {k: anno[k] for k in ["category_id", "iscrowd"] if k in anno}
                    obj["bbox"] = [ceil(_) for _ in anno["bbox"] if "bbox" in anno]

                    if "bbox" in obj and len(obj["bbox"]) == 0:
                        img_id = dict_img["id"]
                        raise ValueError(f"One annotation of image {img_id} in {self.fpaths_coco[i]} contains empty 'bbox' value! ")

                    if self.id_map:
                        ann_catId = obj["category_id"]
                        try:
                            obj["category_id"] = self.id_map[ann_catId]
                        except KeyError as e:
                            raise KeyError(f"Encountered category_id={ann_catId} but this id does not exist in 'categories' of the json file.") from e
                    objs.append(obj)

                record["annotations"] = objs
                dataset_dicts.append(record)
        print("dataset_dicts created!")

        self.dataset_dicts = dataset_dicts
        self.n_imgs = len(self.dataset_dicts)

# %% TRAIN DATASET
class DetDataset(BaseDetDataset):
    '''
    Read images and get augumented samples with bboxes.

    Args:
        cfg: CfgNode
        aug: A.Compose
    Return:
        input: {"img", "instances": [{"bbox", "catId"}]}

	images: (B, C, H, W), [0,1], tensor
        targets: [{"bboxes": FloatTensor[N, 4], XYXY, "labels": Int64Tensor[N]}]
    '''
    def __init__(self, cfg: MutableMapping, aug: Optional[Sequence[Callable]]=None, mode="train", cache=True, **kwargs):
        super().__init__(cfg, mode, **kwargs)
        self.aug = aug
        self.pre_norm = cfg.TRAIN.PRE_NORM
        if mode == 'train':
            self.n_samples = cfg.TRAIN.N_SAMPLES
        elif mode =='val':
            self.n_samples = cfg.VAL.N_SAMPLES
        elif mode =='test':
            self.n_samples = cfg.TEST.N_SAMPLES
        else:
            raise ValueError('mode has to be "train", or "val"')


        self.cache = cache
        if self.cache:
            self.img_cache_ = {}

        if cfg.MODEL.PRETRAINED:
            self.normalize = T.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)) # torchvision.transform takes in PIL or tensor, RGB

    def tensorize_img(self, img: np.uint8):
        img = (np.float32(img) / 255.).transpose((2,0,1))#C,H,W
        if self.pre_norm:
            img = self.normalize(torch.from_numpy(img.copy()))
        else:
            img = torch.from_numpy(img.copy())
        return img

    def __len__(self):
        return self.n_samples

    def __getitem__(self, idx):
        flag_repeat = True # TODO N.B!! infinite if no object. Empyt images removed automatically
        while flag_repeat:
            idx = random.choice(np.arange(self.n_imgs))
            dataset_dict = self.dataset_dicts[idx]

            bboxes = torch.as_tensor([_["bbox"] for _ in dataset_dict["annotations"]]).reshape(-1,4)
            labels = [_["category_id"] for _ in dataset_dict["annotations"]]

            if idx in self.img_cache_.keys():
                img = self.img_cache_[idx]
            else:
                img = read_image_to_rgb_numpy(self.dataset_dicts[idx]["fpath_img"])
                if self.cache:
                    self.img_cache_[idx] = img

            img_h, img_w = img.shape[:2]
            assert dataset_dict["height"] == img_h and dataset_dict["width"] == img_w

            xmin, ymin, w, h = bboxes.split(1, dim=-1)
            xmax = xmin + (w - 1)
            ymax = ymin + (h - 1)
            bboxes = torch.cat((xmin.clamp(min=0), ymin.clamp(min=0), xmax.clamp(max=img_w), ymax.clamp(max=img_h)), dim=-1).tolist()# XYXY

            target = {}
            if self.aug is not None:
                auged = self.aug(image=img, bboxes=bboxes, labels=labels)
                if len(auged["bboxes"]) >= 1:
                    flag_repeat = False
                    auged_img = self.tensorize_img(auged["image"])
                    target["boxes"] = torch.as_tensor(auged["bboxes"]).reshape(-1,4)
                    target["labels"] = torch.as_tensor(auged["labels"])
            else:
                flag_repeat = False
                auged_img = self.tensorize_img(img)
                target["boxes"] = torch.as_tensor(bboxes).reshape(-1,4)
                target["labels"] = torch.as_tensor(labels)

        return auged_img, target
