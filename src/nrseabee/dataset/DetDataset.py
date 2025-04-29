# %% LIB
# ref: https://github.com/facebookresearch/detectron2/issues/1885 
from typing import List, MutableMapping, Sequence, Callable, Optional
from math import ceil
from collections import defaultdict
import warnings
from pathlib import Path

import numpy as np
from PIL import Image

import torch
from torch.utils.data import Dataset
import torchvision.transforms as T
from torch.utils.data import Sampler
import random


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
        Image.MAX_IMAGE_PIXELS = 1e10  # Allow importing large images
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


class WeightedSampler(Sampler):
    def __init__(self, dataset):
        """
        Weighted sampler for a dataset.
        Args:
            dataset (Dataset): The dataset object with class indices and weights.
        """
        self.dataset = dataset
        self.class_weights = dataset.class_weights

    def __iter__(self):
        """
        Generate balanced indices for the dataset using class weights.
        """
        indices = []
        for _ in range(len(self.dataset.dataset_dicts)):
            # Randomly choose a class or background based on weights
            class_choice = random.choices(
                list(self.class_weights.keys()),
                weights=list(self.class_weights.values()),
                k=1
            )[0]

            # Sample an index for the chosen class or background
            if class_choice == 'background':
                indices.append(random.choice(self.dataset.no_object_indices))
            else:
                indices.append(random.choice(self.dataset.class_indices[class_choice]))
        return iter(indices)

    def __len__(self):
        """
        Return the total number of samples.
        """
        return len(self.dataset.dataset_dicts)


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
            self.skip_empty = cfg.TRAIN.SKIP_EMPTY
            n_coco_repetitions = cfg.DATASET.TRAIN.N_REPETITIONS
            if n_coco_repetitions is not None:
                # N_REPETITIONS now contains the number of times we should repeat loading each coco file
                tmp_fpaths_coco = []
                tmp_dpaths = []
                for ix in range(len(self.fpaths_coco)):
                    for ii in range(n_coco_repetitions[ix]):
                        tmp_fpaths_coco.append(self.fpaths_coco[ix])
                        tmp_dpaths.append(self.dpaths_img[ix])
                self.fpaths_coco = tmp_fpaths_coco
                self.dpaths_img = [Path(_) for _ in tmp_dpaths]
        elif mode == "val":
            self.dpaths_img = [Path(_) for _ in cfg.DATASET.VAL.DPATHS_IMG]
            self.fpaths_coco = cfg.DATASET.VAL.FPATHS_COCO
            self.skip_empty = cfg.VAL.SKIP_EMPTY
        else:
            self.dpaths_img = [Path(_) for _ in cfg.DATASET.TEST.DPATHS_IMG]
            self.fpaths_coco = cfg.DATASET.TEST.FPATHS_COCO
            self.skip_empty = False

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

        if not self.all_categories:
            self.all_categories = ['category_id']  # The list of all tasks; if not provided, set it to this obligatory one

        self.make_dataset_dicts()

        self.object_indices = []  # Indices of images with objects
        self.no_object_indices = []  # Indices of images without objects
        self.class_indices = defaultdict(list)  # Indices grouped by object classes

        # Iterate over dataset_dicts to populate these variables
        for idx, dataset_dict in enumerate(self.dataset_dicts):
            if len(dataset_dict["annotations"]) > 0:
                self.object_indices.append(idx)  # Add to object indices
                # Group images by their object classes
                for ann in dataset_dict["annotations"]:
                    self.class_indices[ann["category_id"]].append(idx)
            else:
                self.no_object_indices.append(idx)  # Add to no-object indices

    def make_dataset_dicts(self):
        print("creating dataset_dicts...")
        dataset_dicts = []
        for i, coco in enumerate(self.cocos):
            if self.skip_empty:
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

                    obj = {k: anno[k] for k in self.all_categories if k in anno}
                    if "iscrowd" in anno:
                        obj["iscrowd"] = anno["iscrowd"]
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

    def compute_class_weights(self, alpha=1.0, fixed_background_p=-1):
        """
        Compute weights for each class and background using an alpha exponent.
        Args:
            alpha (float): Controls the degree of balancing.
                          alpha=1.0 gives standard class-frequency weighted sampling,
                          alpha=0 gives class-uniform sampling,
        """
        self.class_weights = {
            class_id: (len(indices) / self.n_imgs) ** alpha
            for class_id, indices in self.class_indices.items()
        }

        # Add background (no-object-images) weight
        if fixed_background_p >= 0:
            self.class_weights['background'] = sum(self.class_weights.values()) / (1/fixed_background_p - 1)
        else:
            self.class_weights['background'] = (len(self.no_object_indices) / self.n_imgs) ** alpha

        # Normalize weights, as they do not naturally sum to one
        total_weight = sum(self.class_weights.values())
        self.class_weights = {class_id: weight / total_weight for class_id, weight in self.class_weights.items()}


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
    def __init__(self, cfg: MutableMapping, aug: Optional[Sequence[Callable]]=None, mode="train", cache=False, use_half_precision=False, **kwargs):
        super().__init__(cfg, mode, **kwargs)
        self.aug = aug
        self.pre_norm = False
        self.use_half_precision = use_half_precision
        # self.pre_norm = cfg.TRAIN.PRE_NORM

        self.cache = cache
        self.img_cache_ = {}  # TODO: Make sure this works in the multi-worker case!

        self.normalize = T.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)) # torchvision.transform takes in PIL or tensor, RGB

    def tensorize_img(self, img: np.uint8):
        img = (np.float32(img) / 255.).transpose((2,0,1))#C,H,W
        if self.pre_norm:
            img = self.normalize(torch.from_numpy(img.copy()))
        else:
            img = torch.from_numpy(img.copy())
        return img

    def __len__(self):
        return self.n_imgs

    def __getitem__(self, idx):
        dataset_dict = self.dataset_dicts[idx]

        bboxes = torch.as_tensor([ann["bbox"] for ann in dataset_dict["annotations"]]).reshape(-1,4)
        labels = [ann["category_id"] for ann in dataset_dict["annotations"]]

        fn = self.dataset_dicts[idx]["fpath_img"]
        if fn in self.img_cache_.keys():
            img = self.img_cache_[fn]
        else:
            img = read_image_to_rgb_numpy(fn)
            if self.cache:
                self.img_cache_[fn] = img

        img_h, img_w = img.shape[:2]
        assert dataset_dict["height"] == img_h and dataset_dict["width"] == img_w

        xmin, ymin, w, h = bboxes.split(1, dim=-1)
        xmax = xmin + (w - 1)
        ymax = ymin + (h - 1)
        bboxes = torch.cat((xmin.clamp(min=0), ymin.clamp(min=0), xmax.clamp(max=img_w), ymax.clamp(max=img_h)), dim=-1).tolist()# XYXY

        target = {}
        if self.aug is not None:
            auged = self.aug(image=img, bboxes=bboxes, labels=labels)
            auged_img = self.tensorize_img(auged["image"])
            if len(auged["bboxes"]) >= 1:
                target["boxes"] = torch.as_tensor(auged["bboxes"]).reshape(-1, 4)
                target["labels"] = torch.as_tensor(auged["labels"])
            else:
                target["boxes"] = torch.FloatTensor(np.zeros((0, 4)))
                target["labels"] = torch.LongTensor(np.zeros(0))
        else:
            auged_img = self.tensorize_img(img)
            target["boxes"] = torch.as_tensor(bboxes).reshape(-1,4)
            target["labels"] = torch.as_tensor(labels)

        if self.use_half_precision:
            auged_img = auged_img.half()

        return auged_img, target


class MultitaskDetDataset(DetDataset):
    '''
    Extends the DetDataset so as to handle multiple tasks per detection. TODO: Add fuller description.
     multitask_category_id_names | e.g. ['category_sub1_id', 'category_sub2_id']
    '''
    def __init__(self, cfg: MutableMapping, aug: Optional[Sequence[Callable]]=None, mode="train", cache=False, **kwargs):
        self.all_categories = ['category_id']  # Start with the obligatory one, then ..
        multitask_category_id_names = kwargs.pop('multitask_category_id_names')
        if multitask_category_id_names:
            self.all_categories.extend(multitask_category_id_names)  # .. add the additional tasks
        super().__init__(cfg, aug, mode, cache, **kwargs)

    def get_subtask_category_names(self, task_name):
        # Note: 1) Not sorting by id, assuming sorted already in input coco file, 2) assuming identical subtask categories in all cocos
        return [cat['name'] for cat in self.cocos[0].dataset[task_name]]

    def __getitem__(self, idx):
        dataset_dict = self.dataset_dicts[idx]

        bboxes = torch.as_tensor([ann["bbox"] for ann in dataset_dict["annotations"]]).reshape(-1, 4)
        labels = [[ann[k] for k in self.all_categories] for ann in dataset_dict["annotations"]]  # Extract all labels for all tasks

        fn = self.dataset_dicts[idx]["fpath_img"]
        if fn in self.img_cache_.keys():
            img = self.img_cache_[fn]
        else:
            img = read_image_to_rgb_numpy(fn)
            if self.cache:
                self.img_cache_[fn] = img

        img_h, img_w = img.shape[:2]
        assert dataset_dict["height"] == img_h and dataset_dict["width"] == img_w

        xmin, ymin, w, h = bboxes.split(1, dim=-1)
        xmax = xmin + (w - 1)
        ymax = ymin + (h - 1)
        bboxes = torch.cat((xmin.clamp(min=0), ymin.clamp(min=0), xmax.clamp(max=img_w), ymax.clamp(max=img_h)), dim=-1).tolist()# XYXY

        target = {}
        if self.aug is not None:
            auged = self.aug(image=img, bboxes=bboxes, labels=labels)
            auged_img = self.tensorize_img(auged["image"])
            if len(auged["bboxes"]) >= 1:
                target["boxes"] = torch.as_tensor(auged["bboxes"]).reshape(-1, 4)
                target["labels"] = torch.as_tensor(auged["labels"])
            else:
                target["boxes"] = torch.FloatTensor(np.zeros((0, 4)))
                target["labels"] = torch.LongTensor(np.zeros((0, len(self.all_categories))))  # Ensure we have an empty element for each task
        else:
            auged_img = self.tensorize_img(img)
            target["boxes"] = torch.as_tensor(bboxes).reshape(-1,4)
            target["labels"] = torch.as_tensor(labels)

        if self.use_half_precision:
            auged_img = auged_img.half()

        return auged_img, target
