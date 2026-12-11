from typing import Sequence, Callable, Optional
from pathlib import Path

import numpy as np

import torch
from torch.utils.data import Dataset

from nrseabee.utils.util_io import read_memmap

class SegDataset(Dataset):
    '''
    Segmentation dataset for training and validation.

    Handles three modes via constructor arguments:
    - Random crop (crop_size given): picks a random subarea, crops a random
      patch that contains at least one annotated pixel, then applies aug.
    - Sliding-window tiling (use_sliding_window_for_dataset_iter=True):
      deterministic non-overlapping tiles over all subareas.
    - Full image (neither): returns the full image, optionally augmented.

    Memmaps are always opened once at init (cheap file-backed views).
    cache=True additionally copies the data into RAM.
    '''
    def __init__(
        self,
        datasetinfo: dict,
        img_ids: Sequence[str],
        n_samples: int,
        ignore_index: int = 255,
        aug: Optional[Sequence[Callable]] = None,
        cache: bool = False,
        crop_size: Optional[Sequence[int]] = None,
        sample_subarea_by: str = "uniform",
        norm_mean: Optional[Sequence[float]] = None,
        norm_std: Optional[Sequence[float]] = None,
        use_sliding_window_for_dataset_iter: bool = False,
        tile_size: Optional[Sequence[int]] = None,
    ) -> None:
        '''
        datasetinfo: dataset configuration dict
        img_ids: sequence of subarea IDs to sample from
        n_samples: number of samples per epoch (ignored in sliding-window mode)
        ignore_index: label value to ignore during training
        aug: albumentations pipeline (should NOT contain RandomCrop)
        cache: copy memmaps into RAM at init for faster access
        crop_size: (height, width) for random cropping; None to skip
        sample_subarea_by: how to weight subareas when sampling crops;
            "uniform" (default) is implemented.
        norm_mean: list of per-band means for normalization
        norm_std: list of per-band stds for normalization
        use_sliding_window_for_dataset_iter: deterministic tiling mode
        tile_size: (height, width) per tile; required when tiling
        '''
        self.datasetinfo = datasetinfo
        self.img_ids = list(img_ids)
        self.n_samples = n_samples
        self.ignore_index = ignore_index
        self.mean = torch.tensor(norm_mean, dtype=torch.float32).reshape(-1, 1, 1)
        self.std = torch.tensor(norm_std, dtype=torch.float32).reshape(-1, 1, 1)
        self.aug = aug

        self.n_bands = datasetinfo.get("n_bands")

        self.crop_h = crop_size[0] if crop_size else None
        self.crop_w = crop_size[1] if crop_size else None

        root = datasetinfo.get("root")
        fpaths_img = {
            imid: Path(root) / datasetinfo.images[imid].mmap_path if root else Path(datasetinfo.images[imid].mmap_path)
            for imid in self.img_ids
        }
        fpaths_gt = {
            imid: Path(root) / datasetinfo.images[imid].mmap_annotation_path if root else Path(datasetinfo.images[imid].mmap_annotation_path)
            for imid in self.img_ids
        }

        # Always open memmaps at init (lightweight file-backed views).
        # With cache=True, copy into RAM for faster repeated access.
        self.img_data = {}
        self.gt_data = {}
        for imid in self.img_ids:
            h = datasetinfo.images[imid].height
            w = datasetinfo.images[imid].width
            img = read_memmap(fpaths_img[imid], (self.n_bands, h, w), np.float32)
            gt = read_memmap(fpaths_gt[imid], (1, h, w), np.uint8)
            if cache:
                img = img.copy()
                gt = gt.astype(int)
            self.img_data[imid] = img
            self.gt_data[imid] = gt

        if sample_subarea_by == "uniform":
            self.subarea_weights = None
        else:
            raise ValueError(f"Unknown sample_subarea_by: {sample_subarea_by!r}")

        if use_sliding_window_for_dataset_iter:
            tile_h, tile_w = tile_size
            self.tile_h, self.tile_w = tile_h, tile_w
            # `max(dim - tile, 0) + 1` keeps the start range non-empty when a
            # subarea is smaller than the tile in some axis: it then emits one
            # tile at 0 (padded to tile size in __getitem__) instead of being
            # silently dropped. For at-least-tile-sized subareas this equals the
            # plain `dim - tile + 1` bound, so tiling is unchanged. Same clamp as
            # _random_crop below.
            self.tiles = [
                (imid, y, x)
                for imid in self.img_ids
                for y in range(0, max(datasetinfo.images[imid].height - tile_h, 0) + 1, tile_h)
                for x in range(0, max(datasetinfo.images[imid].width  - tile_w, 0) + 1, tile_w)
            ]
        else:
            self.tiles = None

    def _random_crop(self, imid):
        h = self.datasetinfo.images[imid].height
        w = self.datasetinfo.images[imid].width
        gt_data = self.gt_data[imid]
        # If a subarea is smaller than the crop in some axis, the start position
        # collapses to 0 there and the slice yields fewer rows/cols than the crop;
        # we pad up to crop size afterwards so every sample has identical shape
        # (required to stack a batch). Normal-sized subareas take the same path
        # with no padding, so behaviour there is unchanged.
        y_high = max(h - self.crop_h, 0) + 1
        x_high = max(w - self.crop_w, 0) + 1
        while True:
            y = np.random.randint(0, y_high)
            x = np.random.randint(0, x_high)
            gt = np.ascontiguousarray(gt_data[y:y + self.crop_h, x:x + self.crop_w])
            if not np.all(gt == self.ignore_index):
                break
        img = np.ascontiguousarray(self.img_data[imid][y:y + self.crop_h, x:x + self.crop_w])
        return self._pad_to(img, gt, self.crop_h, self.crop_w)

    def _pad_to(self, img, gt, target_h, target_w):
        # img is (H, W, C), gt is (H, W). Pad bottom/right up to the target size.
        # GT padding is ignore_index so padded pixels contribute to neither loss
        # nor metrics; img is padded with 0 to match the nodata value seen
        # elsewhere. No-op (returns inputs unchanged) when already large enough.
        pad_h = target_h - gt.shape[0]
        pad_w = target_w - gt.shape[1]
        if pad_h <= 0 and pad_w <= 0:
            return img, gt
        pad_h, pad_w = max(pad_h, 0), max(pad_w, 0)
        img = np.pad(img, ((0, pad_h), (0, pad_w), (0, 0)), constant_values=0)
        gt = np.pad(gt, ((0, pad_h), (0, pad_w)), constant_values=self.ignore_index)
        return img, gt

    def __getitem__(self, i):
        if self.tiles is not None:
            imid, y, x = self.tiles[i]
            img = self.img_data[imid][y:y + self.tile_h, x:x + self.tile_w]
            gt = self.gt_data[imid][y:y + self.tile_h, x:x + self.tile_w]
            img, gt = self._pad_to(img, gt, self.tile_h, self.tile_w)
        else:
            imid = np.random.choice(self.img_ids, p=self.subarea_weights)
            if self.crop_h is not None:
                img, gt = self._random_crop(imid)
            else:
                img = self.img_data[imid]
                gt = self.gt_data[imid]

            if self.aug is not None:
                auged = self.aug(image=img, mask=gt)
                img, gt = auged["image"], auged["mask"]

        # HWC numpy -> CHW tensor, normalize model-band-order bands
        img = torch.from_numpy(img.transpose(2, 0, 1).copy()).float()
        img = (img - self.mean) / self.std
        gt = torch.as_tensor(gt.copy(), dtype=torch.long)
        return img, gt

    def __len__(self):
        return len(self.tiles) if self.tiles is not None else self.n_samples
