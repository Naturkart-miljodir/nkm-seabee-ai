import itertools
import os
import random
from pathlib import Path

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from rasterio.shutil import copy as rio_copy
import scipy.signal as signal
import scipy.stats
import torch
import torch.backends.cudnn as cudnn

from nrseabee.seg_defaults import VALID_MODEL_NAMES


def random_seed(seed_value, deterministic=False):
    '''if multi-process data loading, use worker_init_fn in DataLoader,
    ref: https://pytorch.org/docs/stable/notes/randomness.html
    '''
    np.random.seed(seed_value)
    random.seed(seed_value)
    torch.manual_seed(seed_value)  # seeds CPU + all CUDA devices
    cudnn.deterministic = True
    cudnn.benchmark = False
    if deterministic:
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        torch.use_deterministic_algorithms(True, warn_only=True)
    else:
        torch.use_deterministic_algorithms(False)


def mahalanobis_distance_squared(x, mean, cov):
    L = np.linalg.cholesky(cov)
    y = scipy.linalg.solve_triangular(L, (x - mean[np.newaxis]).T, lower=True)
    d = np.einsum('ij,ij->j', y, y)
    return d

# METER
class Meter(object):
    """Computes and stores current value
    """
    def __init__(self, name, default, fmt=':f'):
        self.name = name
        self.fmt = fmt
        self.default = default
        # self.history = [default]
        self.reset()

    def reset(self):
        self.val = self.default
        # self.history = [self.default]
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        # self.history.append(val)
        self.count += n

    def __str__(self):
        fmtstr = '{name} {val' + self.fmt + '}'
        # fmtstr = '{name} {val' + self.fmt + '} ({avg' + self.fmt + '})'
        return fmtstr.format(**self.__dict__)

class ProgressMeter(object):
    def __init__(self, num_batches, meters, prefix="", suffix=""):
        self.batch_fmtstr = self._get_batch_fmtstr(num_batches)
        self.meters = meters
        self.prefix = prefix
        self.suffix = suffix

    def display(self, batch):
        entries = [self.prefix + self.batch_fmtstr.format(batch)]
        entries += [str(meter) for meter in self.meters]
        entries += [self.suffix]
        print('\t'.join(entries))

    def _get_batch_fmtstr(self, num_batches):
        num_digits = len(str(num_batches // 1))
        fmt = '{:' + str(num_digits) + 'd}'
        return '[' + fmt + '/' + fmt.format(num_batches) + ']'

class AverageMeter(object):
    """Computes and stores the average and current value
    https://github.com/pytorch/examples/blob/master/imagenet/main.py#L199
    """
    def __init__(self, name, fmt=':f'):
        self.name = name
        self.fmt = fmt
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count

    def __str__(self):
        fmtstr = '{name} {avg' + self.fmt + '}'
        return fmtstr.format(**self.__dict__)

class Np_AverageMeter(object):
    """Computes and stores the average and current value
    https://github.com/pytorch/examples/blob/master/imagenet/main.py#L199
    N.B: each update np.array must be same shape

    """
    def __init__(self, name, classes, fmt=":f"):
        self.name = name
        self.classes = classes
        self.fmt = fmt
        self.len = len(classes)
        self.reset()

    def reset(self):
        self.val = np.zeros((self.len,))
        self.avg = np.zeros((self.len,))
        self.sum = np.zeros((self.len,))
        self.count = 0

    def update(self, val, n=1):
        assert(len(val) == len(self.classes)), "value length does not equal n_classes"
        self.val = val.astype(np.float)
        self.sum += val
        self.count += n
        self.avg = self.sum / self.count#TODO fix: nan+1 -> nan, change sum into append as 2nd axis numpy

    def __str__(self):
        dict_print={key: value for key, value in zip(self.classes, self.avg)}
        print_str= ", ".join(('{}: {' + self.fmt + '}').format(k, v) for k, v in dict_print.items())
        # fmtstr = '{name} {avg}'
        # fmtstr = '{name} {val' + self.fmt + '} ({avg' + self.fmt + '})'
        # return fmtstr.format(**self.__dict__)
        return print_str


def get_level_targets(targets, indices_level, ignore_index):
    if indices_level is None:
        return targets

    targets_level = targets - indices_level.min()
    targets_level[targets_level < 0] = ignore_index
    targets_level[targets_level > 
                  (indices_level.max()-indices_level.min())] = ignore_index
    targets_level[targets == ignore_index] = ignore_index

    return targets_level

def get_targets_in_levels(targets, class_map, ignore_index):
    targets = targets.int()
    ind_valid = torch.where(targets != ignore_index)
    targets_level = torch.full_like(targets, 
                                fill_value=ignore_index, 
                                dtype=torch.int16,
                                device=targets.device)

    targets_level[ind_valid] = class_map[targets[ind_valid]]
    return targets_level

def make_class_map(criterion, n_classes_all, ignore_index):
    if not hasattr(criterion, "class_hier_mat"):
        class_map = np.arange(n_classes_all).astype(np.int16)
        return class_map

    cl_hier_mat = criterion.class_hier_mat

    # Make class map array
    indices_all_levels = [criterion.ind_lev1.cpu().numpy(), 
                          criterion.ind_lev2.cpu().numpy(), 
                          criterion.ind_lev3.cpu().numpy()]
    
    class_map = np.zeros((3, n_classes_all)).astype(np.int16) + ignore_index

    for cl in range(0, n_classes_all):      
        # if cl in indices_all_levels[lev]:
        for lev in range(0, 3):
            indices = indices_all_levels[lev]
            class_map[lev, cl] = (cl_hier_mat[indices, cl].cpu().numpy() * (indices+1)).sum()
    class_map -= 1
    class_map[class_map < 0] = ignore_index
    class_map = torch.from_numpy(class_map)

    return class_map


def get_level_indices(codes):
    """Return per-level class indices for hierarchical codes.

    L1: codes < 1000
    L2: 1000 <= codes < 100000
    L3: codes >= 100000
    """
    codes_arr = np.array(codes)
    return [
        np.where(codes_arr < 1000)[0],
        np.where((codes_arr >= 1000) & (codes_arr < 100000))[0],
        np.where(codes_arr >= 100000)[0],
    ]


def remove_helper_classes(codes, classes, ground_truths=None, predictions=None):
    # Finds level 3 helper codes like 129999, 202199, etc. and replaces them with 12, 2021, etc.
    if ground_truths is not None:       
        ground_truths = np.array(ground_truths)
    if predictions is not None:
        predictions = np.array(predictions)

    clean_codes = []
    clean_classes = []
    codes_to_remove = []
    for code in codes:
        if len(str(code)) == 4:
            if "99" in str(code):
                codes_to_remove.append((code, int(str(code)[:2])))
                continue
        else:
            if "9999" in str(code):
                codes_to_remove.append((code, int(str(code)[:2])))
                continue
            if "99" in str(code):
                codes_to_remove.append((code, int(str(code)[:4])))
                continue
        clean_codes.append(code)
        clean_classes.append(classes[codes.index(code)])

    for (code, code_replace) in codes_to_remove:
        if predictions is not None:
            # ind = np.where(predictions == code)
            # predictions[ind] = code_replace
            predictions[predictions == code] = code_replace
        if ground_truths is not None:
            # ind = np.where(ground_truths == code)
            # ground_truths[ind] = code_replace
            ground_truths[ground_truths == code] = code_replace

    return clean_codes, clean_classes, predictions, ground_truths
    
def grouper(iterable, n, fillvalue=None):
    iters = [iter(iterable)]*n
    return itertools.zip_longest(*iters, fillvalue=fillvalue)


def compute_sliding_windows(img_shape, stride, wsize):
    '''
    img_shape[0]: height
    img_shape[1]: width
    ceil((in + padding*2 -(win-1)-1) /stride)+ 1
    NB: hs, ws may not be monotonically increasing
    return: [(x,y), (x,y), ...]
    '''
    hs = np.arange(0, img_shape[0]-wsize[0], stride, dtype=int)
    ws = np.arange(0, img_shape[1]-wsize[1], stride, dtype=int)
    hs = np.append(hs, img_shape[0]-wsize[0])
    ws = np.append(ws, img_shape[1]-wsize[1])
    return [(h, w) for h in hs for w in ws]


@torch.no_grad()
def predict_one_img_merge_mode(model, img, opt, meta, device, tta=True):
    '''
    img: original large image, predict on smaller tiles and merge
    no scale version, to use scale: check older version
    opt: cfg.TEST
    '''
    n_classes = len(meta["classes"])
    mean_scr = [float(val) for val in meta["mean_scr"]]
    std_scr = [float(val) for val in meta["std_scr"]]
    pred_class = np.zeros(img.shape[:2] + (n_classes, ))
    norm_pred = np.zeros(img.shape[:2])
    h, w = opt.SIZE
    xys_all = compute_sliding_windows(img.shape[:2], stride=opt.STRIDE, wsize=(h, w))
    nof_predictions = np.zeros((img.shape[:2]))

    #Create window function
    n_c = opt.SIZE[1]
    alpha_c = opt.STRIDE / float(n_c/2)
    win_c = signal.windows.tukey(n_c, alpha_c)

    n_r = opt.SIZE[0]
    alpha_r = opt.STRIDE / float(n_r/2)
    win_r= signal.windows.tukey(n_r, alpha_r)

    win_2d = np.outer(win_r, win_c)
    win_3d = np.repeat(win_2d[:, :, np.newaxis], n_classes, axis=2)

    with torch.no_grad():
        for xys in grouper(xys_all, opt.BATCH_SIZE_PER_GPU, fillvalue=(None, None)):
            xys = [(x, y) for x, y in xys if x is not None]

            image_patches = [np.copy(img[x:x + opt.SIZE[0], y:y + opt.SIZE[1]]).transpose((2, 0, 1)) 
                             for x, y in xys]# C, H, W
            if tta:
                imgs_flip = [image_patch[:, ::-1, :]
                             for image_patch in image_patches]
                imgs_mirror = [image_patch[:, :, ::-1]
                               for image_patch in image_patches]
                image_patches = np.concatenate((image_patches,
                                                imgs_flip,
                                                imgs_mirror),
                                               axis=0)
            else:
                image_patches = np.array(image_patches)
            image_patches = torch.from_numpy(image_patches).\
                type(torch.FloatTensor).to(device=device)

            with torch.amp.autocast(device_type="cuda"):
                outs = model(image_patches)
            outs = outs.data.cpu().numpy()
            n_b = outs.shape[0]

            # original
            for out, (x, y) in zip(outs[:n_b // 3 if tta else n_b, :, :, :], xys):
                out = out.transpose((1, 2, 0))
                pred_class[x:x + w, y:y + h, :] += out * win_3d
                nof_predictions[x:x + w, y:y + h] += 1.0 * win_2d
            if tta:
                # v-flip
                for out, (x, y) in zip(outs[n_b // 3:2 * n_b // 3, :, :, :], xys):
                    out = out[:, ::-1, :]
                    out = out.transpose((1, 2, 0))
                    pred_class[x:x + w, y:y + h, :] += out * win_3d
                    nof_predictions[x:x + w, y:y + h] += 1.0 * win_2d
                # h-flip
                for out, (x, y) in zip(outs[2 * n_b // 3: n_b, :, :, :], xys):
                    out = out[:, :, ::-1]
                    out = out.transpose((1, 2, 0))
                    pred_class[x:x + w, y:y + h, :] += out * win_3d
                    nof_predictions[x:x + w, y:y + h] += 1.0 * win_2d
            del (outs)
    
    pred = np.argmax(pred_class, axis=-1)

    # Normalize pred_class once
    ind_not0 = np.where(nof_predictions != 0)
    if len(ind_not0[0]) > 0:
        pred_class[ind_not0] /= nof_predictions[ind_not0][:, np.newaxis]

    # p-value estimation
    for n_b in range(0, pred_class.shape[2]):
        ind_b = np.where(pred == n_b)
        if len(ind_b[0]) == 0:
            continue

        pred_class_b = pred_class[:, :, n_b]

        if mean_scr[n_b] != 0:
            norm_pred[ind_b] = (pred_class_b[ind_b] - mean_scr[n_b])/std_scr[n_b]
        else:
            norm_pred[ind_b] = 4

    p_value = scipy.stats.norm.sf(np.abs(norm_pred))*2
    
    # Remove nan, -inf and inf values
    p_value[np.isnan(p_value) == True] = 0
    p_value[np.isinf(p_value) == True] = 0

    return (pred, p_value) 

@torch.no_grad()
def predict_one_img_merge_mode_hier(model,
                                    img,
                                    opt,
                                    meta,
                                    indices_level,
                                    criterion,
                                    device,
                                    tta=True,
                                    buffers=None):
    '''
    img: original large image, predict on smaller tiles and merge
    no scale version, to use scale: check older version
    opt: cfg.TEST
    buffers: optional pre-allocated (pred_classes, ood_classes, nof_predictions)
             tuple for reuse across calls, avoiding repeated large allocations
    '''
    mean_scr = [float(val) for val in meta["mean_scr"]]
    std_scr = [float(val) for val in meta["std_scr"]]
    n_classes = [len(indices) for indices in indices_level]

    mean_scores = [mean_scr[sum(n_classes[:i]):sum(n_classes[:i+1])] for i in range(len(n_classes))]
    std_scores = [std_scr[sum(n_classes[:i]):sum(n_classes[:i+1])] for i in range(len(n_classes))]

    if buffers is not None:
        pred_classes, ood_classes, nof_predictions = buffers
        for arr in pred_classes + ood_classes + nof_predictions:
            arr.fill(0)
    else:
        pred_classes = [np.zeros(img.shape[:2] + (n_classes[i],), dtype=np.float32) for i in range(3)]
        ood_classes = [np.zeros(img.shape[:2] + (n_classes[i],), dtype=np.float32) for i in range(3)]
        nof_predictions = [np.zeros(img.shape[:2]) for _ in range(3)]

    h, w = opt.SIZE
    xys_all = compute_sliding_windows(img.shape[:2], stride=opt.STRIDE, wsize=(h, w))

    # Create window function
    n_c = opt.SIZE[1]
    alpha_c = opt.STRIDE / float(n_c/2)
    win_c = signal.windows.tukey(n_c, alpha_c)

    n_r = opt.SIZE[0]
    alpha_r = opt.STRIDE / float(n_r/2)
    win_r= signal.windows.tukey(n_r, alpha_r)

    win_2d = np.outer(win_r, win_c)

    with torch.no_grad():
        for xys in grouper(xys_all, opt.BATCH_SIZE_PER_GPU, fillvalue=(None, None)):
            xys = [(x, y) for x, y in xys if x is not None]

            image_patches = [np.copy(img[x:x + opt.SIZE[0], y:y + opt.SIZE[1]]).transpose((2, 0, 1)) for x, y in xys]# C, H, W
            if tta:
                imgs_flip = [image_patch[:, ::-1, :] for image_patch in image_patches]
                imgs_mirror = [image_patch[:, :, ::-1] for image_patch in image_patches]
                image_patches = np.concatenate((image_patches, imgs_flip, imgs_mirror), axis=0)
            else:
                image_patches = np.array(image_patches)
            image_patches = torch.from_numpy(image_patches).type(torch.FloatTensor).to(device=device)

            with torch.amp.autocast(device_type="cuda"):
                outputs = model(image_patches)
            # outs = outs.data.cpu().numpy()
   
            _ , outs_hier, ood_hier = criterion.eval_hier(outputs)

            for j, outs in enumerate(outs_hier):
                n_lev_clasess = outs.shape[1]
                win_3d = np.repeat(win_2d[:, :, np.newaxis], n_lev_clasess, axis=2)

                outs = outs.cpu().numpy()
                oods = ood_hier[j].cpu().numpy()
                n_b = outs.shape[0]  # batch size

                # orginal
                for out, ood, (x, y) in zip(outs[:n_b // 3 if tta else n_b, :, :, :],
                                            oods[:n_b // 3 if tta else n_b, :, :, :], xys):
                    out = out.transpose((1, 2, 0))
                    ood = ood.transpose((1, 2, 0))
                    pred_classes[j][x:x + w, y:y + h, :] += out * win_3d
                    ood_classes[j][x:x + w, y:y + h, :] += ood * win_3d
                    nof_predictions[j][x:x + w, y:y + h] += 1.0 * win_2d
                if tta:
                    # v-flip
                    for out, ood, (x, y) in zip(outs[n_b // 3:2 * n_b // 3, :, :, :],
                                                oods[n_b // 3:2 * n_b // 3, :, :, :], xys):
                        out = out[:, ::-1, :]
                        ood = ood[:, ::-1, :]
                        out = out.transpose((1, 2, 0))
                        ood = ood.transpose((1, 2, 0))
                        pred_classes[j][x:x + w, y:y + h, :] += out * win_3d
                        ood_classes[j][x:x + w, y:y + h, :] += ood * win_3d
                        nof_predictions[j][x:x + w, y:y + h] += 1.0 * win_2d
                    # h-flip
                    for out, ood, (x, y) in zip(outs[2 * n_b // 3: n_b, :, :, :],
                                                oods[2 * n_b // 3: n_b, :, :, :], xys):
                        out = out[:, :, ::-1]
                        ood = ood[:, :, ::-1]
                        out = out.transpose((1, 2, 0))
                        ood = ood.transpose((1, 2, 0))
                        pred_classes[j][x:x + w, y:y + h, :] += out * win_3d
                        ood_classes[j][x:x + w, y:y + h, :] += ood * win_3d
                        nof_predictions[j][x:x + w, y:y + h] += 1.0 * win_2d
                # del (outs)
            del outs, oods

        preds = [np.argmax(pred_classes[i], axis=-1) for i in range(3)]

        # Compute p-values
        p_values = []
        for lev, pred_lev in enumerate(preds):  # loop over levels
            # Normalize ood_classes once
            ind_not0 = np.where(nof_predictions[lev] != 0)
            if len(ind_not0[0]) > 0:
                ood_classes[lev][ind_not0] /= nof_predictions[lev][ind_not0][:, np.newaxis]

            mean_scr_lev = mean_scores[lev]
            std_scr_lev = std_scores[lev]
            n_classes_lev = pred_classes[lev].shape[2]
            norm_pred_lev = np.zeros(img.shape[:2]) + 4 # initalize it to 4, which is an outlier value
            for cl in range(0, n_classes_lev):

                ind_cl = np.where(pred_lev == cl)
                if len(ind_cl[0]) == 0:
                    continue

                ood_lev_cl = ood_classes[lev][:, :, cl]

                if mean_scr_lev[cl] != 0:
                    norm_pred_lev[ind_cl] = (ood_lev_cl[ind_cl] - mean_scr_lev[cl])/std_scr_lev[cl]
                    # norm_pred_lev is initalized to 4
                # else:
                #     norm_pred_lev[ind_cl] = 4  # np.nan

            p_value = scipy.stats.norm.sf(np.abs(norm_pred_lev))*2


            # Remove nan, -inf and inf values
            p_value[np.isnan(p_value) == True] = 0
            p_value[np.isinf(p_value) == True] = 0
            p_values.append(p_value)

    return preds, p_values #, norm_entropies

# %% PLOT
def show_GtAndPred(gt, pred, bins_colorbar, opt, title, figsize=(10,5)):
    '''
    :opt = cfg.DATASET
    '''
    cmap = mcolors.ListedColormap(opt.COLORS)
    fig, ax = plt.subplots(1, 2, constrained_layout=True, figsize=figsize)
    (ax1, ax2) = ax.flatten()
    ax1.imshow(gt, cmap=cmap, norm=mcolors.BoundaryNorm(bins_colorbar, cmap.N))
    ax1.set_title("GT")
    handle = ax2.imshow(pred, cmap=cmap, norm=mcolors.BoundaryNorm(bins_colorbar, cmap.N))
    ax2.set_title("Pred")
    cb = plt.colorbar(handle, ax=ax2)
    cb.set_ticks(opt.KEYS)
    cb.set_ticklabels(opt.CLASSES)
    fig.suptitle(title)
    plt.show()
    plt.close()

def show_ImgAndGt(img, gt, bins, opt, title, figsize=(10,5)):
    '''
    :opt = cfg.DATASET
    '''
    cmap = mcolors.ListedColormap(opt.COLORS)
    fig, ax = plt.subplots(1, 2, constrained_layout=True, figsize=figsize)
    (ax1, ax2) = ax.flatten()
    ax1.imshow(img)
    ax1.set_title("Band: RGB")
    handle = ax2.imshow(gt, cmap=cmap, norm=mcolors.BoundaryNorm(bins, cmap.N))
    ax2.set_title("Mask")
    cb = plt.colorbar(handle, ax=ax2)
    cb.set_ticks(opt.KEYS)
    cb.set_ticklabels(opt.CLASSES)
    fig.suptitle(title)
    plt.show()
    plt.close()

def plot_stacked_hist(fpath, hists, bnamesIm, classes, figsize=(10,5), width=0.5, title="Label Distribution"):
    fig, ax = plt.subplots(1, 1, constrained_layout=True, figsize=figsize)
    bottom=np.zeros((hists[0].shape))
    for i,_ in enumerate(bnamesIm):
        ax.bar(classes, hists[i], width, bottom=bottom, label=_)
        bottom += hists[i]
    ax.set_ylabel("Pixels")
    ax.set_title(title)
    ax.legend()
    ax.tick_params(axis='x', rotation=90)
    plt.savefig(fpath)
    plt.close()


def compute_band_stats(img, nodata=None):
    """Compute statistics per band.

    Args:
        img: Array of shape (H, W, C) or (H, W) for single band
        nodata: Value to exclude from statistics (optional)

    Returns:
        List of dicts with mean, std, min, max per band
        Number of valid pixels
    """
    if img.ndim == 2:
        img = img[:, :, np.newaxis]

    n_bands = img.shape[2]
    stats = []

    for b in range(n_bands):
        band_data = img[:, :, b].ravel()

        if nodata is not None:
            mask = band_data != nodata
            band_data = band_data[mask]

        if len(band_data) == 0:
            stats.append({"mean": float("nan"), "std": float("nan"), "min": float("nan"), "max": float("nan")})
        else:
            stats.append(
                {
                    "mean": float(np.mean(band_data)),
                    "std": float(np.std(band_data)),
                    "min": float(np.min(band_data)),
                    "max": float(np.max(band_data)),
                }
            )

    n_pixels = img.shape[0] * img.shape[1]
    if nodata is not None:
        n_pixels = int(np.sum(img[:, :, 0] != nodata))

    return stats, n_pixels


def aggregate_stats(stats_list):
    """Aggregate statistics from multiple areas by computing weighted mean and overall min/max.

    Args:
        stats_list: List of dicts with 'stats' (per-band stats) and 'n_pixels'

    Returns:
        List of dicts with aggregated mean, std, min, max per band
        Total number of pixels
    """
    if not stats_list:
        return None, 0

    n_bands = len(stats_list[0]["stats"])
    total_pixels = sum(s["n_pixels"] for s in stats_list)
    aggregated = []

    for b in range(n_bands):
        band_mins = [s["stats"][b]["min"] for s in stats_list]
        band_maxs = [s["stats"][b]["max"] for s in stats_list]

        # Weighted mean
        weighted_mean = sum(s["stats"][b]["mean"] * s["n_pixels"] for s in stats_list) / total_pixels

        # Combined variance: Var = Σ(n_i * (var_i + (mean_i - combined_mean)²)) / Σn_i
        combined_var = (
            sum(
                s["n_pixels"] * (s["stats"][b]["std"] ** 2 + (s["stats"][b]["mean"] - weighted_mean) ** 2)
                for s in stats_list
            )
            / total_pixels
        )
        weighted_std = float(np.sqrt(combined_var))

        aggregated.append(
            {
                "mean": weighted_mean,
                "std": weighted_std,
                "min": min(band_mins),
                "max": max(band_maxs),
            }
        )

    return aggregated, total_pixels


def build_criterion(loss: str, class_hier_mat, codes, cfg, device):
    """Build the marginal hierarchical loss or the flat combo loss."""
    from nrseabee.loss.combo_loss import ComboLoss
    from nrseabee.loss.yolo_type_loss import YoloMarginalTypeLoss

    if "yolo" in loss:
        if "marginal" not in loss:
            raise ValueError(f"Unsupported hierarchical loss: {loss!r}")
        kwargs = {
            "ignore_index": cfg.DATASET.IGNORE_INDEX,
            "class_codes": torch.LongTensor(codes).to(device),
            "class_hier_mat": torch.LongTensor(class_hier_mat).to(device),
            "use_l1_region_loss": cfg.MODEL.USE_L1_REGION_LOSS,
            "use_multi_targ": cfg.MODEL.USE_MULTI_TARG,
        }
        print("Using YoloMarginalTypeLoss with config:")
        for key, value in kwargs.items():
            print(f"    {key}: {value}")
        return YoloMarginalTypeLoss(**kwargs).to(device)
    if "combo" in loss:
        print("Using ComboLoss")
        return ComboLoss(ignore_index=cfg.DATASET.IGNORE_INDEX).to(device)
    raise ValueError(f"Unsupported loss: {loss!r}")


def load_seg_model(in_channels, n_classes, model_cfg):
    model_name = model_cfg.NAME
    checkpoint_id = model_cfg.LOAD_CHECKPOINT
    imagenet_pretrained = checkpoint_id == "imagenet"
    backbone = model_cfg.BACKBONE

    if model_name not in VALID_MODEL_NAMES:
        raise ValueError(
            f"{model_name!r} is not supported. Valid names: {VALID_MODEL_NAMES}"
        )
    if checkpoint_id == "thor" and model_name != "thor":
        raise ValueError(
            "MODEL.LOAD_CHECKPOINT='thor' requires MODEL.NAME='thor'; "
            f"got {model_name!r}."
        )
    if model_name == "unet":
        from nrseabee.model.model_UNET import ResUNET
        return ResUNET(in_channels=in_channels, n_classes=n_classes,
                       pretrained_local=imagenet_pretrained, backbone=backbone)
    elif model_name == "deeplab":
        from nrseabee.model.model_DeepLabV3Plus import DeepLabV3Plus
        return DeepLabV3Plus(in_channels=in_channels, n_classes=n_classes,
                             planes_aspp=128, planes_final=128,
                             pretrained_local=imagenet_pretrained)
    elif model_name == "ddcm":
        from nrseabee.model.model_DDCM import DDCM_R50_Seabee
        return DDCM_R50_Seabee(in_channels=in_channels, n_classes=n_classes,
                               pretrained_local=imagenet_pretrained, backbone=backbone)
    elif model_name == "thor":
        assert backbone == "thor", (
            'MODEL.NAME=thor requires MODEL.BACKBONE="thor"; '
            f"got {backbone!r}."
        )
        if checkpoint_id not in ("none", "thor"):
            raise ValueError(
                "MODEL.NAME='thor' supports MODEL.LOAD_CHECKPOINT='thor' "
                f"or 'none'; got {checkpoint_id!r}."
            )
        try:
            from nrseabee.model.model_thor import THOR
        except ImportError as error:
            raise ImportError(
                "MODEL.NAME='thor' needs the optional 'thor' dependencies. "
                "Install them with `uv sync --extra thor`."
            ) from error
        thor_cfg = model_cfg.THOR
        return THOR(
            n_classes=n_classes,
            backbone_pretrained=checkpoint_id == "thor",
            decoder=thor_cfg.DECODER,
            backbone=thor_cfg.BACKBONE,
            bands=thor_cfg.BANDS,
            ground_cover=thor_cfg.GROUND_COVER,
            patch_size=thor_cfg.PATCH_SIZE,
            merge_method=thor_cfg.MERGE_METHOD,
            out_indices=thor_cfg.OUT_INDICES,
            decoder_channels=thor_cfg.DECODER_CHANNELS,
            necks=thor_cfg.NECKS,
        )


def rewrite_as_cog(fpath, resampling):
    """Rewrite a finished GeoTIFF in place as an LZW Cloud Optimized GeoTIFF.

    Windowed writes and in-place overviews put IFDs after the image data,
    which is not a valid COG. The COG driver only writes by copying, so copy
    to a temporary file, building overviews with `resampling`, then replace.
    Existing overviews are ignored; by default the driver would reuse them
    and skip `resampling`. Must be the last write to the file: any later
    in-place update breaks the COG layout again.
    """
    fpath = Path(fpath)
    fpath_tmp = fpath.with_suffix(".cog.tmp.tif")
    rio_copy(fpath, fpath_tmp, driver="COG", compress="LZW", blocksize=256,
             resampling=resampling.name, overviews="IGNORE_EXISTING",
             bigtiff="IF_SAFER")
    fpath_tmp.replace(fpath)
