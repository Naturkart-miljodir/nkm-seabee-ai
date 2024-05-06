import csv
import itertools

import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import scipy.stats
import scipy.signal as signal

# %% METER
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

# %% SCORES
def compute_counts(gt, pred, bins_class):
    assert gt.shape == pred.shape, "gt and pred shapes mismatch"
    intersection = pred[pred == gt]

    n_t_i = np.histogram(gt, bins=bins_class)[0]
    n_p_i = np.histogram(pred, bins=bins_class)[0]
    n_tp_i = np.histogram(intersection, bins=bins_class)[0]
    n_union_i = n_t_i + n_p_i - n_tp_i

    return n_t_i, n_tp_i, n_union_i

def compute_seg_scores(n_t_i, n_tp_i, n_union_i):
    n_valid_class = np.count_nonzero(n_t_i)
    # accs
    accs = np.divide(n_tp_i, n_t_i)*100
    # IUs
    ious = np.divide(n_tp_i, n_union_i)*100
    # PA
    pA = float(n_tp_i.sum()/n_t_i.sum())*100
    # MA
    mA = float(np.nansum(accs) / n_valid_class)
    # mIU
    mIU = float(np.nansum(ious) / n_valid_class)
    # fIU
    fIU = float(np.nansum(ious * (n_t_i / n_t_i.sum())))
    return accs, ious, pA, mA, mIU, fIU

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

def softmax(z):
    max_z = np.max(z, axis=2)
    max_z = max_z[:, :, np.newaxis] # necessary step to do broadcasting
    e_x = np.exp(z - max_z)
    div = np.sum(e_x, axis=2)
    div = div[:, :, np.newaxis] # dito
    return e_x / div


def predict_one_img_merge_mode(model, img, opt, meta, device):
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
    entropy = np.zeros((img.shape[:2]))
    nof_predictions = np.zeros((img.shape[:2]))

    #Create window function
    n_c = opt.SIZE[1]
    alpha_c = opt.STRIDE / float(n_c/2)
    win_c = signal.tukey(n_c, alpha_c)

    n_r = opt.SIZE[0]
    alpha_r = opt.STRIDE / float(n_r/2)
    win_r= signal.tukey(n_r, alpha_r)

    win_2d = np.outer(win_r, win_c)
    win_3d = np.repeat(win_2d[:, :, np.newaxis], n_classes, axis=2)


    with torch.no_grad():
        for xys in grouper(xys_all, opt.BATCH_SIZE_PER_GPU, fillvalue=(None, None)):
            xys = [(x, y) for x, y in xys if x is not None]

            image_patches = [np.copy(img[x:x + opt.SIZE[0], y:y + opt.SIZE[1]]).transpose((2, 0, 1)) for x, y in xys]# C, H, W
            imgs_flip = [image_patch[:, ::-1, :] 
                         for image_patch in image_patches]
            imgs_mirror = [image_patch[:, :, ::-1] 
                           for image_patch in image_patches]

            image_patches = np.concatenate((image_patches, 
                                            imgs_flip, 
                                            imgs_mirror), 
                                           axis=0)
            image_patches = torch.from_numpy(image_patches).\
                type(torch.FloatTensor).to(device=device)

            outs = model(image_patches)
            outs = outs.data.cpu().numpy()
            b = outs.shape[0]

            # orginal
            for out, (x, y) in zip(outs[:b // 3, :, :, :], xys):
                out = out.transpose((1, 2, 0))
                pred_class[x:x + w, y:y + h, :] += out * win_3d
                nof_predictions[x:x + w, y:y + h] += 1.0 * win_2d
            # v-flip
            for out, (x, y) in zip(outs[b // 3:2 * b // 3, :, :, :], xys):
                out = out[:, ::-1, :]
                out = out.transpose((1, 2, 0))
                pred_class[x:x + w, y:y + h, :] += out * win_3d
                nof_predictions[x:x + w, y:y + h] += 1.0 * win_2d
            # h-flip
            for out, (x, y) in zip(outs[2 * b // 3: b, :, :, :], xys):
                out = out[:, :, ::-1]
                out = out.transpose((1, 2, 0))
                pred_class[x:x + w, y:y + h, :] += out * win_3d    
                nof_predictions[x:x + w, y:y + h] += 1.0 * win_2d
            del (outs)

        pred = np.argmax(pred_class, axis=-1)

        # p-value estimation
        for b in range(0, pred_class.shape[2]):
            pred_class[:, :, b] = pred_class[:, :, b] / nof_predictions

            pred_class_b = pred_class[:, :, b]
            ind_b = np.where(pred == b)
            if len(ind_b) == 0:
                continue
            if mean_scr[b] != 0:
                norm_pred[ind_b] = (pred_class_b[ind_b] - mean_scr[b])/std_scr[b]
            else:
                norm_pred[ind_b] = 4
        norm_pred = np.abs(norm_pred)
        p_value = scipy.stats.norm.sf(abs(norm_pred))*2

        # entropy estimation
        temperature = 5.0  # tbd
        prob_crop = softmax(pred_class/temperature)
        norm_entropy = 1 + (prob_crop * np.log2(prob_crop)).sum(axis=2) / \
            np.log2(float(pred_class.shape[2]))

    return pred, p_value, norm_entropy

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
    plt.savefig(fpath)
    plt.close()

