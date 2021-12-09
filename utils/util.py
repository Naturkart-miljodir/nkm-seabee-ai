import csv

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

# %% MODEL
# TODO: relative path import
# def load_model(in_channels, n_classes, model_name, backbone="resnet50", pretrained_local=True):
    # if model_name == "unet":
        # from ..model.model_UNET import ResUNET
        # model = ResUNET(in_channels=in_channels, n_classes=n_classes, pretrained_local=pretrained_local, backbone=backbone)
    # elif model_name =="deeplab":
        # from ..model.model_DeepLabV3Plus import DeepLabV3Plus
        # model = DeepLabV3Plus(in_channels=in_channels, n_classes=n_classes, planes_aspp=128, planes_final=128, pretrained_local=pretrained_local)
    # elif model_name == "ddcm":
        # from ..model.model_DDCM import DDCM_R50_Seabee
        # model = DDCM_R50_Seabee(in_channels=in_channels, n_classes=n_classes, pretrained_local=pretrained_local, backbone=backbone)
    # else:
        # raise ValueError(f"{cfg.MODEL.NAME} is not supported")
    # return model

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
        # fmtstr = '{name} {val' + self.fmt + '} ({avg' + self.fmt + '})'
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

    n_t_i, _ = np.histogram(gt, bins=bins_class)# [n_classes,]
    n_p_i, _ = np.histogram(pred, bins=bins_class)# [n_classes,]
    n_tp_i, _ = np.histogram(intersection, bins=bins_class)#[n_classes,]
    n_union_i = n_t_i + n_p_i - n_tp_i

    return n_t_i, n_tp_i, n_union_i

def compute_seg_scores(n_t_i, n_tp_i, n_union_i):
    # IUs
    iu_i = np.divide(n_tp_i, n_union_i, out=np.zeros_like(n_tp_i), where=n_union_i!=0)*100
    # iu_i = n_tp_i / n_union_i * 100# [n_classes,]
    # PA
    pA = float(n_tp_i.sum()/n_t_i.sum())*100
    # MA
    tmp = np.divide(n_tp_i, n_t_i, out=np.zeros_like(n_tp_i), where=n_t_i!=0)
    mA = float(tmp.sum()/len(n_t_i))*100
    # mA = float(((n_tp_i / n_t_i).sum())/len(n_t_i))*100
    # mIU
    mIU = float(iu_i.sum()/len(n_t_i))
    # fIU
    fIU = float((iu_i*(n_t_i / n_t_i.sum())).sum())
    return pA, mA, mIU, fIU

def compute_accuracy(pred, gt):
    '''
    https://github.com/CSAILVision/semantic-segmentation-pytorch/blob/master/mit_semseg/utils.py
    -> np.array(): len(n_classes)
    '''
    ""
    valid = (gt >= 0)
    acc_sum = valid[pred == gt].sum()# (valid * (preds == label)).sum()
    acc = float(acc_sum) / ((gt >=0).sum() + 1e-10)
    return acc


# %% I/O
def read_fpath_txt(fpath_txt):
    with open(fpath_txt) as f:
        flist_img = [line.rstrip() for line in f]
    return flist_img

def save_to_csv(dict_score, fpath, precision=2):
    with open(fpath, 'w') as f:
        w = csv.writer(f)# w = csv.writer(sys.stderr)
        w.writerow(dict_score.keys())
        w.writerow(map(lambda x: (round(x, precision)), dict_score.values()))
        print(f"saved: {fpath}")
    return None

# %% PLOT
def show_GtAndPred(gt, pred, bins_colorbar, opt, title, figsize=(10,5)):
    '''
    :opt = cfg.DATASET
    '''
    cmap = mcolors.ListedColormap(opt.COLORS)
    fig, ax = plt.subplots(1, 2, constrained_layout=True, figsize=figsize)
    (ax1, ax2) = ax.flatten()
    # fig = plt.figure(figsize=(10,5))
    # ax = fig.add_subplot(1, 2, 1)
    ax1.imshow(gt, cmap=cmap, norm=mcolors.BoundaryNorm(bins_colorbar, cmap.N))
    ax1.set_title("GT")
    # ax = fig.add_subplot(1, 2, 2)
    handle = ax2.imshow(pred, cmap=cmap, norm=mcolors.BoundaryNorm(bins_colorbar, cmap.N))
    ax2.set_title("Pred")
    cb = plt.colorbar(handle, ax=ax2)
    cb.set_ticks(opt.KEYS)
    cb.set_ticklabels(opt.CLASSES)
    fig.suptitle(title)
    # plt.tight_layout()
    plt.show()
    plt.close()
    return None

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
    return None

def plot_stacked_hist(hists, bnamesIm, classes, figsize=(10,5), width=0.5, title="Label Distribution"):
    fig, ax = plt.subplots(1, 1, constrained_layout=True, figsize=figsize)
    bottom=np.zeros((hists[0].shape))
    for i,_ in enumerate(bnamesIm):
        ax.bar(classes, hists[i], width, bottom=bottom, label=_)
        bottom += hists[i]
    ax.set_ylabel("Pixels")
    ax.set_title(title)
    ax.legend()
    plt.show()
    plt.close()
    return None

