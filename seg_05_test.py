# %% LIB
import os
import glob
# import time
import itertools
import argparse

import numpy as np
from PIL import Image
import rasterio
# import pandas as pd
# import matplotlib.colors as mcolors
# from tqdm import tqdm_notebook as tqdm
import torch
# import torchvision.transforms as T

from config_defaults import get_cfg_defaults
from utils.util import show_GtAndPred, read_fpath_txt, compute_counts, compute_seg_scores, save_to_csv
# import sys, importlib
# importlib.reload(sys.modules["seabee_defaults"])
# importlib.reload(sys.modules["sb2020_ddcmModel"])

# %% FUNC
def generate_testImg(dpath_img, flist_img, bands):
    for f in flist_img:
        ds = rasterio.open(os.path.join(dpath_img, f))
        img = np.dstack(([ds.read(_) for _ in bands]))
        # img = np.asarray(Image.open(os.path.join(dpath_img, f)).convert("RGB"))
        yield img

def generate_testGT(dpath_gt, flist_img):
    for f in flist_img:
        gt = np.asarray(Image.open(os.path.join(dpath_gt, os.path.splitext(f)[0]+".png")), dtype=np.uint8)
        yield gt

def _grouper(iterable, n, fillvalue=None):
    iters = [iter(iterable)]*n
    #return zip(*iters)
    return itertools.zip_longest(*iters, fillvalue=fillvalue)

def _compute_sliding_windows(img_shape, stride, wsize):
    '''
    ceil((in + padding*2 -(win-1)-1) /stride)+ 1
    NB: xs, ys may not be monotonically increasing
    return: [(x,y), (x,y), ...]
    '''
    xs = np.arange(0, img_shape[0]-wsize[0], stride, dtype=np.int)
    ys = np.arange(0, img_shape[1]-wsize[1], stride, dtype=np.int)
    xs=np.append(xs, img_shape[0]-wsize[0])
    ys=np.append(ys, img_shape[1]-wsize[1])
    return [(x, y) for x in xs for y in ys]

def predict_one_img_merge_mode(model, img, opt, n_classes, device):
    '''
    img: original large image, predict on smaller tiles and merge
    no scale version, to use scale: check older version
    opt: cfg.TEST
    '''
    pred_class = np.zeros(img.shape[:2] + (n_classes, )) #(h,w, n_classes)
    h, w = opt.SIZE
    xys_all = _compute_sliding_windows(img.shape[:2], stride=opt.STRIDE, wsize=(h,w))#[(x,y), (x,y),...]

    with torch.no_grad():
        for xys in _grouper(xys_all, opt.BATCH_SIZE_PER_GPU, fillvalue=(None, None)):
            xys = [(x,y) for x,y in xys if x is not None] # remove (None,None) if any

            image_patches = [np.copy(img[x:x + opt.SIZE[0], y:y + opt.SIZE[1]]).transpose((2, 0, 1)) for x, y in xys]# C, H, W
            imgs_flip = [image_patch[:, ::-1, :] for image_patch in image_patches]# len: bs if not the end
            imgs_mirror = [image_patch[:, :, ::-1] for image_patch in image_patches]

            image_patches = np.concatenate((image_patches, imgs_flip, imgs_mirror), axis=0)# (3*bs,C,H,W)
            image_patches = torch.from_numpy(image_patches).type(torch.FloatTensor).to(device=device)

            outs = model(image_patches)
            outs = outs.data.cpu().numpy()
            b = outs.shape[0]#(3*bs, n_classes, h, w)

            # orginal
            for out, (x, y) in zip(outs[:b // 3, :, :, :], xys):# 3: img, img_flip, img_mirror # out: (n_classes, h, w)
                out = out.transpose((1, 2, 0))#h,w,c
                pred_class[x:x + w, y:y + h, :] += out
            # v-flip
            for out, (x, y) in zip(outs[b // 3:2 * b // 3, :, :, :], xys):
                out = out[:, ::-1, :]  # flip back
                out = out.transpose((1, 2, 0))
                pred_class[x:x + w, y:y + h, :] += out
            # h-flip
            for out, (x, y) in zip(outs[2 * b // 3: b, :, :, :], xys):
                out = out[:, :, ::-1]  # mirror back
                out = out.transpose((1, 2, 0))
                pred_class[x:x + w, y:y + h, :] += out
            del (outs)

        # pred += _scale(img=pred_class, scale=None, new_size=image.shape[:2], interpolation=cv2.INTER_NEAREST)
        pred = np.argmax(pred_class, axis=-1)
    return pred

def load_model(in_channels, n_classes, model_name, backbone="resnet50", pretrained_local=True):
    if model_name == "unet":
        from model.model_UNET import ResUNET
        model = ResUNET(in_channels=in_channels, n_classes=n_classes, pretrained_local=pretrained_local, backbone=backbone)
    elif model_name =="deeplab":
        from model.model_DeepLabV3Plus import DeepLabV3Plus
        model = DeepLabV3Plus(in_channels=in_channels, n_classes=n_classes, planes_aspp=128, planes_final=128, pretrained_local=pretrained_local)
    elif model_name == "ddcm":
        from model.model_DDCM import DDCM_R50_Seabee
        model = DDCM_R50_Seabee(in_channels=in_channels, n_classes=n_classes, pretrained_local=pretrained_local, backbone=backbone)
    else:
        raise ValueError(f"{cfg.MODEL.NAME} is not supported")
    return model

# %% ARGS
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Predict (and evaluate) files in list_test.txt")
    parser.add_argument("-model", required=True, type=str, help="./output/2021-12-08-0920/model_best.pth")
    parser.add_argument("--eval", action="store_true", help="add --eval to computer evaluation metrics")
    parser.add_argument("--show", action="store_true", help="add --show for visual comparison GT & pred")
    args = parser.parse_args()

    # %% SETUP
    dpath_model = os.path.dirname(args.model)
    fpath_yaml = glob.glob(os.path.join(dpath_model, "*.yaml"))
    assert len(fpath_yaml) == 1, f"Found more than 1 .yaml in {dpath_model}"
    print(f"Found .yaml: {fpath_yaml}")
    dpath_result = os.path.join(dpath_model, "result/")
    os.makedirs(dpath_result, exist_ok=True)
    print(f"Predictions to be saved in {dpath_result}")

    cfg = get_cfg_defaults()
    cfg.merge_from_file(fpath_yaml[0])

    if len(cfg.TRAIN.BANDS) > 3:
        cfg.TRAIN.PRE_NORM = False
    else:
        MEAN, STD =(0.485, 0.456, 0.406), (0.229, 0.224, 0.225)

    device = torch.device(cfg.TRAIN.DEVICE)
    bins_class = np.arange(0, len(cfg.DATASET.CLASSES)+1)# len: n_classes+1
    bins_colorbar = bins_class-0.5

    # %% MODEL
    model = load_model(in_channels=len(cfg.TRAIN.BANDS), n_classes=len(cfg.DATASET.CLASSES), model_name=cfg.MODEL.NAME, backbone=cfg.MODEL.BACKBONE, pretrained_local=cfg.MODEL.PRETRAINED)
    model.load_state_dict(torch.load(args.model))
    # model.load_state_dict(torch.load("./output/2021-12-08-0920/model_best.pth"))
    model.to(device)
    model.eval()

    # %% GENERATOR
    flist_test = read_fpath_txt(os.path.join(cfg.DPATH_SAVE, cfg.LIST_TEST))

    generatorImg = (generate_testImg(cfg.DATASET.DPATH_IMG, flist_test, bands=cfg.TEST.BANDS))
    generatorGT = (generate_testGT(cfg.DATASET.DPATH_GT, flist_test))
    # generatorPred = (generate_testGT(cfg.DPATH_SAVE, flist_test))

    # %% SAVE PRED
    i=0
    for img, gt in zip(generatorImg, generatorGT):
        # img, gt = iter(next(zip(generatorImg, generatorGT)))
        img = (np.float32(img) / 255.)#[0,1]
        if cfg.TRAIN.PRE_NORM:
            img = (img- MEAN) / STD

        pred = predict_one_img_merge_mode(model, img, cfg.TEST, len(cfg.DATASET.CLASSES), device)#img:np

        if args.show:
            show_GtAndPred(gt, pred, bins_colorbar, cfg.DATASET, title=flist_test[i])

        fpath_save_pred = os.path.join(dpath_result, os.path.splitext(flist_test[i])[0]+".png")
        Image.fromarray(pred.astype(np.uint8)).save(fpath_save_pred)
        print(f"saved: {fpath_save_pred}")
        i += 1

    # %% SCORES
    if args.eval:
        n_t_i_accum = np.zeros((len(cfg.DATASET.CLASSES),))
        n_tp_i_accum = np.zeros((len(cfg.DATASET.CLASSES),))
        n_union_i_accum = np.zeros((len(cfg.DATASET.CLASSES),))
        for bname in flist_test:
            name_png = os.path.splitext(bname)[0]+".png"
            print(name_png)
            gt = np.asarray(Image.open(os.path.join(cfg.DATASET.DPATH_GT, name_png)), dtype=np.uint8)
            pred = np.asarray(Image.open(os.path.join(dpath_result, name_png)), dtype=np.uint8)

            n_t_i, n_tp_i, n_union_i = compute_counts(gt, pred, bins_class)

            n_t_i_accum += n_t_i
            n_tp_i_accum += n_tp_i
            n_union_i_accum = n_union_i

        pA, mA, mIU, fIU = compute_seg_scores(n_t_i_accum, n_tp_i_accum, n_union_i_accum)

        dict_ACC_IU = {key: value for key, value in zip(["pA", "mA", "mIU", "fIU"], [pA, mA, mIU, fIU])}

        tmp = np.divide(n_tp_i_accum, n_union_i_accum, out=np.zeros_like(n_tp_i_accum), where=n_union_i_accum!=0)
        dict_IUs = {key: value for key, value in zip(cfg.DATASET.CLASSES, tmp*100)}
        # dict_IUs = {key: value for key, value in zip(cfg.DATASET.CLASSES, n_tp_i_accum/n_union_i_accum*100)}

        tmp = np.divide(n_tp_i_accum, n_t_i_accum, out=np.zeros_like(n_tp_i_accum), where=n_t_i_accum!=0)
        dict_ACCs = {key: value for key, value in zip(cfg.DATASET.CLASSES, tmp*100)}
        # dict_ACCs = {key: value for key, value in zip(cfg.DATASET.CLASSES, n_tp_i_accum/n_t_i_accum*100)}
        # print
        print("***************")
        print("Total scores:")
        print(", ".join(('{}: {:6.2f}').format(k, v) for k, v in dict_ACC_IU.items()))
        print("Class-IU:")
        print(", ".join(('{}: {:6.2f}').format(k, v) for k, v in dict_IUs.items()))
        print("Class-ACC:")
        print(", ".join(('{}: {:6.2f}').format(k, v) for k, v in dict_ACCs.items()))
        # save csv
        save_to_csv(dict_ACC_IU, os.path.join(dpath_model, "score_main.csv"), precision=2)
        save_to_csv(dict_ACCs, os.path.join(dpath_model, "score_classAcc.csv"), precision=2)
        save_to_csv(dict_IUs, os.path.join(dpath_model, "score_classIU.csv"), precision=2)


# %% END

