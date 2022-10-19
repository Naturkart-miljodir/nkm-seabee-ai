# %% LIB
from pathlib import Path
import itertools

import click
import numpy as np
from PIL import Image
import rasterio
import torch

from nrseabee.seg_defaults import get_cfg_defaults
from nrseabee.utils.util_seg import show_GtAndPred, read_fpath_txt, compute_counts, compute_seg_scores, save_to_csv

# %% FUNC
def generate_testImg(fpaths_img: Path, bands: list):
    for fpath in fpaths_img:
        with rasterio.open(fpath) as f:
            img = np.dstack(([f.read(b) for b in bands]))
        yield img


def generate_testGT(fpaths_gt: Path):
    for fpath in fpaths_gt:
        with Image.open(fpath) as f:
            gt = np.asarray(f, dtype=np.uint8)
        yield gt


def _grouper(iterable, n, fillvalue=None):
    iters = [iter(iterable)]*n
    return itertools.zip_longest(*iters, fillvalue=fillvalue)


def _compute_sliding_windows(img_shape, stride, wsize):
    '''
    ceil((in + padding*2 -(win-1)-1) /stride)+ 1
    NB: xs, ys may not be monotonically increasing
    return: [(x,y), (x,y), ...]
    '''
    xs = np.arange(0, img_shape[0]-wsize[0], stride, dtype=int)
    ys = np.arange(0, img_shape[1]-wsize[1], stride, dtype=int)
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
            b = outs.shape[0]

            # orginal
            for out, (x, y) in zip(outs[:b // 3, :, :, :], xys):
                out = out.transpose((1, 2, 0))
                pred_class[x:x + w, y:y + h, :] += out
            # v-flip
            for out, (x, y) in zip(outs[b // 3:2 * b // 3, :, :, :], xys):
                out = out[:, ::-1, :]
                out = out.transpose((1, 2, 0))
                pred_class[x:x + w, y:y + h, :] += out
            # h-flip
            for out, (x, y) in zip(outs[2 * b // 3: b, :, :, :], xys):
                out = out[:, :, ::-1]
                out = out.transpose((1, 2, 0))
                pred_class[x:x + w, y:y + h, :] += out
            del (outs)

        pred = np.argmax(pred_class, axis=-1)
    return pred


def load_model(in_channels, n_classes, model_name, backbone="resnet50", pretrained_local=True):
    if model_name == "unet":
        from nrseabee.model.model_UNET import ResUNET
        model = ResUNET(in_channels=in_channels, n_classes=n_classes, pretrained_local=pretrained_local, backbone=backbone)
    elif model_name == "deeplab":
        from nrseabee.model.model_DeepLabV3Plus import DeepLabV3Plus
        model = DeepLabV3Plus(in_channels=in_channels, n_classes=n_classes, planes_aspp=128, planes_final=128, pretrained_local=pretrained_local)
    elif model_name == "ddcm":
        from nrseabee.model.model_DDCM import DDCM_R50_Seabee
        model = DDCM_R50_Seabee(in_channels=in_channels, n_classes=n_classes, pretrained_local=pretrained_local, backbone=backbone)
    else:
        raise ValueError(f"{model_name} is not supported")
    return model


# %% MAIN
def test_model(cfg):
    dpath_model = Path(cfg.DPATH_SAVE) / cfg.MODEL.ID
    fpath_yaml = list(dpath_model.glob("*.yaml"))
    assert len(fpath_yaml) == 1, f"There isn't one .yaml in {dpath_model}"
    print(f"Found .yaml: {str(fpath_yaml[0])}")

    model_file = dpath_model / "model_best.pth"
    assert model_file.exists(), f"{model_file} not found"

    dpath_result = dpath_model / "result"
    dpath_result.mkdir(exist_ok=True)
    print(f"Predictions to be saved in {str(dpath_result)}")

    cfg = get_cfg_defaults()
    cfg.merge_from_file(fpath_yaml[0])

    if len(cfg.TRAIN.BANDS) > 3:
        cfg.TRAIN.PRE_NORM = False
    else:
        MEAN, STD =(0.485, 0.456, 0.406), (0.229, 0.224, 0.225)

    device = torch.device(cfg.TEST.DEVICE)
    bins_class = np.arange(0, len(cfg.DATASET.CLASSES)+1)# len: n_classes+1
    bins_colorbar = bins_class-0.5

    # %% MODEL
    model = load_model(in_channels=len(cfg.TRAIN.BANDS), n_classes=len(cfg.DATASET.CLASSES), model_name=cfg.MODEL.NAME, backbone=cfg.MODEL.BACKBONE, pretrained_local=cfg.MODEL.PRETRAINED)
    model.load_state_dict(torch.load(model_file))
    # model.load_state_dict(torch.load(dpath_model / "model_best.pth"))
    model.to(device)
    model.eval()

    # %% GENERATOR
    # cfg.DPATH_SAVE = "/home/yil/Data/seabee/oslofjord/output/"
    # cfg.DATASET.DPATH_GT = "/home/yil/Data/seabee/oslofjord/gts/"
    # cfg.DATASET.DPATH_IMG = "/home/yil/Data/seabee/oslofjord/images/"
    flist_test = read_fpath_txt(Path(cfg.DPATH_SAVE) / cfg.LIST_TEST)
    fpaths_img = [Path(cfg.DATASET.DPATH_IMG) / (_+".tif") for _ in flist_test]
    fpaths_gt = [Path(cfg.DATASET.DPATH_GT) / (_+".png") for _ in flist_test]

    generatorImg = (generate_testImg(fpaths_img, bands=cfg.TEST.BANDS))
    generatorGT = (generate_testGT(fpaths_gt))

    # %% SAVE PRED
    i=0
    for img, gt in zip(generatorImg, generatorGT):
        img = (np.float32(img) / 255.)
        if cfg.TRAIN.PRE_NORM:
            img = (img- MEAN) / STD

        pred = predict_one_img_merge_mode(model, img, cfg.TEST, len(cfg.DATASET.CLASSES), device)

        if cfg.TEST.SHOW:
            show_GtAndPred(gt, pred, bins_colorbar, cfg.DATASET, title=flist_test[i])

        fpath_save_pred = dpath_result / (flist_test[i]+".png")
        Image.fromarray(pred.astype(np.uint8)).save(fpath_save_pred)
        print(f"saved: {fpath_save_pred}")
        i += 1

    # %% SCORES
    if cfg.TEST.EVAL:
        n_t_i_accum = np.zeros((len(cfg.DATASET.CLASSES),))
        n_tp_i_accum = np.zeros((len(cfg.DATASET.CLASSES),))
        n_union_i_accum = np.zeros((len(cfg.DATASET.CLASSES),))
        for fpath_gt in fpaths_gt:
            print(fpath_gt.name)
            with Image.open(fpath_gt) as f:
                gt = np.asarray(f, dtype=np.uint8)
            with Image.open(dpath_result / fpath_gt.name) as f:
                pred = np.asarray(f, dtype=np.uint8)

            n_t_i, n_tp_i, n_union_i = compute_counts(gt, pred, bins_class)

            n_t_i_accum += n_t_i
            n_tp_i_accum += n_tp_i
            n_union_i_accum += n_union_i

        pA, mA, mIU, fIU = compute_seg_scores(n_t_i_accum, n_tp_i_accum, n_union_i_accum)

        dict_ACC_IU = {key: value for key, value in zip(["pA", "mA", "mIU", "fIU"], [pA, mA, mIU, fIU])}

        ious = np.divide(n_tp_i_accum, n_union_i_accum, out=np.zeros_like(n_tp_i_accum), where=n_union_i_accum!=0)
        dict_IUs = {key: value for key, value in zip(cfg.DATASET.CLASSES, ious*100)}

        accs = np.divide(n_tp_i_accum, n_t_i_accum, out=np.zeros_like(n_tp_i_accum), where=n_t_i_accum!=0)
        dict_ACCs = {key: value for key, value in zip(cfg.DATASET.CLASSES, accs*100)}
        # print
        print("***************")
        print("Total scores:")
        print(", ".join(('{}: {:6.2f}').format(k, v) for k, v in dict_ACC_IU.items()))
        print("Class-IU:")
        print(", ".join(('{}: {:6.2f}').format(k, v) for k, v in dict_IUs.items()))
        print("Class-ACC:")
        print(", ".join(('{}: {:6.2f}').format(k, v) for k, v in dict_ACCs.items()))
        # save csv
        save_to_csv(dict_ACC_IU, dpath_model / "score_main.csv", precision=2)
        save_to_csv(dict_ACCs, dpath_model / "score_classAcc.csv", precision=2)
        save_to_csv(dict_IUs, dpath_model / "score_classIU.csv", precision=2)


def main(args):
    test_model(cfg)


@click.command()
@click.argument("input_config", nargs=-1)
@click.option("--output", "-o", default=None,
              help="Filename to write output config")
@click.option("--model-id", "-m", help="Unique name for output model")
@click.option("--evaluate/--no-evaluate", default=None,
              help="add --eval to computer evaluation metrics")
@click.option("--show/--no-show", default=None,
              help="add --show for visual comparison GT & pred")
def cli(input_config, output, model_id, evaluate, show):
    cfg = get_cfg_defaults()
    for c in input_config:
        cfg.merge_from_file(c)

    if model_id is not None:
        cfg.MODEL.ID = model_id
    if evaluate is not None:
        cfg.TEST.EVAL = evaluate
    if show is not None:
        cfg.TEST.SHOW = show

    test_model(cfg)

    if output is not None:
        with open(output, "w") as fid:
            fid.write(cfg.dump())


# %% ARGS
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Predict (and evaluate) files in list_test.txt")
    parser.add_argument("--model", "-m", required=True, type=str, metavar="./output/2021-12-09-1804/model_best.pth", help="specify the path to the model")
    parser.add_argument("--eval", action="store_true", help="add --eval to computer evaluation metrics")
    parser.add_argument("--show", action="store_true", help="add --show for visual comparison GT & pred")
    args = parser.parse_args()

    main(args)
# %% END
