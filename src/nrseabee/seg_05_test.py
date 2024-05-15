# %% LIB
from datetime import datetime
from pathlib import Path
import itertools
import pandas as pd

import click
import numpy as np
from PIL import Image
import rasterio
import torch
from yacs.config import CfgNode as CN

from nrseabee.seg_defaults import get_cfg_defaults
from nrseabee.utils.util_seg import compute_counts, compute_seg_scores, predict_one_img_merge_mode
from nrseabee.utils.util_io import read_tiff, save_to_csv, read_memmap
from nrseabee.utils import util_io
from sklearn.metrics import confusion_matrix, classification_report, \
    ConfusionMatrixDisplay
import matplotlib.pyplot as plt




# %% FUNC
def iter_dataset(datasetinfo: CN):
    root = datasetinfo.get("root")
    for imid, iminfo in datasetinfo.images.items():
        if "test_areas" in datasetinfo and imid not in datasetinfo.test_areas:
            continue
        fpath_img = iminfo.get("mmap_path") 
        fpath_gt = iminfo.get("mmap_annotation_path")
        if root is not None:
            fpath_img = Path(root) / iminfo.get("mmap_path")
            if fpath_gt is not None:
                fpath_gt = Path(root) / iminfo.get("mmap_annotation_path")
        img = read_memmap(fpath_img, 
                          (datasetinfo.n_bands, iminfo.height, iminfo.width), 
                          np.float32)
        gt = None if fpath_gt is None else \
            read_memmap(fpath_gt, (1, iminfo.height, iminfo.width), np.uint8)
        yield imid, img, gt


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
def test_model(dpath_model, dpath_result, idict, cfg):
    print(f"Predictions to be saved in {str(dpath_result)}")
    datasetinfo = idict.dataset

    if idict.dataset.n_bands > 3:
        cfg.TRAIN.PRE_NORM = False
    else:
        mean = cfg.DATASET.MEAN
        std = cfg.DATASET.STD

    device = torch.device(cfg.TEST.DEVICE)

    # %% MODEL
    state_dict, meta, model_cfg = util_io.load_model(dpath_model)
    model = load_model(
        in_channels=idict.dataset.n_bands,
        n_classes=len(meta["classes"]),
        model_name=idict.model.network,
        backbone=model_cfg.MODEL.BACKBONE,
        pretrained_local=model_cfg.MODEL.PRETRAINED
    )

    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    odataset = CN()
    odataset.images = CN()
    odataset.classes = meta["classes"]
    odataset.codes = meta["codes"]
    bins_class = np.arange(0, len(meta["classes"])+1)  # len: n_classes+1
    n_t_i_accum = np.zeros((len(meta["classes"])))
    n_tp_i_accum = np.zeros((len(meta["classes"])))
    n_union_i_accum = np.zeros((len(meta["classes"])))
    gt_list, pred_list = [], []

    # %% SAVE PRED
    for imid, img, gt in iter_dataset(datasetinfo):
        img = (np.float32(img) / 255.)
        if cfg.TRAIN.PRE_NORM:
            img = (img - mean) / std
        pred, p_value, norm_entropy = predict_one_img_merge_mode(
            model, img, cfg.TEST, meta, device)

        fpath_save_pred = dpath_result / f"pred_{imid}.png"
        Image.fromarray(pred.astype(np.uint8)).save(fpath_save_pred)
        print(f"saved: {fpath_save_pred}")
        odataset.images[imid] = datasetinfo.images[imid]
        odataset.images[imid].prediction_path = str(fpath_save_pred)

        profile = {
            'driver': 'GTiff',
            'dtype': rasterio.float32,
            'count': 1,
            'height': p_value.shape[0],
            'width': p_value.shape[1],
            'compress': 'lzw',
            'nodata': 255,
            }
        fpath_save_certainty = dpath_result / f"pred_{imid}_pvalue.tif"
        with rasterio.open(fpath_save_certainty, "w", **profile) as dst:
            dst.write(np.expand_dims(p_value.astype(np.float32), 0))
        print(f"saved: {fpath_save_certainty}")
        odataset.images[imid].certainty_path = str(fpath_save_certainty)

        fpath_save_entropy = dpath_result / f"pred_{imid}_entropy.tif"
        with rasterio.open(fpath_save_entropy, "w", **profile) as dst:
            dst.write(np.expand_dims(norm_entropy.astype(np.float32), 0))
        print(f"saved: {fpath_save_entropy}")
        odataset.images[imid].entropy_path = str(fpath_save_entropy)

    # %% SCORES
        assert gt is not None, (
            f"Annotation image not specified for {imid}"
        )
        gt = gt.astype(np.uint8)

        gt_show = np.where(gt != cfg.DATASET.IGNORE_INDEX, 
                           gt, cfg.DATASET.IGNORE_INDEX)
        pred_show = np.where(gt != cfg.DATASET.IGNORE_INDEX, 
                             pred, cfg.DATASET.IGNORE_INDEX)

        n_t_i, n_tp_i, n_union_i = compute_counts(
            gt_show, pred_show, bins_class
        )

        n_t_i_accum += n_t_i
        n_tp_i_accum += n_tp_i
        n_union_i_accum += n_union_i

        gt_list += [meta["classes"][cl] for cl in gt[gt != 255]]
        pred_list += [meta["classes"][cl] for cl in pred[gt != 255]]

    cl_report = classification_report(gt_list, pred_list, 
                                      labels=meta["classes"])

    # Confusion matrix
    cmap = plt.cm.get_cmap('Blues')
    cm = confusion_matrix(gt_list, pred_list, labels=meta["classes"])
    log_cm = np.log10(cm + 1)
    cm_disp = ConfusionMatrixDisplay(confusion_matrix=log_cm,
                                     display_labels=meta["classes"]).\
                                        plot(include_values=False,
                                             xticks_rotation="vertical", 
                                             cmap=cmap)
    plt.savefig(dpath_result / "confusion_matrix.png")

    y_true = pd.Series(gt_list, name="Actual")
    y_pred = pd.Series(pred_list, name="Predicted")
    df_confusion = pd.crosstab(y_true, y_pred)
    df_confusion.to_csv(dpath_result / "confusion_matrix.csv")
    df_confusion.to_html(dpath_result / "confusion_matrix.html")

    norm_cm = cm / cm.sum(axis=1, keepdims=True)
    cm_disp = ConfusionMatrixDisplay(confusion_matrix=norm_cm,
                                    display_labels=meta["classes"]).\
                                    plot(include_values=True,
                                            xticks_rotation="vertical", 
                                            cmap=cmap)
    plt.savefig(dpath_result / "norm_confusion_matrix.png")
    
    df_norm_confusion = pd.crosstab(y_true, y_pred, normalize="index")
    df_norm_confusion.to_csv(dpath_result / "norm_confusion_matrix.csv")
    df_norm_confusion.to_html(dpath_result / "norm_confusion_matrix.html")

    accs, ious, pA, mA, mIU, fIU = compute_seg_scores(
        n_t_i_accum, n_tp_i_accum, n_union_i_accum)

    dict_ACC_IU = {key: value for key, value in zip(
        ["pA", "mA", "mIU", "fIU"], [pA, mA, mIU, fIU])}

    dict_IUs = {
        key: value for key,
        value in zip(
            meta["classes"],
            ious)}

    dict_ACCs = {
        key: value for key,
        value in zip(
            meta["classes"],
            accs)}
    # print
    print("***************")
    print("Total scores:")
    print(", ".join(('{}: {:6.2f}').format(k, v) for k, v in dict_ACC_IU.items()))
    print("Class-IU:")
    print(", ".join(('{}: {:6.2f}').format(k, v) for k, v in dict_IUs.items()))
    print("Class-ACC:")
    print(", ".join(('{}: {:6.2f}').format(k, v) for k, v in dict_ACCs.items()))
    print("Confusion matrix:")
    print(cm)
    print("Classification report:")
    print(cl_report)
    print("***************")

    # save csv
    save_to_csv(dict_ACC_IU, dpath_result / "score_main.csv", precision=2)
    save_to_csv(dict_ACCs, dpath_result / "score_classAcc.csv", precision=2)
    save_to_csv(dict_IUs, dpath_result / "score_classIU.csv", precision=2)
    return odataset


@click.command()
@click.argument("input", nargs=-1)
@click.option("--output", "-o", default=None,
              help="Filename to write output config")
@click.option("--config", "-c", default=None, multiple=True,
              type=click.Path(dir_okay=False))
@click.option("--model-id", "-m", help="Unique name for output model")
def cli(input, output, config, model_id):
    cfg = get_cfg_defaults()

    for c in config:
        cfg.merge_from_file(c)

    with open(input[0]) as fid:
        idict = CN.load_cfg(fid)
    for ifile in input[1:]:
        idict.merge_from_file(ifile)

    if model_id is None:
        model_id = idict.get("model", CN()).get("id")
    assert model_id is not None, "'model_id' is required"

    ts = datetime.now().strftime("%Y-%m-%d-%H%M")
    dpath_model = util_io.import_model(model_id, cfg)
    dpath_result = Path(cfg.DPATH_WORK) / "results" / model_id / ts
    dpath_result.mkdir(parents=True, exist_ok=False)
    network = idict.get("model", CN()).get("network", cfg.MODEL.NAME)
    idict.setdefault("model", CN()).network = network

    odataset = test_model(dpath_model, dpath_result, idict, cfg)
    idict.dataset.images = odataset.images
    idict.dataset.classes = odataset.classes
    idict.dataset.codes = odataset.codes

    if output is not None:
        with open(output, "w") as fid:
            fid.write(idict.dump())
