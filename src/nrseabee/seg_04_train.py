# %% LIB
import sys
import time
from pathlib import Path
import datetime
import random

import click
import numpy as np
import torch
from torch.backends import cudnn
import albumentations as A
from yacs.config import CfgNode as CN

from nrseabee.seg_defaults import get_cfg_defaults
from nrseabee.dataset.SegDataset import TrainSegmDataset
from nrseabee.loss.combo_loss import ComboLoss
from nrseabee.loss.seabee_Loss import ACW_loss
from nrseabee.utils.util_seg import Meter, ProgressMeter, AverageMeter
from nrseabee.utils.util_io import (
    load_model, save_model, import_model, export_model, model_exists
)


TIMESTAMP_FMT = "%Y-%m-%d-%H%M"

# %% FUNC
def default_model_id():
    return datetime.datetime.now().strftime(TIMESTAMP_FMT)


def update_best_record(best_record, **kwargs):
    "loss: validation loss, acc: m_acc, iou: m_iou"
    best_record.update({key: value for key, value in kwargs.items()})
    return None

def init_params_lr(net, opt):
    # opt: cfg.TRAIN
    bias_params = []
    nonbias_params = []
    for key, value in dict(net.named_parameters()).items():
        if value.requires_grad:
            if 'bias' in key:
                bias_params.append(value)
            else:
                nonbias_params.append(value)
    params = [{'params': nonbias_params, 'lr': opt.LR, 'weight_decay': opt.WEIGHT_DECAY},
                            {'params': bias_params, 'lr': opt.LR * 2.0, 'weight_decay': 0}]
    return params

def random_seed(seed_value):
    '''if multi-process data loading, use worker_init_fn in DataLoader,
    ref: https://pytorch.org/docs/stable/notes/randomness.html
    '''
    np.random.seed(seed_value)
    random.seed(seed_value)
    torch.manual_seed(seed_value)

    if torch.cuda.is_available():
        cudnn.deterministic = True
        cudnn.benchmark = False
        torch.cuda.manual_seed(seed_value)
        torch.cuda.manual_seed_all(seed_value)

def _accuracy_from_output(pred, targets, ignore_index=255):
    mask_valid = (targets != ignore_index).cpu().numpy()
    pred_valid = pred[mask_valid]
    gt_valid = targets.cpu().numpy()[mask_valid]

    total_pixel = mask_valid.sum()
    intersection = pred_valid == gt_valid
    oAcc = (intersection.sum() / total_pixel) * 100

    return oAcc

def compute_iou(pred, targets, bins_hist, ignore_index=255):
    mask_valid = (targets != ignore_index).cpu().numpy()
    pred_valid = pred[mask_valid]
    gt_valid = targets.cpu().numpy()[mask_valid]

    intersection = pred_valid[pred_valid == gt_valid]
    n_tp_i = np.histogram(intersection, bins=bins_hist)[0]
    n_t_i = np.histogram(gt_valid, bins=bins_hist)[0]
    n_p_i = np.histogram(pred_valid, bins=bins_hist)[0]
    n_union_i = (n_t_i + n_p_i - n_tp_i).astype(int)

    iu_i = np.divide(n_tp_i, n_union_i, out=np.zeros_like(n_tp_i).astype(float), where=n_union_i!=0)*100
    mIU = float(iu_i.sum()/len(n_t_i))

    return mIU

def adjust_lr_one_epoch(optimizer, cur_iter, opt, max_iter):
    lr = opt.LR * ((1. - float(cur_iter) / max_iter) ** opt.LR_DECAY)
    optimizer.param_groups[0]['lr'] = lr
    optimizer.param_groups[0]['weight_decay'] = opt.WEIGHT_DECAY
    optimizer.param_groups[1]['lr'] = lr * 2.0
    return None


def train_one_epoch(train_loader, model, criterion, optimizer, lr_scheduler, device, epoch, max_iter, opt, ignore_index):
    avg_train_loss = AverageMeter("Loss",  ":6.4f")
    avg_acc = AverageMeter("Acc", ":6.4f")
    lr_meter = Meter("LR", ":.4e")
    progress = ProgressMeter(len(train_loader), [lr_meter, avg_train_loss, avg_acc], prefix="Epoch: [{}]".format(epoch))

    model.train()

    # tic = time.time()
    for i, (inputs, targets) in enumerate(train_loader):
        # compute outputs
        inputs, targets = inputs.to(device), targets.to(device)
        outputs = model(inputs)

        # adjust learning rate
        cur_iter = i + epoch*len(train_loader)
        adjust_lr_one_epoch(optimizer, cur_iter, opt, max_iter)
        lr_meter.update(optimizer.param_groups[0]["lr"])

        # compute & record loss
        loss = criterion(outputs, targets)
        avg_train_loss.update(loss.item())
        # compute & record accuracy
        pred = outputs.data.max(1)[1].cpu().numpy()
        acc1 = _accuracy_from_output(pred, targets, ignore_index=ignore_index)
        avg_acc.update(acc1)

        # compute gradient and optimizer step
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if i % opt.PRINT_FREQ == 0:
            progress.display(i)


def validate_one_epoch(val_loader, model, criterion, device, print_freq, epoch, bins_hist, ignore_index):
    avg_val_loss = AverageMeter("Val_Loss", ":6.4f")
    avg_acc = AverageMeter("Acc", ":6.4f")
    avg_iou = AverageMeter("IOU", ":6.4f")
    progress = ProgressMeter(len(val_loader), 
                             [avg_val_loss, avg_acc, avg_iou], 
                             prefix="Val_epoch: [{}]".format(epoch))
    n_classes = bins_hist.shape[0] - 1
    # avg_score_values = [AverageMeter("class_" + str(i) + "_score", ":6.4f") 
    #                     for i in range(0, n_classes)]
    # avg_score_values_sq = [AverageMeter("class_" + str(i) + "_score_sq", ":6.4f") 
    #                        for i in range(0, n_classes)]
    
    avg_score_values = np.zeros((n_classes))
    avg_score_values_sq = np.zeros((n_classes))
    count_class = np.zeros((n_classes))

    model.eval()

    with torch.no_grad():
        for i, (inputs, targets) in enumerate(val_loader):
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)

            for cl in range(0, n_classes):
                ind_cl = torch.where(targets == cl)
                if len(ind_cl[0]) > 0:
                    scores_cl = outputs[:, cl, :, :]
                    score_cl = scores_cl[ind_cl].sum()
                    avg_score_values[cl] = avg_score_values[cl] + score_cl
                    scr_sq_cl = (scores_cl[ind_cl] ** 2).sum()
                    avg_score_values_sq[cl] = avg_score_values_sq[cl] + scr_sq_cl
                    count_class[cl] = count_class[cl] + len(ind_cl[0])

            # compute & record loss
            loss = criterion(outputs, targets)
            avg_val_loss.update(loss.item())

            pred = outputs.data.max(1)[1].cpu().numpy()
            # compute & record accuracy
            acc1 = _accuracy_from_output(pred, targets, 
                                         ignore_index=ignore_index)
            avg_acc.update(acc1)

            # compute & record miou
            mIU = compute_iou(pred, targets, bins_hist, 
                              ignore_index=ignore_index)
            avg_iou.update(mIU)

            if i % print_freq == 0:
                progress.display(i)

    for cl in range(0, n_classes):
        avg_score_values[cl] = avg_score_values[cl] / count_class[cl]
        avg_score_values_sq[cl] = avg_score_values_sq[cl] / count_class[cl]

    print(f"* Acc: {avg_acc.val:.3f}, IOU: {avg_iou.val:.3f}")
    return (avg_val_loss.val, avg_acc.val, avg_iou.val,
            avg_score_values, avg_score_values_sq)


def load_model_train(idict, cfg):
    model_name = idict.model.network
    in_channels = idict.dataset.n_bands
    n_classes = len(idict.dataset.classes)
    backbone = cfg.MODEL.BACKBONE
    pretrained_local = cfg.MODEL.PRETRAINED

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

    # use pretrained oslo model

    pretrained_id = None
    if idict.model.get("pretrained", False):
        pretrained_id = idict.model.pretrained
    elif in_channels in (3, 5):
        ds = "MSI" if in_channels == 5 else "RGB"
        pretrained_id = f"segmentation/{ds}_{model_name.upper()}"

    if pretrained_id is not None:
        print(f"Load pretrained model '{pretrained_id}'")
        fpath_model_pretrained = import_model(
            pretrained_id,
            cfg,
            pretrained=True,
        )
        pre_dict, _, _ = load_model(fpath_model_pretrained)

        model_dict = model.state_dict()
        pre_dict = {
            k: v for k, v in pre_dict.items()
            if v.size() == model_dict[k].size()
        }
        model_dict.update(pre_dict)
        model.load_state_dict(model_dict)

    return model


# %% MAIN
def train_model(dpath_output, idict, cfg):
    datasetinfo = idict.dataset
    random_seed(cfg.TRAIN.SEEDS)
    device = torch.device(cfg.TRAIN.DEVICE)
    bins_hist = np.arange(len(datasetinfo["classes"])+1)

    # %% AUG
    aug_train = A.Compose([
        A.RandomCrop(height=cfg.TRAIN.SIZE[0], width=cfg.TRAIN.SIZE[1], p=1.0),
        A.VerticalFlip(p=0.5),
        A.HorizontalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        A.Transpose(p=0.5),
        A.CoarseDropout(p=0.2)
    ])
    aug_val = A.Compose([
        A.RandomCrop(height=cfg.VAL.SIZE[0], width=cfg.VAL.SIZE[1], p=1.0),
        A.VerticalFlip(p=0.5),
        A.HorizontalFlip(p=0.5),
        A.RandomRotate90(p=0.5)
    ])

    # %% LOAD MODEL
    model = load_model_train(idict, cfg)
    model.to(device)

    # %% DATALOADER
    all_img_areas = set(datasetinfo.images.keys())
    test_img_areas = set(datasetinfo.test_areas)
    val_img_areas = set(datasetinfo.val_areas)
    train_img_areas = all_img_areas - test_img_areas - val_img_areas

    # Make sure that the code runs if no validation areas are provided
    if len(val_img_areas) == 0:
        val_img_areas = train_img_areas
    
    train_set = TrainSegmDataset(
        datasetinfo,
        train_img_areas,
        n_samples=cfg.TRAIN.N_SAMPLES,
        pre_norm=cfg.TRAIN.PRE_NORM,
        ignore_index=cfg.DATASET.IGNORE_INDEX,
        aug=aug_train,
        cache=cfg.TRAIN.CACHE
    )
    val_set = TrainSegmDataset(
        datasetinfo,
        val_img_areas,
        n_samples=cfg.VAL.N_SAMPLES,
        pre_norm=cfg.VAL.PRE_NORM,
        ignore_index=cfg.DATASET.IGNORE_INDEX,
        aug=aug_val,
        cache=cfg.VAL.CACHE
    )

    train_loader = torch.utils.data.DataLoader(
        train_set,
        batch_size=cfg.TRAIN.BATCH_SIZE_PER_GPU,
        num_workers=cfg.NUM_WORKERS,
        shuffle=True,
        pin_memory=True)
    val_loader = torch.utils.data.DataLoader(
        val_set,
        batch_size=cfg.VAL.BATCH_SIZE_PER_GPU,
        num_workers=cfg.NUM_WORKERS)

    # %% OPTIMZER
    criterion = ComboLoss(ignore_index=cfg.DATASET.IGNORE_INDEX, 
                          label_smoothing=0.0).to(device)
    params = init_params_lr(model, cfg.TRAIN)
    optimizer = torch.optim.Adam(params, amsgrad=True)
    lr_scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=cfg.TRAIN.STEPS, gamma=cfg.TRAIN.GAMMA)

    max_iter = cfg.TRAIN.MAX_EPOCH* len(train_loader)
    ignore_index = cfg.DATASET.IGNORE_INDEX

    # %% TRAIN
    fpath_record = dpath_output / "best_record.txt"
    dpath_output.mkdir(exist_ok=True, parents=True)

    best_record = {'epoch': 0, 'lr': 0, 'loss': 0, 'acc': 0, 'iou': 0}

    lines = cfg.dump()
    with open(dpath_output / ("config.yaml"), "w") as f:
        f.write(lines)

    dpath_best = dpath_output / 'model_best.zip'
    dpath_current = dpath_output / 'model_current.zip'
    for epoch in range(cfg.TRAIN.MAX_EPOCH):
        # keep lr above certain level
        cfg.TRAIN.LR = optimizer.param_groups[0]['lr']
        if cfg.TRAIN.LR < 3.28e-6:
            cfg.TRAIN.LR = float(3.08e-6 / np.sqrt(3.0))

        train_one_epoch(
            train_loader,
            model,
            criterion,
            optimizer,
            lr_scheduler,
            device,
            epoch,
            max_iter,
            cfg.TRAIN,
            ignore_index
        )

        mloss, macc, miou, avg_scr, avg_scr_sq = validate_one_epoch(
            val_loader,
            model,
            criterion,
            device,
            cfg.TRAIN.PRINT_FREQ,
            epoch,
            bins_hist,
            ignore_index
        )

        # update lr
        lr_scheduler.step()

        # update average score values
        mean_scr, std_scr = [], []
        for i in range(0, len(datasetinfo["classes"])):
            if avg_scr[i] == 0:
                mean_scr.append(0)
                std_scr.append(0)
            else:
                mean_scr.append(float(avg_scr[i]))
                std_scr.append(np.sqrt(float(avg_scr_sq[i]) - 
                                       float(avg_scr[i]) ** 2))
        output_meta = dict(
            epoch=epoch,
            loss=f"{mloss:.6f}",
            acc=f"{macc:.6f}",
            iou=f"{miou:.6f}",
            codes=datasetinfo["codes"],
            classes=datasetinfo["classes"],
            mean_scr=[f"{val:.6f}" for val in mean_scr],
            std_scr=[f"{val:.6f}" for val in std_scr]
        )
        if "break_points" in datasetinfo.keys():
            output_meta.update({"break_points": datasetinfo["break_points"]})
        dpath_epoch = dpath_output / f'model_{epoch}.zip'

        save_model(
            dpath_epoch,
            model.state_dict(),
            output_meta,
            cfg
        )
        dpath_current.unlink(missing_ok=True)
        dpath_epoch.link_to(dpath_current)

        # save best_record & model
        if macc > best_record["acc"] or miou > best_record["iou"]:
            update_best_record(
                best_record,
                epoch=epoch,
                loss=mloss,
                acc=macc,
                iou=miou,
                mean_scr=[f"{val:.6f}" for val in mean_scr],
                std_scr=[f"{val:.6f}" for val in std_scr]
            )

            with open(fpath_record, 'a') as f:
                line="epoch_{epoch}_loss_{loss:.6f}_acc_{acc:.4f}_iou_{iou:.4f}".format(**best_record)
                f.write(line + '\n')

            dpath_best.unlink(missing_ok=True)
            dpath_epoch.link_to(dpath_best)
            print("Best record and model updated!")
    return dpath_best


@click.command()
@click.argument("input", nargs=-1,
                type=click.Path(exists=True, dir_okay=False))
@click.option("--output", "-o", default=None,
              type=click.Path(dir_okay=False),
              help="Filename to write output")
@click.option("--config", "-c", default=None, multiple=True,
              type=click.Path(dir_okay=False))
def cli(input, output, config):
    cfg = get_cfg_defaults()
    for c in config:
        cfg.merge_from_file(c)

    with open(input[0]) as fid:
        idict = CN.load_cfg(fid)
    for ifile in input[1:]:
        idict.merge_from_file(ifile)

    model_id = idict.get("model", CN()).get("id", default_model_id())
    assert not model_exists(model_id, cfg), f"Model {model_id} exists!"

    idict.setdefault("model", CN()).id = model_id
    dpath_work = Path(cfg.DPATH_WORK) / "models" / model_id
    dpath_work.mkdir(exist_ok=True, parents=True)
    network = idict.get("model", CN()).get("network", cfg.MODEL.NAME)
    idict.setdefault("model", CN()).network = network
    dpath_best = train_model(dpath_work, idict, cfg)

    export_model(dpath_best, model_id, cfg)

    if output is not None:
        with open(output, "w") as fid:
            fid.write(idict.dump())
