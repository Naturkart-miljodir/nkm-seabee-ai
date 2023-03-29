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
from nrseabee.loss.seabee_Loss import ACW_loss
from nrseabee.loss.combo_loss import ComboLoss
from nrseabee.utils.util_seg import Meter, ProgressMeter, AverageMeter
from nrseabee.utils.util_io import save_model, export_model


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

def _accuracy_from_output(output, target, topk=(1,), ignore_value = 255):
    '''
    Computes the accuracy over the k top predictions for the specified values of k,
    '''
    mask_valid = target != ignore_value
    with torch.no_grad():
        maxk = max(topk)
        batch_size = target.size(0)
        # total_pixel = target.size(1)*target.size(2)
        total_pixel = mask_valid.sum()

        _, pred = output.topk(maxk, 1, True, True) # -> tensor (bs,len(topk),256,256)
        correct=pred.eq(target.unsqueeze(1).expand_as(pred))# (bs, len(topk), 256, 256)
        res = []
        for k in range(len(topk)):
            correct_k = correct[:,k,:,:].flatten().int()[mask_valid.flatten()==True].sum() # for all batches
            # res.append(correct_k.float().div(total_pixel * batch_size))
            res.append(correct_k.float().div(total_pixel))
        return res

def compute_iou(pred, gt, bins_hist, toNaN=False, ignore_value = 255):
    '''
    gt: uint8
    Assumes no empty class, inaccurate iou=0 for empty class
    '''
    pred = np.asarray(pred[gt != ignore_value]).copy()
    gt = np.asarray(gt[gt != ignore_value]).copy()

    # Compute area intersection:
    intersection = pred[pred == gt]
    (area_intersection, _) = np.histogram(intersection, bins=bins_hist)

    # Compute area union:
    (area_pred, _) = np.histogram(pred, bins=bins_hist)
    (area_lab, _) = np.histogram(gt, bins=bins_hist)
    area_union = area_pred + area_lab - area_intersection

    iou = area_intersection / (area_union+1e-10)

    if toNaN:
        hist =np.histogram(gt.ravel(), bins=bins_hist)[0]
        iou[hist==0]=np.nan

    return iou

def adjust_lr_one_epoch(optimizer, cur_iter, opt, max_iter):
    lr = opt.LR * ((1. - float(cur_iter) / max_iter) ** opt.LR_DECAY)
    optimizer.param_groups[0]['lr'] = lr
    optimizer.param_groups[0]['weight_decay'] = opt.WEIGHT_DECAY
    optimizer.param_groups[1]['lr'] = lr * 2.0
    return None


def train_one_epoch(train_loader, model, criterion, optimizer, lr_scheduler, device, epoch, max_iter, opt):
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
        acc1 = _accuracy_from_output(outputs, targets, topk=(1,))
        avg_acc.update(acc1[0])# print(avg_acc)

        # compute gradient and optimizer step
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if i % opt.PRINT_FREQ == 0:
            progress.display(i)


def validate_one_epoch(val_loader, model, criterion, device, print_freq, epoch, bins_hist):
    avg_val_loss = AverageMeter("Val_Loss", ":6.4f")
    avg_acc = AverageMeter("Acc", ":6.4f")
    avg_iou = AverageMeter("IOU", ":6.4f")
    progress = ProgressMeter(len(val_loader), [avg_val_loss, avg_acc, avg_iou], prefix="Val_epoch: [{}]".format(epoch))

    model.eval()

    # tic = time.time()
    with torch.no_grad():
        for i, (inputs, targets) in enumerate(val_loader):
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)

            # compute & record loss
            loss = criterion(outputs, targets)
            avg_val_loss.update(loss.item())

            # compute & record accuracy
            acc1 = _accuracy_from_output(outputs, targets, topk=(1,))
            avg_acc.update(acc1[0])

            # compute & record miou
            gt = targets.data.squeeze(0).cpu().numpy()
            pred = outputs.data.max(1)[1].squeeze(1).squeeze(0).cpu().numpy()
            iou = compute_iou(pred, gt, bins_hist)
            avg_iou.update(iou.mean())

            if i % print_freq == 0:
                progress.display(i)

    print(f"* Acc: {avg_acc.val:.3f}, IOU: {avg_iou.val:.3f}")
    return (avg_val_loss.val, avg_acc.val, avg_iou.val)

def load_model(idict, cfg):
    model_name = idict.model.network
    in_channels = idict.dataset.n_bands
    n_classes = len(idict.dataset.classes)
    backbone = cfg.MODEL.BACKBONE
    pretrained_local = cfg.MODEL.PRETRAINED
    dpath_pretrained = Path(cfg.DPATH_PRETRAINED)

    if model_name == "unet":
        from nrseabee.model.model_UNET import ResUNET
        model = ResUNET(in_channels=in_channels, n_classes=n_classes, pretrained_local=pretrained_local, backbone=backbone)
    elif model_name =="deeplab":
        from nrseabee.model.model_DeepLabV3Plus import DeepLabV3Plus
        model = DeepLabV3Plus(in_channels=in_channels, n_classes=n_classes, planes_aspp=128, planes_final=128, pretrained_local=pretrained_local)
    elif model_name == "ddcm":
        from nrseabee.model.model_DDCM import DDCM_R50_Seabee
        model = DDCM_R50_Seabee(in_channels=in_channels, n_classes=n_classes, pretrained_local=pretrained_local, backbone=backbone)
    # elif model_name == "scg_unet":
        # from model.model_SCG_UNET import SCG_UNET
        # model = SCG_UNET(in_channels=in_channels, n_classes=n_classes, pretrained_local=pretrained_local, backbone=backbone)
    else:
        raise ValueError(f"{model_name} is not supported")

    # use pretrained oslo model
    if dpath_pretrained:
        ds = "Multi" if in_channels > 3 else "RGB"
        name = model_name.upper()
        fpath_model_pretrained = str(dpath_pretrained) + f"/{ds}_{name}.pth"
        print(f"Loading: {fpath_model_pretrained}")
        pre_dict = torch.load(fpath_model_pretrained)
        model_dict = model.state_dict()
        pre_dict = {k:v for k,v in pre_dict.items() if v.size() == model_dict[k].size() }
        model_dict.update(pre_dict)
        model.load_state_dict(model_dict)

    return model



# %% MAIN
def train_model(dpath_output, idict, cfg):
    datasetinfo = idict.dataset
    random_seed(cfg.TRAIN.SEEDS)
    device = torch.device(cfg.TRAIN.DEVICE)
    bins_hist = np.arange(len(cfg.DATASET.CLASSES)+1)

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
    model = load_model(idict, cfg)
    model.to(device)

    # %% DATALOADER
    all_img_areas = set(datasetinfo.images.keys())
    test_img_areas = set(datasetinfo.test_areas)
    val_img_areas = set(datasetinfo.val_areas)
    train_img_areas = all_img_areas - test_img_areas - val_img_areas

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
    # criterion = ACW_loss(ignore_index=datasetinfo.ignore_index).to(device)
    criterion = ComboLoss(ignore_index=cfg.DATASET.IGNORE_INDEX).to(device)
    params = init_params_lr(model, cfg.TRAIN)
    optimizer = torch.optim.Adam(params, amsgrad=True)
    lr_scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=cfg.TRAIN.STEPS, gamma=cfg.TRAIN.GAMMA)

    max_iter = cfg.TRAIN.MAX_EPOCH* len(train_loader)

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
            cfg.TRAIN
        )

        mloss, macc, miou = validate_one_epoch(
            val_loader,
            model,
            criterion,
            device,
            cfg.TRAIN.PRINT_FREQ,
            epoch,
            bins_hist
        )

        # update lr
        lr_scheduler.step()

        output_meta = dict(
            epoch=epoch,
            loss=f"{mloss:.6f}",
            acc=f"{macc:.6f}",
            iou=f"{miou:.6f}",
            codes=datasetinfo["codes"],
            classes=datasetinfo["classes"]
        )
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
                iou=miou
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
