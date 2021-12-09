# TODO: change backbone_resnet pretrained load from urls
# %% LIB
import sys
import time
import os
import datetime
import random
import argparse
# print(sys.path) # sys.path.insert(0,"/home/yil/Git_repo/ddcm/ddcm_pro/")

import numpy as np
import torch
from torch.backends import cudnn
import albumentations as A
# import matplotlib.pyplot as plt
# tensorboard --logdir scalar --port=6006

from config_defaults import get_cfg_defaults
from dataset.seabee_Dataset import TrainSegmDataset
from loss.seabee_Loss import ACW_loss
from utils.util import Meter, ProgressMeter, AverageMeter

# import sys, importlib
# importlib.reload(sys.modules["dataset.seabee_Dataset"])

# %% FUNC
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
    params = [{'params': nonbias_params, 'lr': opt.LR, 'weight_decay': opt.WEIGHT_DECAY}, {'params': bias_params, 'lr': opt.LR * 2.0, 'weight_decay': 0}]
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

def _accuracy_from_output(output, target, topk=(1,)):
    """Computes the accuracy over the k top predictions for the specified values of k,
    https://github.com/pytorch/examples/blob/master/imagenet/main.py#L199"""
    with torch.no_grad():
        maxk = max(topk)
        batch_size = target.size(0)
        total_pixel = target.size(1)*target.size(2)

        _, pred = output.topk(maxk, 1, True, True) # -> tensor (bs,len(topk),256,256)
        correct=pred.eq(target.unsqueeze(1).expand_as(pred))# (bs, len(topk), 256, 256)
        res = []
        for k in range(len(topk)):
            correct_k = correct[:,k,:,:].int().sum() # for all batches
            res.append(correct_k.float().div(total_pixel * batch_size))
        return res

def compute_iou(pred, gt, bins_hist, toNaN=False):
    '''
    gt: uint8
    Assumes no empty class, inaccurate iou=0 for empty class
    '''
    pred = np.asarray(pred).copy()
    gt = np.asarray(gt).copy()

    # pred += 1
    # gt += 1
    # Remove classes from unlabeled pixels in gt image.
    # We should not penalize detections in unlabeled portions of the image.
    # pred = pred * (gt > 0)

    # Compute area intersection:
    intersection = pred[pred == gt]
    (area_intersection, _) = np.histogram(intersection, bins=bins_hist)#(len(bins_hist)-1) -> n_classes

    # Compute area union:
    (area_pred, _) = np.histogram(pred, bins=bins_hist)
    (area_lab, _) = np.histogram(gt, bins=bins_hist)
    area_union = area_pred + area_lab - area_intersection

    iou = area_intersection / (area_union+1e-10)

    if toNaN:
        hist =np.histogram(gt.ravel(), bins=bins_hist)[0]#-> len:n_classes
        iou[hist==0]=np.nan

    return iou

def adjust_lr_one_epoch(optimizer, cur_iter, opt, max_iter):
    lr = opt.LR * ((1. - float(cur_iter) / max_iter) ** opt.LR_DECAY)
    optimizer.param_groups[0]['lr'] = lr
    optimizer.param_groups[0]['weight_decay'] = opt.WEIGHT_DECAY
    optimizer.param_groups[1]['lr'] = lr * 2.0  # bias LR
    return None


def train_one_epoch(train_loader, model, criterion, optimizer, lr_scheduler, device, epoch, opt):
    # avg_batch_time = AverageMeter("BatchTime", ":6.2f")
    # avg_data_time = AverageMeter("DataTime", ":6.2f")
    avg_train_loss = AverageMeter("Loss",  ":6.4f")
    avg_acc = AverageMeter("Acc", ":6.4f") # avg_acc5 = AverageMeter("Acc@5", ":6.2f")
    lr_meter = Meter("LR", ":.4e")
    progress = ProgressMeter(len(train_loader), [lr_meter, avg_train_loss, avg_acc], prefix="Epoch: [{}]".format(epoch))
    # progress = ProgressMeter(len(train_loader), [avg_batch_time, avg_data_time, avg_train_loss, avg_acc], prefix="Epoch: [{}]".format(epoch))

    model.train()

    # tic = time.time()
    for i, (inputs, targets) in enumerate(train_loader):
        # (inputs, targets) = next(iter(train_loader))
        # measure data loading time
        # avg_data_time.update(time.time() - tic)

        # compute outputs
        inputs, targets = inputs.to(device), targets.to(device) # inputs, gts = inputs.cuda(), gts.cuda()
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

        # measure batch time
        # avg_batch_time.update(time.time() - tic)

        if i % opt.PRINT_FREQ == 0:
            progress.display(i)
            # print('[epoch %d], [iter %d / %d], [loss %.5f], [lr %.10f], [time %.3f]' % (total_epoch, i + 1, num_iters, train_loss.avg, optimizer.param_groups[0]['lr'], time.time()-starttime))


def validate_one_epoch(val_loader, model, criterion, device, print_freq, epoch, bins_hist):
    # avg_batch_time = AverageMeter("BatchTime", ":6.2f")
    avg_val_loss = AverageMeter("Val_Loss", ":6.4f")
    avg_acc = AverageMeter("Acc", ":6.4f")
    avg_iou = AverageMeter("IOU", ":6.4f")
    progress = ProgressMeter(len(val_loader), [avg_val_loss, avg_acc, avg_iou], prefix="Val_epoch: [{}]".format(epoch))
    # progress = ProgressMeter(len(val_loader), [avg_batch_time, avg_val_loss, avg_acc, avg_iou], prefix="Val_epoch: [{}]".format(epoch))

    model.eval()

    # tic = time.time()
    with torch.no_grad():
        # (inputs, gts) = next(iter(val_loader))
        for i, (inputs, targets) in enumerate(val_loader):
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)

            # compute & record loss
            loss = criterion(outputs, targets)
            avg_val_loss.update(loss.item())

            # compute & record accuracy
            acc1 = _accuracy_from_output(outputs, targets, topk=(1,))# ->[]
            avg_acc.update(acc1[0])

            # compute & record miou
            gt =targets.data.squeeze(0).cpu().numpy()#(bs, 256,256)
            pred = outputs.data.max(1)[1].squeeze(1).squeeze(0).cpu().numpy()#(bs, 256,256)
            # _, pred = torch.max(outputs.data, dim=1) # pred = pred.squeeze(0).cpu().numpy()
            iou = compute_iou(pred, gt, bins_hist)
            avg_iou.update(iou.mean())

            # measure batch time
            # avg_batch_time.update(time.time() - tic)
            # tic = time.time()

            if i % print_freq == 0:
                progress.display(i)

    print(f"* Acc: {avg_acc.val:.3f}, IOU: {avg_iou.val:.3f}")
    return (avg_val_loss.val, avg_acc.val, avg_iou.val)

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
    parser = argparse.ArgumentParser(description="Train using .yaml config")
    parser.add_argument("-yaml", required=True, type=str, help="./config.yaml")
    args = parser.parse_args()

    # %% SETUP
    cfg = get_cfg_defaults()
    cfg.merge_from_file(args.yaml)

    # gpu_ids=np.arange(torch.cuda.device_count()) # CUDA_VISIBLE_DEVICES=0,1
    # device=torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    random_seed(cfg.TRAIN.SEEDS)
    device = torch.device(cfg.TRAIN.DEVICE)
    bins_hist = np.arange(len(cfg.DATASET.CLASSES)+1)

    # %% AUG
    aug_train = A.Compose([
        # A.RandomSizedCrop(height=size[0], width=size[1], p=1.0),
        A.RandomCrop(height=cfg.TRAIN.SIZE[0], width=cfg.TRAIN.SIZE[1], p=1.0),
        A.VerticalFlip(p=0.5),
        A.HorizontalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        A.Transpose(p=0.5),
        A.ShiftScaleRotate(p=0.2, rotate_limit=10, scale_limit=0.1),
        A.MedianBlur(p=0.2),
        A.CoarseDropout(p=0.2)
    ])
    aug_val = A.Compose([
        A.RandomCrop(height=cfg.VAL.SIZE[0], width=cfg.VAL.SIZE[1], p=1.0),
        A.VerticalFlip(p=0.5),
        A.HorizontalFlip(p=0.5),
        A.RandomRotate90(p=0.5)
    ])

    # %% LOAD MODEL
    model = load_model(in_channels=len(cfg.TRAIN.BANDS), n_classes=len(cfg.DATASET.CLASSES), model_name=cfg.MODEL.NAME, backbone=cfg.MODEL.BACKBONE, pretrained_local=cfg.MODEL.PRETRAINED)
    # model.load_state_dict(torch.load(os.path.join("/home/yil/Git_repo/noaa_sealion/outputDDCM/20213159/", snapshot_name)))
    # model.load_state_dict(torch.load(os.path.join(cfg.TRAIN.PATH_SAVE, snapshot_name)))
    model.to(device) # nn.DataParallel(model).to(device)

    # %% DATALOADER
    fpath_train_list = os.path.join(cfg.DPATH_SAVE, cfg.LIST_TRAIN)
    fpath_val_list = os.path.join(cfg.DPATH_SAVE, cfg.LIST_VAL)

    train_set = TrainSegmDataset(dpath_img=cfg.DATASET.DPATH_IMG, dpath_gt=cfg.DATASET.DPATH_GT, fpath_txt=fpath_train_list, opt=cfg.TRAIN, aug=aug_train, cache=True)
    val_set = TrainSegmDataset(dpath_img=cfg.DATASET.DPATH_IMG, dpath_gt = cfg.DATASET.DPATH_GT, fpath_txt=fpath_val_list, opt=cfg.VAL, aug=aug_val, cache=True)

    train_loader = torch.utils.data.DataLoader(train_set, batch_size=cfg.TRAIN.BATCH_SIZE_PER_GPU, num_workers=cfg.NUM_WORKERS, shuffle=True, pin_memory=True)
    val_loader = torch.utils.data.DataLoader(val_set, batch_size=cfg.VAL.BATCH_SIZE_PER_GPU, num_workers=cfg.NUM_WORKERS)

    # DEBUG
    # inputs, gts = next(iter(train_loader))
    # len(train_loader) # n_samples/batch_size
    # img = inputs[0,:3,:,:].numpy().transpose((1,2,0))
    # gt = gts[0,:,:].numpy()

    # fig, ax = plt.subplots(1, 2, constrained_layout=True, figsize=(10,5))
    # (ax1, ax2) = ax.flatten()
    # ax1.imshow(img)
    # ax1.set_title("Band: RGB")
    # ax2.imshow(gt)
    # ax2.set_title("GT")
    # plt.show()
    # plt.close()

    # %% OPTIMZER
    criterion = ACW_loss(ignore_index=cfg.DATASET.IGNORE_INDEX).to(device)
    params = init_params_lr(model, cfg.TRAIN)
    optimizer = torch.optim.Adam(params, amsgrad=True) # optimizer=torch.optim.Adam(model.parameters(), lr=cfg.LR, amsgrad=True)
    lr_scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=cfg.TRAIN.STEPS, gamma=cfg.TRAIN.GAMMA)

    max_iter = cfg.TRAIN.MAX_EPOCH* len(train_loader)

    # %% TRAIN
    now = datetime.datetime.today()
    now_str = f"{now:%Y-%m-%d-%H%M}" # now.strftime("%Y-%m-%d-%H%M")
    dpath_output = os.path.join(cfg.DPATH_SAVE, now_str)
    fpath_record = os.path.join(dpath_output, "best_record.txt")
    os.makedirs(dpath_output, exist_ok=True)

    best_record = {'epoch': 0, 'lr': 0, 'loss': 0, 'acc': 0, 'iou': 0}

    lines = cfg.dump()
    with open(os.path.join(dpath_output, now_str+".yaml"), "w") as f:
        f.write(lines)

    i_save=1
    save_interval = int(cfg.TRAIN.MAX_EPOCH*cfg.TRAIN.SAVE_FREQ)
    for epoch in range(cfg.TRAIN.MAX_EPOCH):
        # keep lr above certain level
        cfg.TRAIN.LR = optimizer.param_groups[0]['lr']
        if cfg.TRAIN.LR < 3.28e-6:
            cfg.TRAIN.LR = float(3.08e-6 / np.sqrt(3.0))

        train_one_epoch(train_loader, model, criterion, optimizer, lr_scheduler, device, epoch, cfg.TRAIN)

        mloss, macc, miou = validate_one_epoch(val_loader, model, criterion, device, cfg.TRAIN.PRINT_FREQ, epoch, bins_hist)

        # update lr
        lr_scheduler.step()

        # save best_record & model
        if macc > best_record["acc"] or miou > best_record["iou"]:
            update_best_record(best_record, epoch=epoch, loss=mloss, acc=macc, iou=miou)

            with open(fpath_record, 'a') as f:
                line="epoch_{epoch}_loss_{loss:.6f}_acc_{acc:.4f}_iou_{iou:.4f}".format(**best_record)
                # line="%d, %.5f, %.5f, %.5f"% tuple(best_record.values())
                f.write(line + '\n')

            torch.save(model.state_dict(), os.path.join(dpath_output, 'model_best.pth'))
            print("Best record and model updated!")
        elif epoch == save_interval*i_save:
            torch.save(model.state_dict(), os.path.join(dpath_output, f'model_epoch_{epoch}.pth'))
            i_save += 1
        else:
            torch.save(model.state_dict(), os.path.join(dpath_output, 'model_current.pth'))


# %% END
