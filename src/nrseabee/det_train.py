# %% LIB
import argparse
import copy
import time
import datetime
from pathlib import Path
import csv
from itertools import zip_longest

import numpy as np
import torch
import albumentations as A

from det_defaults import get_cfg_defaults
from dataset.DetDataset import DetDataset, collate_fn
from model.model_torchvision_FasterRCNN import load_model_torchvision
from utils.util_logger import MetricLogger
from utils.util_train import train_one_epoch, train_one_epoch_with_warmup, random_seed
from utils.util_eval import evaluate_one_epoch

# %% MAIN
def main(args):
    cfg = get_cfg_defaults()
    cfg.merge_from_file(args.yaml)
    device = torch.device(cfg.TRAIN.DEVICE if torch.cuda.is_available() else "cpu")
    random_seed(cfg.TRAIN.SEEDS)

    # %% AUG
    if cfg.TRAIN.AUG:
        aug_train = A.Compose([A.RandomCrop(height=cfg.TRAIN.SIZE[0], width=cfg.TRAIN.SIZE[1], always_apply=True), A.GaussNoise(var_limit=(100, 150), p=0.5), A.HorizontalFlip(p=0.5), A.VerticalFlip(p=0.5), A.HueSaturationValue(0.5)], bbox_params=A.BboxParams(format='pascal_voc', min_visibility=0.8, label_fields=['labels']))
        aug_val = A.Compose([A.RandomCrop(height=cfg.VAL.SIZE[0], width=cfg.VAL.SIZE[1], always_apply=True)], bbox_params=A.BboxParams(format='pascal_voc', min_visibility=0.8, label_fields=['labels']))
    else:
        aug_train = None
        aug_val = None

    # %% DATALOADER
    train_set = DetDataset(cfg, aug=aug_train, cache=True, mode='train')
    assert cfg.DATASET.CLASSES == list(train_set.dict_catId.values()), f"cfg.DATASET.CLASSES != values in coco files. they should be {list(train_set.dict_catId.values())}. Change that and try again."
    val_set = DetDataset(cfg, aug=aug_val, cache=True, mode='val')

    train_loader = torch.utils.data.DataLoader(train_set, batch_size=cfg.TRAIN.BS, num_workers=cfg.NUM_WORKERS, collate_fn=collate_fn, shuffle=True, pin_memory=True)
    val_loader = torch.utils.data.DataLoader(val_set, batch_size=cfg.VAL.BS, num_workers=cfg.NUM_WORKERS, collate_fn=collate_fn)

    # %% LOAD MODEL
    model = load_model_torchvision(backbone="resnet50", n_classes=len(cfg.DATASET.CLASSES)+1)
    model.to(device)

    opt_name = cfg.TRAIN.OPT
    if opt_name.startswith("SGD"):
        optimizer = torch.optim.SGD(model.parameters(), lr=cfg.TRAIN.LR, momentum=cfg.TRAIN.MOMENTUM, weight_decay=cfg.TRAIN.WEIGHT_DECAY, nesterov="nesterov" in opt_name)
    elif opt_name == "adamw":
        optimizer = torch.optim.AdamW(parameters, lr=cfg.TRAIN.LR, weight_decay=cfg.TRAIN.WEIGHT_DECAY)
    else:
        raise RuntimeError(f"Invalid optimizer {opt_name}. Only SGD and AdamW are supported.")

    lr_name = cfg.TRAIN.LR_SCHEDULER.lower()
    if lr_name.startswith("cyclic"):
        scheduler = torch.optim.lr_scheduler.CyclicLR(optimizer, base_lr=cfg.TRAIN.LR_MIN, max_lr=cfg.TRAIN.LR, step_size_up=len(train_loader)//2, mode="triangular2")
    elif lr_name.startswith("lambda"):
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda epoch: max(0.995 ** epoch, cfg.TRAIN.LR_MIN))# change per iter
    elif lr_name.startswith("multi"):
        scheduler = torch.optim.lr_scheduler.MultiplicativeLR(optimizer, lr_lambda=lambda epoch: 0.65 ** epoch)
    elif lr_name.startswith("step"):
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=cfg.TRAIN.STEPS, gamma=cfg.TRAIN.GAMMA)
    elif lr_name.startswith("cosine"):
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.TRAIN.MAX_EPOCH)
    else:
        raise RuntimeError(f"Invalid lr scheduler '{lr_name}'. Only StepLR and CosineAnnealingLR are supported.")

    # %% DATETIME FOLDER
    now_str = datetime.datetime.today().strftime("%Y-%m-%d-%H%M")
    dpath_save = Path(cfg.DPATH_SAVE)
    dpath_record = dpath_save / now_str

    dpath_save.mkdir(exist_ok=True)
    dpath_record.mkdir(exist_ok=True)

    with open(dpath_record / (now_str+".yaml"), "w") as f:
        f.write(cfg.dump())

    fpath_record = dpath_record / "metric_logger.txt"
    metric_logger = MetricLogger(delimiter="  ")
    metric_logger.set_item(loss_batch=[], lr_batch=[], loss_epoch=[], lr_epoch=[], mP=[], mR=[], mF1=[])

    # %% TRAIN
    print_iters = int(cfg.PRINT_FREQ * len(train_loader))
    print_iters_val = int(cfg.PRINT_FREQ * len(val_loader))
    eval_params = {'iouThrs': [0.4,0.8], 'recThrs': [0, 0.7], 'maxDets': [100], 'areaRng': [[0**2, 1e5**2]], 'areaRngLbl': ['all']}
    best_f1 = -1
    save_interval = int(cfg.TRAIN.MAX_EPOCH * cfg.TRAIN.SAVE_FREQ)
    print("Start training")
    tic = time.time()
    for epoch in range(cfg.TRAIN.MAX_EPOCH):
        if lr_name.startswith("cyclic"):
            metric_logger = train_one_epoch(model, optimizer, scheduler, train_loader, device, epoch, print_iters, metric_logger)
        else:
            metric_logger = train_one_epoch_with_warmup(model, optimizer, scheduler, train_loader, device, epoch, print_iters, metric_logger)
            scheduler.step()

        losses_batch, lrs_batch = metric_logger.loss_batch, metric_logger.lr_batch
        metric_logger.append_item(loss_epoch=losses_batch[-1], lr_epoch=lrs_batch[-1])

        if epoch % cfg.VAL.N_FREQ == 0:
            Eval = evaluate_one_epoch(model, val_loader, device, epoch, print_iters, cfg.VAL.THRSH, eval_params)
            metric_logger.append_item(mP=Eval.stats[0], mR=Eval.stats[1], mF1=Eval.stats[2])

            # save best_record & model
            if Eval.stats[2] > best_f1:
                torch.save(model.state_dict(), dpath_record / 'model_best.pth')
                print(f'Best model updated @epoch-{epoch}: ', dpath_record / 'model_best.pth')
                best_f1 = Eval.stats[2]
            elif epoch % save_interval == 0:
                torch.save(model.state_dict(), dpath_record / f'model_epoch_{epoch}.pth')
                print('saved:', dpath_record / f'model_epoch_{epoch}.pth')
            else:
                torch.save(model.state_dict(), dpath_record / 'model_current.pth')
                print('saved:', dpath_record / 'model_current.pth')

    total_time_str = str(datetime.timedelta(seconds=int(time.time() - tic)))
    print(f"Training time {total_time_str}")

    # save logger
    dict_meters = copy.deepcopy(metric_logger.meters)
    keys = sorted(dict_meters.keys())
    with open(dpath_record / 'meters.csv', 'w') as f:
        writer = csv.writer(f, delimiter='\t')
        writer.writerow(keys)
        writer.writerow(zip_longest(*[dict_meters[_] for _ in keys]))

# %% ARGS
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train using .yaml config")
    parser.add_argument("-yaml", required=True, type=str, help="./config.yaml")
    args = parser.parse_args()
    main(args)
