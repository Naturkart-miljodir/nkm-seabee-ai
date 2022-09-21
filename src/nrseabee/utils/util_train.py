# %% FUNC 
# ref: https://github.com/pytorch/vision/blob/main/references/detection/engine.py
# ref:https://github.com/AlphaJia/pytorch-faster-rcnn/blob/943ef668facaacf77a4822fe79331343a6ebca2d/utils/train_utils.py#L264
import math

import numpy as np
import random
from matplotlib import pyplot as plt
import torch
from torch.backends import cudnn

from utils.util_dist import reduce_dict

# %% TRAIN_ONE_EPOCH
def train_one_epoch(model, optimizer, scheduler, data_loader, device, epoch, print_iters, metric_logger):
    "logger.meters = {'lr_batch':[],'loss_batch':[],'lr_epoch', 'loss_epoch', 'mP':[],'mR':[],'mF1':[]}"
    model.train()
    header = 'Epoch: [{}]'.format(epoch)

    count = 0
    # for images, targets in metric_logger.log_every(data_loader, print_iters, header):
    for images, targets in data_loader:
        images = list(image.to(device) for image in images)
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

        # try:
            # loss_dict = model(images, targets)
        # except:
            # breakpoint()
        loss_dict = model(images, targets)
        losses = sum(loss for loss in loss_dict.values())

        # reduce losses over all GPUs for logging purpose
        loss_dict_reduced = reduce_dict(loss_dict)
        loss_total = sum(_ for _ in loss_dict_reduced.values()).item()
        # if isinstance(train_loss, list):
            # train_loss.append(loss_total)
        assert math.isfinite(loss_total), f"Loss is {loss_total}, stopping training"

        optimizer.zero_grad()
        losses.backward()
        optimizer.step()

        # if scheduler is not None:
            # scheduler.step()

        lr = optimizer.param_groups[0]["lr"]
        # lr = scheduler.get_last_lr()
        # print loss & lr every N iters
        if count % print_iters == 0 or count == len(data_loader) - 1:
            print(f'Train: Epoch - {epoch:<3d} [{count:3d}/{len(data_loader)}] Losses: {loss_total:.5f}, LR: {lr:.8f}')

        metric_logger.append_item(loss_batch=loss_total, lr_batch=lr)#(**loss_dict_reduced)
        scheduler.step()
        count += 1

    return metric_logger

def train_one_epoch_with_warmup(model, optimizer, lr_scheduler, data_loader, device, epoch, print_iters, metric_logger):
    model.train()
    header = 'Epoch: [{}]'.format(epoch)

    scheduler2 = None
    if epoch == 0:
        scheduler2 = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=1.0/1000, total_iters=(min(500, len(data_loader)-1)))

    count = 0
    for images, targets in data_loader:
        images = list(image.to(device) for image in images)
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

        loss_dict = model(images, targets)
        losses = sum(loss for loss in loss_dict.values())

        # reduce losses over all GPUs for logging purpose
        loss_dict_reduced = reduce_dict(loss_dict)
        loss_total = sum(_ for _ in loss_dict_reduced.values()).item()
        # if isinstance(train_loss, list):
            # train_loss.append(loss_total)
        assert math.isfinite(loss_total), f"Loss is {loss_total}, stopping training"

        optimizer.zero_grad()
        losses.backward()
        optimizer.step()

        lr = optimizer.param_groups[0]["lr"]
        if count % print_iters == 0 or count == len(data_loader) - 1:
            print(f'Train: Epoch - {epoch:<3d} [{count:3d}/{len(data_loader)}] Losses: {loss_total:.5f}, LR: {lr:.8f}')

        metric_logger.append_item(loss_batch=loss_total, lr_batch=lr)#(**loss_dict_reduced)

        if scheduler2 is not None:
            scheduler2.step()
        else:
            lr_scheduler.step()

        count += 1

    return metric_logger

# %% PLOT
def plot_loss_and_lr(train_loss, learning_rate, save_dir):
    try:
        x = list(range(len(train_loss)))
        fig, ax1 = plt.subplots(1, 1)
        ax1.plot(x, train_loss, 'r', label='loss')
        ax1.set_xlabel("step")
        ax1.set_ylabel("loss")
        ax1.set_title("Train Loss and lr")
        plt.legend(loc='best')

        ax2 = ax1.twinx()
        ax2.plot(x, learning_rate, label='lr')
        ax2.set_ylabel("learning rate")
        ax2.set_xlim(0, len(train_loss))
        plt.legend(loc='best')

        handles1, labels1 = ax1.get_legend_handles_labels()
        handles2, labels2 = ax2.get_legend_handles_labels()
        plt.legend(handles1 + handles2, labels1 + labels2, loc='upper right')

        fig.subplots_adjust(right=0.8)
        fig.savefig(save_dir / 'loss_and_lr.png')
        plt.close()
        print("successful save loss curve! ")
    except Exception as e:
        print(e)


def plot_score(score, title, save_dir):
    try:
        plt.plot(list(range(len(score))), score, label='mAp')
        plt.xlabel('epoch')
        plt.ylabel(title)
        plt.title(f'Val: {title}')
        plt.xlim(0, len(score))
        plt.legend(loc='best')
        plt.savefig(save_dir / f'{title}.png')
        plt.close()
        print(f"successful save {title} curve!")
    except Exception as e:
        print(e)

# %% FUNC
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
