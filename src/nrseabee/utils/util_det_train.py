# %% FUNC
# ref: https://github.com/pytorch/vision/blob/main/references/detection/engine.py
import math
import numpy as np
import random
import torch
from torch.backends import cudnn

# %% TRAIN_ONE_EPOCH

global_iter = 0


def train_one_epoch(model, optimizer, scheduler, data_loader, device_primary, epoch, loss_scalings_dict=None, grad_clip=None, writer=None):
    global global_iter
    model.train()

    for images, targets in data_loader:
        images = [image.to(device_primary) for image in images]  # Move images to the primary device
        targets = [{k: v.to(device_primary) for k, v in t.items()} for t in targets]  # .. as well as the targets

        if isinstance(model, torch.nn.DataParallel):
            # Convert images into a single tensor so that DataParallel can split it across GPUs
            images = torch.stack(images).to(device_primary)  # Shape: [batch_size, 3, H, W]

        loss_dict = model(images, targets)

        if loss_scalings_dict:
            for key in loss_scalings_dict.keys():
                loss_dict[key] *= loss_scalings_dict[key]
        loss = sum(loss for loss in loss_dict.values())
        if loss.numel() > 1:
            loss = loss.mean()  # Reduce across all GPUs

        assert math.isfinite(loss), f"Loss is {loss}, stopping training"

        if writer is not None:
            writer.add_scalar('loss_total', loss.item(), global_iter)
            writer.add_scalar('lr', optimizer.param_groups[0]["lr"], global_iter)
            writer.add_scalar('epoch', epoch, global_iter)
            for losskey, lossval in loss_dict.items():
                scalar_loss = lossval.sum().item() if lossval.numel() > 1 else lossval.item()  # Reduce across all GPUs
                writer.add_scalar(losskey, scalar_loss, global_iter)

        del images, targets

        optimizer.zero_grad()
        loss.backward()

        # Calculate and store the cumulative gradient norms
        total_norm = 0
        for p in model.parameters():
            if p.grad is not None:
                param_norm = p.grad.data.norm(2)
                total_norm += param_norm.item() ** 2
        total_norm = total_norm ** 0.5
        if writer is not None:
            writer.add_scalar('grad_norm', total_norm, global_iter)

        if grad_clip:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)

        optimizer.step()
        if scheduler:
            scheduler.step()
        global_iter += 1

    return


def train_one_epoch_with_warmup(model, optimizer, lr_scheduler, data_loader, device_primary, epoch, loss_scalings_dict=None, grad_clip=None, writer=None):
    global global_iter
    model.train()

    scheduler_warmup = None
    if epoch == 0:
        scheduler_warmup = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=1.0/1000, total_iters=(min(500, len(data_loader)-1)))

    for images, targets in data_loader:
        images = [image.to(device_primary) for image in images]  # Move images to the primary device
        targets = [{k: v.to(device_primary) for k, v in t.items()} for t in targets]  # .. as well as the targets

        if isinstance(model, torch.nn.DataParallel):
            # Convert images into a single tensor so that DataParallel can split it across GPUs
            images = torch.stack(images).to(device_primary)  # Shape: [batch_size, 3, H, W]

        loss_dict = model(images, targets)

        if loss_scalings_dict:
            for key in loss_scalings_dict.keys():
                loss_dict[key] *= loss_scalings_dict[key]
        loss = sum(loss for loss in loss_dict.values())
        if loss.numel() > 1:
            loss = loss.mean()  # Reduce across all GPUs

        assert math.isfinite(loss), f"Loss is {loss}, stopping training"

        if writer is not None:
            writer.add_scalar('loss_total', loss.item(), global_iter)
            writer.add_scalar('lr', optimizer.param_groups[0]["lr"], global_iter)
            writer.add_scalar('epoch', epoch, global_iter)
            for losskey, lossval in loss_dict.items():
                scalar_loss = lossval.sum().item() if lossval.numel() > 1 else lossval.item()  # Reduce across all GPUs
                writer.add_scalar(losskey, scalar_loss, global_iter)

        del images, targets

        optimizer.zero_grad()
        loss.backward()

        # Calculate and store the cumulative gradient norms
        total_norm = 0
        for p in model.parameters():
            if p.grad is not None:
                param_norm = p.grad.data.norm(2)
                total_norm += param_norm.item() ** 2
        total_norm = total_norm ** 0.5
        if writer is not None:
            writer.add_scalar('grad_norm', total_norm, global_iter)

        if grad_clip:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)

        optimizer.step()
        if scheduler_warmup:
            scheduler_warmup.step()
        elif lr_scheduler:
            lr_scheduler.step()
        global_iter += 1

    return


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
