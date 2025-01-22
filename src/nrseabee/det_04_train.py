# %% LIB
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

from nrseabee.det_defaults import get_cfg_defaults
from nrseabee.dataset.DetDataset import MultitaskDetDataset, collate_fn
from nrseabee.utils.util_io import save_model, export_model, load_model

import shutil
from torch.utils.tensorboard import SummaryWriter
import os
from nrseabee.model.model_multitask_rcnn import create_fasterrcnn_resnet50_fpn_v2_multitask, create_fasterrcnn_resnet101_fpn_multitask
import cv2
from nrseabee.utils.util_det_train import train_one_epoch, train_one_epoch_with_warmup
from nrseabee.utils.util_det_eval import evaluate_one_epoch


TIMESTAMP_FMT = "%Y-%m-%d-%H%M"

# %% FUNC
def default_model_id():
    return datetime.datetime.now().strftime(TIMESTAMP_FMT)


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


# %% MAIN
def train_model(dpath_output, idict, cfg, log_file=None, verbose=True):

    # TODO: Consider alternative to copy-pasting these values to the config
    cfg.DATASET.CLASSES_SUBTASKS = idict.dataset.classes_subtasks
    cfg.DATASET.IGNORE_LABEL_FOR_EACH_SUB_TASK = idict.dataset.ignore_id_for_each_sub_task
    cfg.DATASET.SUB_TASKS_MAIN_CLASS_DEPENDENT = idict.dataset.sub_tasks_main_class_dependent
    cfg.DATASET.MULTITASK_CATEGORY_ID_NAMES = idict.dataset.multitask_category_id_names
    cfg.DATASET.CLASSES = idict.dataset.classes
    cfg.DATASET.TRAIN.FPATHS_COCO = idict.dataset.train.fpaths_coco
    cfg.DATASET.TRAIN.DPATHS_IMG = idict.dataset.train.dpaths_img
    cfg.DATASET.VAL.FPATHS_COCO = idict.dataset.val.fpaths_coco
    cfg.DATASET.VAL.DPATHS_IMG = idict.dataset.val.dpaths_img
    cfg.INITIAL_MODEL = 'none' if idict.model.pretrained.lower() == 'none' else os.path.join(cfg.DPATH_PRETRAINED, idict.model.pretrained)

    loss_scalings_dict = {a[0]: float(a[1]) for a in [a.split('::::') for a in cfg.TRAIN.LOSS_SCALINGS_DICT]} if cfg.TRAIN.LOSS_SCALINGS_DICT else None

    grad_clip = cfg.TRAIN.GRAD_CLIP if cfg.TRAIN.GRAD_CLIP else None

    if cfg.DATASET.CLASSES_SUBTASKS or cfg.DATASET.IGNORE_LABEL_FOR_EACH_SUB_TASK:
        assert len(cfg.DATASET.CLASSES_SUBTASKS) == len(cfg.DATASET.IGNORE_LABEL_FOR_EACH_SUB_TASK), f'Number of subtasks in cfg.DATASET.CLASSES_SUBTASKS != number in cfg.DATASET.IGNORE_LABEL_FOR_EACH_SUB_TASK'

    assert cfg.TRAIN.BATCH_SIZE % len(cfg.TRAIN.DEVICE) == 0, "Batch size must be divisible by the number of GPUs"

    random_seed(cfg.TRAIN.SEEDS)

    # Define a new print function to allow such calls to be logged
    def _logprint(s):
        if log_file:
            log_file.write(f'[{datetime.datetime.now().strftime("%Y%m%d-%H%M%S")}] ' + s + '\n')
        if verbose:
            print(s)

    _logprint(f'Started: {datetime.datetime.now().strftime("%Y%m%d-%H%M%S")}\n')

    # %% AUG
    inital_crop_pad = 320  # Extra samples for each dimension in the initial-step cropping [used to avoid rotation and scaling border]
    aug_train = A.Compose([
        A.RandomCrop(height=cfg.TRAIN.SIZE[0]+inital_crop_pad, width=cfg.TRAIN.SIZE[1]+inital_crop_pad),
        A.ShiftScaleRotate(shift_limit=0, scale_limit=0.1, rotate_limit=20, border_mode=cv2.BORDER_CONSTANT, value=0, p=0.5),
        A.CenterCrop(height=cfg.TRAIN.SIZE[0], width=cfg.TRAIN.SIZE[1]),
        # .. then the usual suspects ..
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomBrightnessContrast(0.3, 0.3, brightness_by_max=True, p=0.8),
        A.HueSaturationValue(hue_shift_limit=10),
        # .. and then some ..
        A.GaussianBlur(blur_limit=(1, 7), p=0.2),
        A.GaussNoise(var_limit=(0, 25), p=0.15),
    ], bbox_params={'format': 'pascal_voc', 'min_visibility': 0.4, 'label_fields': ['labels']})
    aug_val = A.Compose([
        A.RandomCrop(height=cfg.TRAIN.SIZE[0], width=cfg.TRAIN.SIZE[1]),
    ], bbox_params={'format': 'pascal_voc', 'min_visibility': 0.4, 'label_fields': ['labels']})

    # Parse the CLASSES_SUBTASKS strings and place in a dict, for e.g. comparison with that found in the input multitask coco file
    class_subtask_names = [subtask_str.split(':')[0] for subtask_str in cfg.DATASET.CLASSES_SUBTASKS]
    class_subtask_name_to_classes = {subtask_str.split(':')[0]: subtask_str.split(':')[1].split(',') for subtask_str in cfg.DATASET.CLASSES_SUBTASKS}

    train_set = MultitaskDetDataset(cfg, aug=aug_train, cache=False, mode='train', multitask_category_id_names=cfg.DATASET.MULTITASK_CATEGORY_ID_NAMES)
    if cfg.TRAIN.CLASS_FREQUENCY_WEIGHTED_FOCAL_LOSS:
        class_frequencies = train_set.get_class_frequencies()
        _logprint(f'Class frequencies:')
        _logprint(str(class_frequencies))
        max_class_id = max(class_frequencies.keys())
        frequencies_array = np.zeros(max_class_id + 1, dtype=np.float32)
        for class_id, count in class_frequencies.items():
            frequencies_array[class_id] = count  # Use class_id directly as the index
        frequencies_array += 0.05 * np.sum(frequencies_array)  # Add 5% of the total count to all classes as a dampening factor
        class_weights = 1 / frequencies_array
        class_weights = class_weights / np.sum(class_weights)  # Make weights sum to 1
        class_weights[0] = 1/(len(class_frequencies)+1)  # Set the background class to have a weight equal to 1/(n_classes+1)
        class_weights = class_weights / np.sum(class_weights)  # Make weights sum to 1
        _logprint(f'Final class weights:')
        _logprint(str(class_weights))
    else:
        class_weights = None

    # Create a model with the extended, multi-task-handling RoiHeads
    n_classes_per_sub_task = [len(class_subtask_name_to_classes[subtask]) for subtask in class_subtask_names]
    if cfg.TRAIN.ARCHITECTURE == 'fasterrcnn_resnet50_fpn_v2_multitask':
        model = create_fasterrcnn_resnet50_fpn_v2_multitask(len(cfg.DATASET.CLASSES), n_classes_per_sub_task, cfg.DATASET.IGNORE_LABEL_FOR_EACH_SUB_TASK, cfg.DATASET.SUB_TASKS_MAIN_CLASS_DEPENDENT, min_size=np.min(cfg.TRAIN.SIZE), max_size=np.max(cfg.TRAIN.SIZE), class_weights=class_weights)
    else:
        model = create_fasterrcnn_resnet101_fpn_multitask(len(cfg.DATASET.CLASSES), n_classes_per_sub_task, cfg.DATASET.IGNORE_LABEL_FOR_EACH_SUB_TASK, cfg.DATASET.SUB_TASKS_MAIN_CLASS_DEPENDENT, min_size=np.min(cfg.TRAIN.SIZE), max_size=np.max(cfg.TRAIN.SIZE), class_weights=class_weights)

    if cfg.INITIAL_MODEL and not cfg.INITIAL_MODEL.lower() == 'none':
        state_dict, meta, model_cfg = load_model(cfg.INITIAL_MODEL)
        model.load_state_dict(state_dict)
        _logprint(f'NOTE: Loaded the following model as a starting point: {cfg.INITIAL_MODEL}')

    class ParallelWrapModel(torch.nn.Module):
        def __init__(self, model):
            super().__init__()
            self.model = model

        def forward(self, images, targets=None):
            if not isinstance(images, list):
                images = [images[i] for i in range(images.size(0))]  # Turn images (back) into a list of tensors

            # Call the underlying model
            if targets is not None:
                return self.model(images, targets)
            else:
                return self.model(images)

        def __getattr__(self, name):
            # Avoid recursion when accessing `model`
            if name == "model":
                return super().__getattr__(name)
            # Forward other attributes to the wrapped model
            return getattr(self.model, name)

    device_primary = torch.device(f"cuda:{cfg.TRAIN.DEVICE[0]}" if torch.cuda.is_available() else "cpu")
    model = model.to(device_primary)  # Move model to the primary device
    if len(cfg.TRAIN.DEVICE) > 1:
        model = torch.nn.DataParallel(ParallelWrapModel(model), device_ids=cfg.TRAIN.DEVICE)
    else:
        model = model.to(device_primary)

    # Do some .json-config consistency checks | TODO: Consider doing this for the validation data as well
    cfg.DATASET.CLASSES = [str(c) for c in cfg.DATASET.CLASSES]  # Ensuring that labels are treated as strings
    assert cfg.DATASET.CLASSES == list(train_set.dict_catId.values()), \
        f"cfg.DATASET.CLASSES != values in coco files. they should be {list(train_set.dict_catId.values())}. Change that and try again."
    for subtask in class_subtask_names:
        assert class_subtask_name_to_classes[subtask] == train_set.get_subtask_category_names(subtask), f'cfg.DATASET.CLASSES_SUBTASKS not matching that in input multitask coco file. Failed at "{subtask}".'

    if cfg.DATASET.VAL.PORTION_OF_TRAINSET > 0:
        _logprint(f'NOTE: Randomly chopping off {cfg.DATASET.VAL.PORTION_OF_TRAINSET*100:0.1f}% from the training set and using it for validation!')
        n = len(train_set)
        n_val = int(np.floor(n*cfg.DATASET.VAL.PORTION_OF_TRAINSET))
        n_train = n - n_val
        train_set, val_set = torch.utils.data.random_split(train_set, [n_train, n_val])
    else:
        _logprint(f'cfg.DATASET.VAL.FPATHS_COCO={cfg.DATASET.VAL.FPATHS_COCO}')
        if cfg.DATASET.VAL.FPATHS_COCO is None or cfg.DATASET.VAL.FPATHS_COCO == ['None']:
            # If validation set is not provided, set it equal to the train set, however ensure we never evaluate
            _logprint('Note: No validation set found.  Will not run evaluation code!')
            val_set = train_set
            cfg.VAL.N_FREQ = 1e7
        else:
            val_set = MultitaskDetDataset(cfg, aug=aug_val, cache=False, mode='val', multitask_category_id_names=cfg.DATASET.MULTITASK_CATEGORY_ID_NAMES)

    _logprint(f' len(train_set)={len(train_set)}, len(val_set)={len(val_set)}')

    # Write to file n examples of the training data, showcasing the augmentations
    N_AUG_TO_FILE = 0
    if N_AUG_TO_FILE > 0:
        from PIL import Image, ImageDraw
        dpath_output_aug = dpath_output / 'aug_examples'
        dpath_output_aug.mkdir(exist_ok=True, parents=True)
        shuffled_indices = random.sample(range(len(train_set)), N_AUG_TO_FILE)
        for ii in range(N_AUG_TO_FILE):
            img, anns = train_set[shuffled_indices[ii]]
            img_pil = Image.fromarray((img.permute(1, 2, 0).numpy() * 255).astype(np.uint8))
            draw = ImageDraw.Draw(img_pil)
            for bb in anns['boxes']:
                bb = bb.numpy()
                draw.rectangle([(bb[0], bb[1]), (bb[2], bb[3])], outline="red", width=2)
            img_pil.save(str(dpath_output_aug / f'aug_train_example_{ii}.jpg'))

    # %% DATALOADER
    train_loader = torch.utils.data.DataLoader(train_set, batch_size=cfg.TRAIN.BATCH_SIZE, num_workers=cfg.NUM_WORKERS, collate_fn=collate_fn, shuffle=True, pin_memory=True, prefetch_factor=2)
    val_loader = torch.utils.data.DataLoader(val_set, batch_size=cfg.VAL.BATCH_SIZE, num_workers=cfg.NUM_WORKERS, collate_fn=collate_fn)

    # %% OPTIMIZER
    opt_name = cfg.TRAIN.OPT
    if opt_name.startswith("SGD"):
        optimizer = torch.optim.SGD(model.parameters(), lr=cfg.TRAIN.LR, momentum=cfg.TRAIN.MOMENTUM,
                                    weight_decay=cfg.TRAIN.WEIGHT_DECAY, nesterov="nesterov" in opt_name)
    elif opt_name.lower() == "adamw":
        optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.TRAIN.LR, weight_decay=cfg.TRAIN.WEIGHT_DECAY)
    else:
        raise RuntimeError(f"Invalid optimizer {opt_name}. Only SGD and AdamW are supported.")

    # %% LR scheduler
    lr_name = cfg.TRAIN.LR_SCHEDULER.lower()
    if lr_name.startswith("cyclic"):
        scheduler = torch.optim.lr_scheduler.CyclicLR(optimizer, base_lr=cfg.TRAIN.LR_MIN, max_lr=cfg.TRAIN.LR,
                                                            step_size_up=len(train_loader)//2, mode="triangular2")
    elif lr_name.startswith("lambda"):
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda epoch: max(0.998 ** epoch, cfg.TRAIN.LR_MIN))
    elif lr_name.startswith("multi"):
        scheduler = torch.optim.lr_scheduler.MultiplicativeLR(optimizer, lr_lambda=lambda epoch: 0.65 ** epoch)
    elif lr_name.startswith("steplr"):
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=cfg.TRAIN.STEPS, gamma=cfg.TRAIN.GAMMA)
    elif lr_name.startswith("cosine"):
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.TRAIN.MAX_EPOCH)
    else:
        raise RuntimeError(f'Invalid lr scheduler "{lr_name}". Only "cyclic", "lambda", "multi","steplr", and "cosine" are supported.')

    # Copy the current script to dpath_output (and add a timestamp as well)
    copied_script_name = time.strftime("%Y%m%d_%H%M") + '_' + os.path.basename(__file__)
    shutil.copy(__file__, os.path.join(dpath_output, copied_script_name))
    # ... and similarly for the model_multitask_rcnn.py file
    copied_model_script_name = time.strftime("%Y%m%d_%H%M") + '_' + os.path.basename('model_multitask_rcnn.py')
    shutil.copy(os.path.join(os.path.dirname(__file__), 'model', 'model_multitask_rcnn.py'), os.path.join(dpath_output, copied_model_script_name))

    writer = SummaryWriter(dpath_output)  # Use tensorbard as metric logger
    _logprint(f'Logging using tensorbard [log_dir={dpath_output}]')

    # %% TRAIN
    best_AP50 = -1
    for epoch in range(cfg.TRAIN.MAX_EPOCH):
        _logprint(f'Starting epoch {epoch} / {cfg.TRAIN.MAX_EPOCH} .. [n_iterations={len(train_loader)}]')
        if lr_name.startswith("cyclic"): # or opt_name.lower() == "adamw":
            train_one_epoch(model, optimizer, scheduler, train_loader, device_primary, epoch, loss_scalings_dict=loss_scalings_dict, grad_clip=grad_clip, writer=writer)
        else:
            if isinstance(scheduler, torch.optim.lr_scheduler.StepLR):
                train_one_epoch_with_warmup(model, optimizer, None, train_loader, device_primary, epoch, loss_scalings_dict=loss_scalings_dict, grad_clip=grad_clip, writer=writer)
            else:
                train_one_epoch_with_warmup(model, optimizer, scheduler, train_loader, device_primary, epoch, loss_scalings_dict=loss_scalings_dict, grad_clip=grad_clip, writer=writer)
            scheduler.step()

        if (cfg.VAL.N_FREQ < 1e7) and (epoch % cfg.VAL.N_FREQ == 0):
            _logprint(f'Validating.. [n_iterations={len(val_loader)} x {cfg.VAL.N_REP_EPOCHS}]')
            eval, eval_single_class, accuracy_per_subtask, n_subs_correct, n_subs_incorrect, n_subs_ignore = evaluate_one_epoch(model, val_loader, device_primary, n_epochs=cfg.VAL.N_REP_EPOCHS, score_threshold=idict.score_threshold)
            writer.add_scalar('AP', eval.stats[0], epoch)  # Average Precision  (AP) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ]
            writer.add_scalar('AP50', eval.stats[1], epoch)  # Average Precision  (AP) @[ IoU=0.50      | area=   all | maxDets=100 ]
            writer.add_scalar('AR', eval.stats[8], epoch)  # Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ]
            writer.add_scalar('AP50_SINGLE_CLASS', eval_single_class.stats[1], epoch)  # Average Precision  (AP) @[ IoU=0.50      | area=   all | maxDets=100 ] | NOT: Single class!
            for ii in range(len(class_subtask_names)):
                writer.add_scalar(f'accuracy_{class_subtask_names[ii]}', accuracy_per_subtask[ii], epoch)
                writer.add_scalar(f'n_{class_subtask_names[ii]}', n_subs_correct[ii]+n_subs_incorrect[ii], epoch)
                writer.add_scalar(f'n_ignore_{class_subtask_names[ii]}', n_subs_ignore[ii], epoch)

            if eval.stats[1] > best_AP50:  # Uses AP50 as exact placing is less important for our case
                # TODO: Replace singly best AP on val set with a somehow smoothed variant
                if isinstance(model, torch.nn.DataParallel):
                    save_model(dpath_output / 'model_best.zip', model.module.state_dict(), dict(), cfg)  # Skip wrapper
                else:
                    save_model(dpath_output / 'model_best.zip', model.state_dict(), dict(), cfg)
                _logprint(f'Best model (lowest AP50 on validation set) updated @epoch-{epoch}: ' + str(dpath_output) + '/model_best.zip')
                best_AP50 = eval.stats[1]

        if epoch % cfg.TRAIN.SAVE_FREQ == 0:
            save_model(dpath_output / f'model_epoch_{epoch}.zip', model.state_dict(), dict(), cfg)
            _logprint('saved:' + str(dpath_output) + f'/model_epoch_{epoch}.zip')

        # Always update the model_current.zip file
        if isinstance(model, torch.nn.DataParallel):
            save_model(dpath_output / 'model_current.zip', model.module.state_dict(), dict(), cfg)  # Skip wrapper
        else:
            save_model(dpath_output / 'model_current.zip', model.state_dict(), dict(), cfg)
        _logprint('saved:' + str(dpath_output) + '/model_current.zip')

    if best_AP50 >= 0:
        return dpath_output / 'model_best.zip'
    else:
        # If validation set not provided, return the end-of-training model
        return dpath_output / 'model_current.zip'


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

    cfg.setdefault('')

    # Create a log file and start the training
    log_filename = dpath_work / "LOG_train.txt"
    with open(log_filename, 'w') as log_file:
        print('Created log file: {}'.format(log_filename))
        dpath_best = train_model(dpath_work, idict, cfg, log_file)

    export_model(dpath_best, model_id, cfg)

    if output is not None:
        with open(output, "w") as fid:
            fid.write(idict.dump())
