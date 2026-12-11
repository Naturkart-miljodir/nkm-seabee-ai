# %% LIB
import datetime
import math
import random
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from nrseabee.loss.yolo_type_loss import YoloMarginalTypeLoss
import albumentations as A
import click
import numpy as np
import pandas as pd
import torch
import yaml
from yacs.config import CfgNode as CN

from nrseabee.dataset.SegDataset import SegDataset
from nrseabee.config import load_config, write_training_config
from nrseabee.run_record import finish_run_record, start_run_record
from nrseabee.seg_band_order import (
    validate_checkpoint_metadata_band_order,
    validate_training_band_order,
)
from nrseabee.seg_constants import LOAD_CHECKPOINT_BAND_ORDERS
from nrseabee.seg_defaults import MODEL_SELECTION_METRICS
from nrseabee.utils.util_metrics import (
    AurocAccumulator,
    OodScoreAccumulator,
    SegCountAccumulator,
    compute_accuracy,
    compute_zero_filled_miou_batch,
)
from nrseabee.utils.util_graph import (
    create_class_hierarchy_matrix,
)
from nrseabee.utils.util_io import (
    export_model,
    import_model,
    load_model,
    model_exists,
    model_id_for_metric,
    save_model,
)
from nrseabee.utils.util_seg import (
    AverageMeter,
    Meter,
    ProgressMeter,
    build_criterion,
    get_level_indices,
    get_level_targets,
    load_seg_model,
    make_class_map,
    random_seed,
)


def seed_worker(worker_id):
    '''multi-process data loading
    ref: https://pytorch.org/docs/stable/notes/randomness.html#dataloader

    In albumentations >= 2.0 each Compose has its own RNG (np.random.default_rng
    + random.Random) that is independent of the global numpy/random state, so we
    must seed it explicitly via set_random_seed().
    '''
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)
    worker_info = torch.utils.data.get_worker_info()
    if worker_info is not None:
        dataset = worker_info.dataset
        if hasattr(dataset, 'aug') and dataset.aug is not None:
            dataset.aug.set_random_seed(worker_seed)

TIMESTAMP_FMT = "%Y-%m-%d-%H%M"

# %% FUNC
def default_model_id():
    return datetime.datetime.now().strftime(TIMESTAMP_FMT)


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


@dataclass
class BestCheckpoint:
    path: Path
    record: dict = field(default_factory=lambda: {
        'epoch': 0,
        'lr': 0,
        'loss': 0,
        'acc': float('-inf'),
        'iou': float('-inf'),
        'auroc': float('-inf'),
    })


def _update_best_checkpoint(metric, best_checkpoint, record, dpath_epoch, fpath_record):
    best_record = best_checkpoint.record
    metric_value = record[metric]
    best_value = best_record[metric]
    should_update = (
        metric_value > best_value
        or (math.isnan(metric_value) and not best_checkpoint.path.exists())
        or (not math.isnan(metric_value) and math.isnan(best_value))
    )
    if not should_update:
        return False

    best_record.update(record)
    best_record_text = (
        f"best_{metric} epoch_{best_record['epoch']}_"
        f"loss_{best_record['loss']:.6f}_"
        f"acc_{best_record['acc']:.4f}_"
        f"iou_{best_record['iou']:.4f}"
    )
    best_record_text += f"_auroc_{best_record['auroc']:.4f}"
    with open(fpath_record, 'a') as f:
        f.write(f"{best_record_text}\n")
    best_checkpoint.path.unlink(missing_ok=True)
    best_checkpoint.path.hardlink_to(dpath_epoch)
    return True

def train_one_epoch(
        train_loader,
        model,
        criterion,
        optimizer,
        lr_scheduler,
        device,
        epoch,
        max_iter,
        opt,
        n_annotated_classes,
        ignore_index,
        indices_level,
        ):
    train_loss = AverageMeter("Loss",  ":6.4f")
    train_avg_batch_acc = AverageMeter("Avg_Batch_Acc", ":6.4f")
    lr_meter = Meter("LR", ":.4e")
    progress = ProgressMeter(len(train_loader),
                             [lr_meter, train_loss, train_avg_batch_acc],
                             prefix="Epoch: [{}]".format(epoch))


    if isinstance(criterion, YoloMarginalTypeLoss):
        cl_hier_mat = criterion.class_hier_mat
        n_classes_all = cl_hier_mat.shape[0]

        # Create a vector containg the level for each class
        level = np.zeros((n_classes_all)).astype(np.uint16)
        level[criterion.ind_lev1.cpu().numpy()] = 0
        level[criterion.ind_lev2.cpu().numpy()] = 1
        level[criterion.ind_lev3.cpu().numpy()] = 2

        class_map = make_class_map(criterion, n_classes_all, ignore_index)
    else:
        n_classes_all = n_annotated_classes
        level = np.zeros((n_classes_all)).astype(np.uint16) # only one level
        class_map = None


    ood_accum = OodScoreAccumulator(n_classes_all, level, class_map, ignore_index)

    model.train()

    for i, (inputs, targets) in enumerate(train_loader):
        targets_highest_level = get_level_targets(targets, indices_level, ignore_index)

        inputs, targets = inputs.to(device), targets.to(device)
        outputs = model(inputs)

        # compute & record loss
        loss, _ = criterion(outputs, targets)
        train_loss.update(loss.item())

        # compute & record accuracy. evaluate() runs the hierarchical
        # post-processing once per batch; pred and ood_scores share that work.
        with torch.no_grad():
            pred, _, ood_scores = criterion.evaluate(outputs)
        pred = pred.cpu().numpy()
        acc1 = compute_accuracy(pred, targets_highest_level,
                                     ignore_index=ignore_index)
        train_avg_batch_acc.update(acc1)

        # compute gradient and optimizer step
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # adjust learning rate
        lr_scheduler.step()
        lr_meter.update(optimizer.param_groups[0]["lr"])

        ood_accum.update(ood_scores, targets)

        if i % opt.PRINT_FREQ == 0:
            progress.display(i)

    return ood_accum.compute_mean_std()

def validate_one_epoch(
        val_loader,
        model,
        criterion,
        device,
        print_freq,
        epoch,
        bins_hist,
        n_annotated_classes,
        ignore_index,
        indices_level,
        auroc_n_thresholds=256):
    val_loss = AverageMeter("Val_Loss", ":6.4f")
    # Per-batch pA/mIoU are biased (classes missing from a batch skew mIoU; batches
    # have unequal valid-pixel counts). Kept only for progress display — the
    # unbiased global pA/mIoU are computed once at epoch end below.
    val_avg_batch_acc = AverageMeter("Avg_Batch_Acc", ":6.4f")
    val_avg_batch_iou = AverageMeter("Avg_Batch_mIoU", ":6.4f")
    progress = ProgressMeter(len(val_loader),
                             [val_loss, val_avg_batch_acc, val_avg_batch_iou],
                             prefix="Val_epoch: [{}]".format(epoch))

    if isinstance(criterion, YoloMarginalTypeLoss):
        cl_hier_mat = criterion.class_hier_mat
        n_classes_all = cl_hier_mat.shape[0]

        # Create a vector containing the level for each class
        level = np.zeros((n_classes_all)).astype(np.uint16)
        level[criterion.ind_lev1.cpu().numpy()] = 0
        level[criterion.ind_lev2.cpu().numpy()] = 1
        level[criterion.ind_lev3.cpu().numpy()] = 2

        class_map = make_class_map(criterion, n_classes_all, ignore_index)

    else:
        n_classes_all = n_annotated_classes
        level = np.zeros((n_classes_all)).astype(np.uint16) # only one level
        class_map = None

    ood_accum = OodScoreAccumulator(n_classes_all, level, class_map, ignore_index)

    n_classes_highest_level = len(bins_hist) - 1  # L3 count for hierarchical, all classes for flat
    count_accum = SegCountAccumulator(n_classes_highest_level)
    auroc_accum = AurocAccumulator(
        n_classes=n_classes_highest_level,
        ignore_index=ignore_index,
        n_thresholds=auroc_n_thresholds,
    )

    model.eval()

    with torch.no_grad():
        for i, (inputs, targets) in enumerate(val_loader):
            targets_level = get_level_targets(
                targets, indices_level, ignore_index)
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)

            # compute & record loss
            loss, _ = criterion(outputs, targets)
            val_loss.update(loss.item())

            # one hierarchical post-processing pass per batch; pred / probs
            # / ood_scores are all derived from a single eval_hier call inside.
            pred, probs, ood_scores = criterion.evaluate(outputs)
            pred = pred.cpu().numpy()

            ood_accum.update(ood_scores, targets)

            # per-batch acc/mIoU (progress display only; see note at meter init)
            val_avg_batch_acc.update(compute_accuracy(pred, targets_level, ignore_index=ignore_index))
            val_avg_batch_iou.update(compute_zero_filled_miou_batch(pred, targets_level, bins_hist, ignore_index=ignore_index))

            # accumulate per-class counts for unbiased global pA / mIoU
            mask_valid = (targets_level != ignore_index).cpu().numpy()
            count_accum.update(targets_level.cpu().numpy()[mask_valid],
                             pred[mask_valid], bins_hist)

            auroc_accum.update(probs, targets_level)

            if i % print_freq == 0:
                progress.display(i)


    mean_scr, std_scr, has_scores = ood_accum.compute_mean_std()

    _, _, pixel_accuracy, mean_accuracy, mIoU, fIU = count_accum.compute_seg_scores_from_counts()

    auroc = auroc_accum.compute()

    print(f"* pA: {pixel_accuracy:.3f}, mA: {mean_accuracy:.3f}, "
          f"mIoU: {mIoU:.3f}, fIU: {fIU:.3f}, AUROC: {auroc:.3f}")
    return (val_loss.avg, pixel_accuracy, mean_accuracy, mIoU, fIU,
            mean_scr, std_scr, has_scores, auroc)


def load_model_train(idict, codes, cfg):
    model_name = cfg.MODEL.NAME
    in_channels = idict.dataset.n_bands
    if idict.model.classifier_type == "hierarchical":
        n_classes = len([c for c in codes if c >= 100000])
    else:
        n_classes = len(codes)

    band_order = validate_training_band_order(cfg, idict.dataset)
    checkpoint_id = cfg.MODEL.LOAD_CHECKPOINT
    expected_band_order = LOAD_CHECKPOINT_BAND_ORDERS[checkpoint_id]
    if expected_band_order is not None:
        if model_name.lower() != "unet":
            raise ValueError(
                f"MODEL.LOAD_CHECKPOINT={checkpoint_id!r} contains UNET weights, "
                f"but the configured model is {model_name!r}."
            )

    model = load_seg_model(
        in_channels=in_channels,
        n_classes=n_classes,
        model_cfg=cfg.MODEL,
    )

    if expected_band_order is not None:
        print(f"Load pretrained model '{checkpoint_id}'")
        fpath_model_pretrained = import_model(
            checkpoint_id,
            cfg,
            pretrained=True,
        )
        pre_dict, pre_meta, _ = load_model(
            fpath_model_pretrained,
            map_location=cfg.TRAIN.DEVICE,
        )
        validate_checkpoint_metadata_band_order(
            checkpoint_id=checkpoint_id,
            checkpoint_meta=pre_meta,
            model_band_order=band_order,
        )

        model_dict = model.state_dict()
        pre_dict = {
            k: v for k, v in pre_dict.items()
            if v.size() == model_dict[k].size()
        }
        model_dict.update(pre_dict)
        model.load_state_dict(model_dict)

    return model


# MAIN
def train_model(dpath_output, idict, cfg):
    datasetinfo = idict.dataset
    random_seed(cfg.TRAIN.SEEDS, deterministic=cfg.TRAIN.DETERMINISTIC)
    device = torch.device(cfg.TRAIN.DEVICE)
    codes = datasetinfo.codes

    # Resolve normalization parameters
    n_bands = datasetinfo.n_bands
    band_order = validate_training_band_order(cfg, datasetinfo)
    try:
        if cfg.DATASET.NORM_MEAN == "global_band_statistics":
            band_stats = datasetinfo.band_statistics.aggregate.bands
            norm_mean = [s['mean'] for s in band_stats]
            norm_std = [s['std'] for s in band_stats]
        else:
            norm_mean = list(cfg.DATASET.NORM_MEAN)
            norm_std = list(cfg.DATASET.NORM_STD)
            if len(norm_mean) != n_bands or len(norm_std) != n_bands:
                raise ValueError(f"Length mismatch: got {len(norm_mean)} values but need {n_bands}")
    except (TypeError, AttributeError, ValueError) as e:
        raise ValueError(
            f"Please set DATASET.NORM_MEAN and DATASET.NORM_STD in config for {n_bands} bands. "
            f"Use 'global_band_statistics' or a list of {n_bands} values. Error: {e}"
        )

    print("Using normalization:")
    print(pd.DataFrame({"mean": norm_mean, "std": norm_std}).rename_axis("band"))

    if idict.model.classifier_type == "hierarchical":

        loss_function = cfg.MODEL.LOSS
        class_hier_mat = create_class_hierarchy_matrix(codes)
        lev3_codes = [c for c in codes if c > 100000]
        bins_hist = np.arange(len(lev3_codes) + 1)  # TODO: Double-check if correct for YoloMarginalLoss
        indices_highest_level = get_level_indices(codes)[-1]
    else:  # classifier_type = "flat"
        loss_function = "combo"
        class_hier_mat = None
        indices_highest_level = None  # np.array([0])
        bins_hist = np.arange(len(codes) +1 )
    n_annotated_classes = len(datasetinfo.codes)


    print(f"n_annotated_classes: {len(codes)}")

    # AUG (cropping is handled inside SegDataset, not here)
    aug_train = A.Compose([
        A.VerticalFlip(p=0.5),
        A.HorizontalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        A.Transpose(p=0.5),
        A.CoarseDropout(p=0.2)
    ])

    # LOAD MODEL
    model = load_model_train(idict, codes, cfg)
    model.to(device)

    # DATALOADER
    # NB: sets are unordered!, this is why we need to use list() for reproducibility
    all_img_areas = list(datasetinfo.images.keys())
    test_img_areas = list(datasetinfo.test_areas)
    val_img_areas = list(datasetinfo.val_areas)
    train_img_areas = [area for area in all_img_areas
                       if area not in test_img_areas and area not in val_img_areas]

    # Make sure that the code runs if no validation areas are provided
    if len(val_img_areas) == 0:
        print("WARNING: No val_areas specified. Using training areas for validation.")
        val_img_areas = train_img_areas

    sample_subarea_by = cfg.TRAIN.SAMPLE_SUBAREA_BY
    if sample_subarea_by == "uniform":
        # TODO: implement other sampling strategies and remove this warning
        print(
            "TRAIN.SAMPLE_SUBAREA_BY is 'uniform': all subareas are sampled "
            "with equal probability regardless of size or annotation density. "
            "Consider implementing TRAIN.SAMPLE_SUBAREA_BY to either 'num_annotated_pixels' or 'subarea_size'."
        )

    train_set = SegDataset(
        datasetinfo,
        train_img_areas,
        n_samples=cfg.TRAIN.N_SAMPLES,
        ignore_index=cfg.DATASET.IGNORE_INDEX,
        aug=aug_train,
        cache=cfg.TRAIN.CACHE,
        crop_size=cfg.TRAIN.SIZE,
        sample_subarea_by=sample_subarea_by,
        norm_mean=norm_mean,
        norm_std=norm_std,
    )

    if cfg.VAL.FULL_VALIDATION_SET:
        val_set = SegDataset(
            datasetinfo,
            val_img_areas,
            n_samples=cfg.VAL.N_SAMPLES,
            ignore_index=cfg.DATASET.IGNORE_INDEX,
            cache=cfg.VAL.CACHE,
            norm_mean=norm_mean,
            norm_std=norm_std,
            use_sliding_window_for_dataset_iter=True,
            tile_size=cfg.VAL.SIZE,
        )
    else:
        val_set = SegDataset(
            datasetinfo,
            val_img_areas,
            n_samples=cfg.VAL.N_SAMPLES,
            ignore_index=cfg.DATASET.IGNORE_INDEX,
            cache=cfg.VAL.CACHE,
            crop_size=cfg.VAL.SIZE,
            norm_mean=norm_mean,
            norm_std=norm_std,
        )

    train_generator = torch.Generator()
    train_generator.manual_seed(cfg.TRAIN.SEEDS)
    train_loader = torch.utils.data.DataLoader(
        train_set,
        batch_size=cfg.TRAIN.BATCH_SIZE_PER_GPU,
        num_workers=cfg.NUM_WORKERS,
        shuffle=True, # does nothing since __getitem__ is random
        pin_memory=True,
        worker_init_fn=seed_worker,
        drop_last=True,
        persistent_workers=cfg.NUM_WORKERS > 0,
        generator=train_generator,
    )
    val_generator = torch.Generator()
    val_generator.manual_seed(cfg.TRAIN.SEEDS + 1)
    val_loader = torch.utils.data.DataLoader(
        val_set,
        batch_size=cfg.VAL.BATCH_SIZE_PER_GPU,
        num_workers=cfg.NUM_WORKERS,
        shuffle=False,
        worker_init_fn=seed_worker,
        drop_last=False,
        pin_memory=True,
        persistent_workers=cfg.NUM_WORKERS > 0,
        generator=val_generator,
    )

    # OPTIMZER
    criterion = build_criterion(loss_function, class_hier_mat,
                                codes, cfg,
                                device)
    params = init_params_lr(model, cfg.TRAIN)
    optimizer = torch.optim.AdamW(params) #, amsgrad=True)
    max_iter = cfg.TRAIN.MAX_EPOCH * len(train_loader)
    lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max_iter, eta_min=cfg.TRAIN.LR_MIN
    )
    ignore_index = cfg.DATASET.IGNORE_INDEX

    # TRAIN
    fpath_record = dpath_output / "best_record.txt"
    dpath_output.mkdir(exist_ok=True, parents=True)
    metrics_to_track = MODEL_SELECTION_METRICS

    best_checkpoints = {
        metric: BestCheckpoint(dpath_output / f"model_best_{metric}.zip")
        for metric in metrics_to_track
    }

    fpath_train_config = write_training_config(
        dpath_output, cfg, idict,
        areas={"train": train_img_areas, "val": val_img_areas, "test": test_img_areas},
    )

    dpath_current = dpath_output / 'model_current.zip'
    print('Starting training...')
    for epoch in range(cfg.TRAIN.MAX_EPOCH):
        mean_scr_train, std_scr_train, train_has_scores = train_one_epoch(
            train_loader,
            model,
            criterion,
            optimizer,
            lr_scheduler,
            device,
            epoch,
            max_iter,
            cfg.TRAIN,
            n_annotated_classes,
            ignore_index,
            indices_highest_level,
        )

        (mloss, pA, mA, mIoU, fIU,
         mean_scr_val, std_scr_val, val_has_scores, auroc) = validate_one_epoch(
            val_loader,
            model,
            criterion,
            device,
            cfg.TRAIN.PRINT_FREQ,
            epoch,
            bins_hist,
            n_annotated_classes,
            ignore_index,
            indices_highest_level,
            cfg.VAL.AUROC_N_THRESHOLDS,
        )

        # Prefer val-side stats where the class had data; fall back to train.
        mean_scr = mean_scr_train.copy()
        std_scr = std_scr_train.copy()
        has_valid_val_stats = (
            val_has_scores
            & np.isfinite(mean_scr_val)
            & np.isfinite(std_scr_val)
        )
        # TODO: validation OOD stats should be finite whenever val_has_scores is
        # true. Keep the train-side fallback for now so unexpected NaNs/Infs do
        # not poison saved metadata; trace the upstream numerical path later.
        mean_scr[has_valid_val_stats] = mean_scr_val[has_valid_val_stats]
        std_scr[has_valid_val_stats] = std_scr_val[has_valid_val_stats]

        output_meta = dict(
            epoch=epoch,
            loss=f"{mloss:.6f}",
            acc=f"{pA:.6f}",
            mA=f"{mA:.6f}",
            iou=f"{mIoU:.6f}",
            fIU=f"{fIU:.6f}",
            auroc=f"{auroc:.6f}",
            codes=datasetinfo["codes"],
            classes=datasetinfo["classes"],
            mean_scr=[f"{val:.6f}" for val in mean_scr],
            std_scr=[f"{val:.6f}" for val in std_scr],
            classifier_type=idict.model.classifier_type,
            loss_function=loss_function,
            class_definition_file=datasetinfo.class_definition_file,
            band_order=band_order,
            norm_mean=norm_mean,
            norm_std=norm_std,
        )
        record = dict(
            epoch=epoch, loss=mloss, acc=pA, iou=mIoU, auroc=auroc,
            mean_scr=[f"{val:.6f}" for val in mean_scr],
            std_scr=[f"{val:.6f}" for val in std_scr],
        )
        # Write break_points to output_meta for hyperspectral data
        if "break_points" in datasetinfo.keys():
            output_meta.update({"break_points": datasetinfo["break_points"]})
        dpath_epoch = dpath_output / f'model_{epoch}.zip'

        save_model(
            dpath_epoch,
            model.state_dict(),
            output_meta,
            cfg,
            fpath_train_config,
        )
        dpath_current.unlink(missing_ok=True)
        dpath_current.hardlink_to(dpath_epoch)

        # save best checkpoints
        for metric, best_checkpoint in best_checkpoints.items():
            if _update_best_checkpoint(metric, best_checkpoint, record, dpath_epoch, fpath_record):
                print(f"Best {metric} model updated!")
        # Current and best hard links preserve checkpoints that are still needed.
        dpath_epoch.unlink()
    return {metric: checkpoint.path for metric, checkpoint in best_checkpoints.items()}


@click.command()
@click.argument("input", nargs=-1,
                type=click.Path(exists=True, dir_okay=False))
@click.option("--output", "-o", default=None,
              type=click.Path(dir_okay=False),
              help="Filename to write output")
@click.option("--config", "-c", default=None, multiple=True,
              type=click.Path(dir_okay=False))
@click.option("--force", "-f", is_flag=True, default=False,
              help="Overwrite existing model if it exists")
@click.option("--model-id", "-m", default=None,
              help="Override model ID (default: timestamp or from input YAML)")
def cli(input, output, config, force, model_id):
    cfg, idict = load_config("train", input_paths=input, config_paths=config)
    run_record = start_run_record("train", cfg, idict, input[0], output)

    if model_id is None:
        model_id = idict.get("model", CN()).get("id", default_model_id())
    metrics_to_track = MODEL_SELECTION_METRICS
    if any(model_exists(model_id_for_metric(model_id, metric_name), cfg) for metric_name in metrics_to_track):
        if not force:
            raise click.ClickException(
                f"Model '{model_id}' already exists. Use --force to overwrite.")
        print(f"Overwriting existing model '{model_id}'")
        dpath_work = Path(cfg.DPATH_WORK) / "models" / model_id
        if dpath_work.exists():
            shutil.rmtree(dpath_work)
        dpath_models = Path(cfg.DPATH_MODELS)
        for metric_name in metrics_to_track:
            (dpath_models / f"{model_id_for_metric(model_id, metric_name)}.zip").unlink(missing_ok=True)

    idict.setdefault("model", CN()).id = model_id
    dpath_work = Path(cfg.DPATH_WORK) / "models" / model_id
    dpath_work.mkdir(exist_ok=True, parents=True)
    model_cfg = idict.setdefault("model", CN())
    if model_cfg.get("network", cfg.MODEL.NAME) != cfg.MODEL.NAME:
        raise ValueError(
            f"model.network '{model_cfg.network}' differs from MODEL.NAME "
            f"'{cfg.MODEL.NAME}'. Set the network with MODEL.NAME."
        )
    model_cfg.network = cfg.MODEL.NAME
    dpath_bests = train_model(dpath_output=dpath_work, idict=idict, cfg=cfg)
    for metric, dpath_best in dpath_bests.items():
        export_model(dpath_best, model_id_for_metric(model_id, metric), cfg)

    if output is not None:
        with open(output, "w") as fid:
            fid.write(idict.dump())

    if run_record is not None:
        with open(dpath_work / "train_config.yaml") as training_file:
            training_record = yaml.safe_load(training_file)
        finish_run_record(run_record, results=dpath_work, areas=training_record["areas"])


if __name__ == "__main__":
    cli()
