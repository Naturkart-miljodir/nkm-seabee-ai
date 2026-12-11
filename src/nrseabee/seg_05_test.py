# %% LIB
from datetime import datetime
from pathlib import Path
import json
import pandas as pd

import click
import numpy as np
import rasterio
from rasterio.windows import Window
import torch
from yacs.config import CfgNode as CN

from nrseabee.utils.util_graph import create_class_hierarchy_matrix

from nrseabee.seg_defaults import CLASS_CODE_LENGTHS_HIERARCHICAL, MODEL_SELECTION_METRICS
from nrseabee.utils.util_metrics import SegCountAccumulator, aggregate_to_level
from nrseabee.utils.util_seg import (
    build_criterion,
    get_level_indices,
    get_targets_in_levels,
    make_class_map,
    predict_one_img_merge_mode,
    predict_one_img_merge_mode_hier,
    compute_sliding_windows,
    random_seed,
    remove_helper_classes,
)
from nrseabee.utils.util_io import save_to_csv, read_memmap
from nrseabee.utils import util_io
from nrseabee.utils.util_seg import load_seg_model
from nrseabee.config import load_config
from nrseabee.run_record import finish_run_record, start_run_record
from sklearn.metrics import confusion_matrix, classification_report, \
    ConfusionMatrixDisplay
import matplotlib.pyplot as plt
import torchvision.transforms as T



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



# %% MAIN
def test_model(dpath_model, dpath_result, idict, cfg):
    random_seed(cfg.TEST.SEEDS, deterministic=cfg.TEST.DETERMINISTIC)
    print(f"Predictions to be saved in {str(dpath_result)}")
    datasetinfo = idict.dataset

    device = torch.device(cfg.TEST.DEVICE)

    odataset = CN()
    odataset.images = CN()

    # MODEL
    state_dict, meta, model_cfg = util_io.load_model(dpath_model, map_location=device)
    
    assert list(datasetinfo.band_order) == list(meta["band_order"]), (
        f"dataset band_order {list(datasetinfo.band_order)} != model "
        f"band_order {list(meta['band_order'])}; re-preprocess with the "
        "band order the model was trained on"
    )

    # Get normalization from model metadata (required)
    norm_mean = meta["norm_mean"]
    norm_std = meta["norm_std"]
    normalize = T.Normalize(mean=tuple(norm_mean), std=tuple(norm_std))
    print(f"Using normalization from model: mean={norm_mean}, std={norm_std}")

    classes = meta["classes"]
    codes = meta["codes"]  
    if idict.model.classifier_type == "hierarchical":
        indices_levels = get_level_indices(codes)
        n_levels = len(indices_levels)
        n_classes = len(classes)
        n_classes_highest_level = len(indices_levels[-1])

        loss_function = meta["loss_function"]  # "yolo_marginal_l1"
        class_hier_mat = create_class_hierarchy_matrix(codes)

    else:
        loss_function = meta["loss_function"]  # "combo"  
        class_hier_mat = None
        indices_levels = None  # np.array([0])
        n_levels = 1
        n_classes = len(meta["codes"])
        n_classes_highest_level = n_classes
        # indices_higest_level = indices_levels
    # n_annotated_classes = len(datasetinfo["codes"])
    
    model = load_seg_model(
        in_channels=idict.dataset.n_bands,
        n_classes=n_classes_highest_level,  # n_classes,
        model_cfg=model_cfg.MODEL,
    )

    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    odataset.classes = meta["classes"]
    odataset.codes = meta["codes"]
    bins_class = np.arange(0, n_classes + 1)
    count_accum = SegCountAccumulator(n_classes)
    gt_list, pred_list = [], []
    
    criterion = build_criterion(loss_function, 
                                class_hier_mat, 
                                codes, 
                                cfg, 
                                device)
    class_map = make_class_map(criterion, 
                               n_classes, 
                               cfg.DATASET.IGNORE_INDEX)
    
    # Save predictions
    for imid, img_big, gt_big in iter_dataset(datasetinfo):
        assert gt_big is not None, (
            f"Annotation image not specified for {imid}"
            )
        fpath_save_pred = dpath_result / f"pred_{imid}.tif"
        fpath_save_certainty = dpath_result / f"pred_{imid}_pvalue.tif"
        profile_pred = {
            'driver': 'GTiff',
            'dtype': rasterio.uint8,
            'count': n_levels,
            'height': img_big.shape[0],
            'width': img_big.shape[1],
            'compress': 'lzw',
            'nodata': 255,
            }
        profile_pvalue = {
            'driver': 'GTiff',
            'dtype': rasterio.float32,
            'count': n_levels,
            'height': img_big.shape[0],
            'width': img_big.shape[1],
            'compress': 'lzw',
            'nodata': 255,
            }
        win_size = cfg.DATASET.WIN_SIZE
        with (rasterio.open(fpath_save_pred, "w+", **profile_pred) as dst_pred,
            rasterio.open(fpath_save_certainty, "w+", **profile_pvalue) as dst_pvalue):
            if win_size[0] > img_big.shape[0]:
                win_size[0] = img_big.shape[0]
                stride_0 = win_size[0]
            else:
                stride_0 = int((3/4)*win_size[0])
            if win_size[1] > img_big.shape[1]:
                win_size[1] = img_big.shape[1]
                stride_1 = win_size[1]
            else:
                stride_1 = int((3/4)*win_size[1])
            stride = min(stride_0, stride_1)
                
            hws_all = compute_sliding_windows((img_big.shape[0], img_big.shape[1]), 
                                            stride=stride, 
                                            wsize=win_size)
            for i, hw in enumerate(hws_all):
                window = (hw[1], hw[0], win_size[1], win_size[0])
                img = img_big[hw[0]:hw[0] + win_size[0], hw[1]:hw[1] + win_size[1], :]
                gt = gt_big[hw[0]:hw[0] + win_size[0], hw[1]:hw[1] + win_size[1]]

                img_tensor = torch.from_numpy(np.float32(img).transpose((2, 0, 1)))
                img_tensor = normalize(img_tensor)
                img = img_tensor.permute(1, 2, 0).numpy()

                if idict.model.classifier_type == "hierarchical":

                    preds, p_values = predict_one_img_merge_mode_hier(
                        model, img, cfg.TEST, meta, indices_levels, criterion, device, tta=cfg.TEST.TTA)
                    preds = np.stack(preds, axis=0)
                    p_values = np.stack(p_values, axis=0)

                else:
                    pred, p_value = predict_one_img_merge_mode(
                        model, img, cfg.TEST, meta, device, tta=cfg.TEST.TTA)
                    preds = np.expand_dims(pred, 0)
                    p_values = np.expand_dims(p_value, 0)
                    
                # Write prediction and p-valeus to image files
                # dst_pred.write(preds.astype(np.uint8), window=Window(*window))
                # dst_pvalue.write(p_values.astype(np.float32), window=Window(*window))

                mask = np.ones_like(gt, dtype=bool)  # Process all pixels (no mask)
                boundary_width = max(5, int((min(win_size) - stride)//4))
                mask[:boundary_width, :] = 0
                mask[-boundary_width:, :] = 0
                mask[:, :boundary_width] = 0
                mask[:, -boundary_width:] = 0
     
                # Replicat mask for all levels
                mask = np.repeat(mask[np.newaxis, :, :], n_levels, axis=0)

                # Read existing data to accumulate
                existing_preds = dst_pred.read(window=Window(*window))
                existing_pvalues = dst_pvalue.read(window=Window(*window))
                
                # Update only where we have valid new data (mask != 0)
                valid_mask = (mask != 0)
                existing_preds[valid_mask] = preds.astype(np.uint8)[valid_mask]
                existing_pvalues[valid_mask] = p_values.astype(np.float32)[valid_mask]

                dst_pred.write(existing_preds, window=Window(*window))
                dst_pvalue.write(existing_pvalues, window=Window(*window))
                               
            odataset.images[imid] = datasetinfo.images[imid]
            odataset.images[imid].prediction_path = str(fpath_save_pred)
            odataset.images[imid].certainty_path = str(fpath_save_certainty)
            print(f"saved: {fpath_save_pred}")
            print(f"saved: {fpath_save_certainty}")

    # Compute scores over all images
    for imid, img_big, gt_big in iter_dataset(datasetinfo):
        assert gt_big is not None, (
            f"Annotation image not specified for {imid}"
            )
        # Load predictions
        fpath_save_pred = dpath_result / f"pred_{imid}.tif"
        with rasterio.open(fpath_save_pred, "r") as ds_preds_levels:        
            preds_levels = ds_preds_levels.read()    
            for i_lev in range(n_levels):        
                preds_i_lev = preds_levels[i_lev, :, :]
                if idict.model.classifier_type == "hierarchical":        
                    min_indices_level = indices_levels[i_lev].min()
                    gt_level = get_targets_in_levels(torch.from_numpy(gt_big.copy()),                                                           
                                                    class_map[i_lev],                                                          
                                                    cfg.DATASET.IGNORE_INDEX).numpy() 
                else:        
                    min_indices_level = 0
                    gt_level = gt_big.copy()        
        
                ind_valid_gt_level = np.where((gt_level != cfg.DATASET.IGNORE_INDEX) &
                                              (preds_i_lev != cfg.DATASET.IGNORE_INDEX))     
                gt_level[ind_valid_gt_level] = gt_level[ind_valid_gt_level] - min_indices_level        
                gt_list += [codes[cl + min_indices_level] for cl in gt_level[ind_valid_gt_level]]       
                pred_list += [codes[cl + min_indices_level] for cl in preds_levels[i_lev][ind_valid_gt_level]]

                gt_show = np.where(gt_level != cfg.DATASET.IGNORE_INDEX, 
                                    gt_level, cfg.DATASET.IGNORE_INDEX)
                pred_show = np.where(gt_level != cfg.DATASET.IGNORE_INDEX, 
                                        preds_levels[i_lev], cfg.DATASET.IGNORE_INDEX)
                
                #Adjust class to level
                if gt_show[gt_show != cfg.DATASET.IGNORE_INDEX].shape[0] > 0:
                    gt_show[gt_show != cfg.DATASET.IGNORE_INDEX] = \
                        gt_show[gt_show != cfg.DATASET.IGNORE_INDEX] + min_indices_level
                if pred_show[pred_show != cfg.DATASET.IGNORE_INDEX].shape[0] > 0:
                    pred_show[pred_show != cfg.DATASET.IGNORE_INDEX] = \
                        pred_show[pred_show != cfg.DATASET.IGNORE_INDEX] + min_indices_level

                count_accum.update(gt_show, pred_show, bins_class)


    codes, classes, pred_list, gt_list = remove_helper_classes(codes, classes, 
                                                               predictions=pred_list,
                                                               ground_truths=gt_list)
    cl_report = classification_report(gt_list, pred_list, 
                                      labels=codes)  # meta["classes"])
    # Save classification report
    with open(dpath_result / "classification_report.txt", "w") as fid:
        fid.write(cl_report)
    
    # Confusion matrix
    cmap = plt.colormaps['Blues']
    cm = confusion_matrix(gt_list, pred_list, labels=codes)  # labels=meta["classes"])
    log_cm = np.log10(cm + 1)
    ConfusionMatrixDisplay(confusion_matrix=log_cm,
                           display_labels=classes).\
                           plot(include_values=False,
                                xticks_rotation="vertical",
                                cmap=cmap)
    plt.savefig(dpath_result / "confusion_matrix.png")

    y_true = pd.Series(gt_list, name="Actual")
    y_pred = pd.Series(pred_list, name="Predicted")
    df_confusion = pd.crosstab(y_true, y_pred)
    df_confusion.to_csv(dpath_result / "confusion_matrix.csv")
    df_confusion.to_html(dpath_result / "confusion_matrix.html")

    # Level-wise confusion matrices (only for hierarchical classifiers)
    if idict.model.get("classifier_type") == "hierarchical":
        print('Computing level-wise confusion matrices...')
        # Convert integer codes to strings for level aggregation
        df_confusion_codes = df_confusion.rename(index=str, columns=str)

        # Validate class codes have valid hierarchical lengths (2, 4, or 6 characters)
        valid_lengths = set(CLASS_CODE_LENGTHS_HIERARCHICAL.values())
        all_codes = set(df_confusion_codes.index) | set(df_confusion_codes.columns)
        invalid = [c for c in all_codes if len(c) not in valid_lengths]
        assert not invalid, f"Invalid class codes: {invalid}. Expected 2, 4, or 6 character codes."

        # Process each level: compute expected total, aggregate, validate, and save
        for level_name, length in CLASS_CODE_LENGTHS_HIERARCHICAL.items():
            mask = (df_confusion_codes.index.str.len() >= length, df_confusion_codes.columns.str.len() >= length)
            expected_total = df_confusion_codes.loc[mask[0], mask[1]].values.sum()

            if not (df_level := aggregate_to_level(df_confusion_codes, level_name)).empty:
                assert df_level.values.sum() == expected_total, \
                    f"{level_name} total mismatch: expected {expected_total}, got {df_level.values.sum()}"
                df_level.to_csv(dpath_result / f"confusion_matrix_{level_name}.csv")


    norm_cm = cm / cm.sum(axis=1, keepdims=True)
    ConfusionMatrixDisplay(confusion_matrix=norm_cm,
                           display_labels=classes).\
                           plot(include_values=True,
                                xticks_rotation="vertical",
                                cmap=cmap)
    plt.savefig(dpath_result / "norm_confusion_matrix.png")
    
    df_norm_confusion = pd.crosstab(y_true, y_pred, normalize="index")
    df_norm_confusion.to_csv(dpath_result / "norm_confusion_matrix.csv")
    df_norm_confusion.to_html(dpath_result / "norm_confusion_matrix.html")

    accs, ious, pA, mA, mIoU, fIU = count_accum.compute_seg_scores_from_counts()

    dict_ACC_IU = {key: value for key, value in zip(
        ["pA", "mA", "mIoU", "fIU"], [pA, mA, mIoU, fIU])}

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
    print("Classification report:")
    print(cl_report)
    print("***************")

    # save csv
    save_to_csv(dict_ACC_IU, dpath_result / "score_main.csv", precision=2)
    save_to_csv(dict_ACCs, dpath_result / "score_classAcc.csv", precision=2)
    save_to_csv(dict_IUs, dpath_result / "score_classIU.csv", precision=2)

    cl_report_dict = classification_report(gt_list, pred_list, labels=codes, output_dict=True)
    summary_keys = {"accuracy", "macro avg", "weighted avg"}
    per_class_cr = {k: v for k, v in cl_report_dict.items() if k not in summary_keys}
    scores = {
        "pA":           float(pA),
        "mA":           float(mA),
        "mIoU":         float(mIoU),
        "fIU":          float(fIU),
        "accuracy":     float(cl_report_dict["accuracy"]),
        "macro_avg":    cl_report_dict["macro avg"],
        "weighted_avg": cl_report_dict["weighted avg"],
        "class_accuracy":  {str(c): float(v) for c, v in zip(meta["codes"], accs)},
        "class_iou":       {str(c): float(v) for c, v in zip(meta["codes"], ious)},
        "class_precision": {k: float(v["precision"]) for k, v in per_class_cr.items()},
        "class_recall":    {k: float(v["recall"])    for k, v in per_class_cr.items()},
        "class_f1":        {k: float(v["f1-score"])  for k, v in per_class_cr.items()},
        "class_support":   {k: int(v["support"])     for k, v in per_class_cr.items()},
    }
    with open(dpath_result / "scores.json", "w") as fid:
        json.dump(scores, fid, indent=2)
    return odataset


@click.command()
@click.argument("input", nargs=-1)
@click.option("--output", "-o", default=None,
              help="Filename to write output config")
@click.option("--config", "-c", default=None, multiple=True,
              type=click.Path(dir_okay=False))
@click.option("--model-id", "-m", help="Unique name for output model")
@click.option("--model-path", default=None, type=click.Path(exists=True, dir_okay=False),
              help="Checkpoint zip to use instead of the one found by model id")

def cli(input, output, config, model_id, model_path):
    cfg, idict = load_config("test", input_paths=input, config_paths=config)

    if model_id is None:
        model_id = idict.get("model", CN()).get("id")
    assert model_id is not None, "'model_id' is required"
    idict.setdefault("model", CN()).id = model_id
    if model_path is not None:
        idict.model.path = str(Path(model_path).resolve())

    ts = datetime.now().strftime("%Y-%m-%d-%H%M%S")
    metric = cfg.TEST.MODEL_SELECTION_METRIC
    allowed_metrics = MODEL_SELECTION_METRICS
    if metric not in allowed_metrics:
        raise click.ClickException(
            f"TEST.MODEL_SELECTION_METRIC must be one of {allowed_metrics}, got '{metric}'")
    dpath_model = util_io.resolve_model_path(idict.model, metric, cfg).resolve()
    idict.model.path = str(dpath_model)
    dpath_result = Path(cfg.DPATH_WORK) / "results" / model_id / ts
    dpath_result.mkdir(parents=True, exist_ok=False)
    network = idict.get("model", CN()).get("network", cfg.MODEL.NAME)
    idict.setdefault("model", CN()).network = network
    run_record = start_run_record("test", cfg, idict, input[0], output)

    odataset = test_model(dpath_model, dpath_result, idict, cfg)
    idict.dataset.images = odataset.images
    idict.dataset.classes = odataset.classes
    idict.dataset.codes = odataset.codes

    if output is not None:
        with open(output, "w") as fid:
            fid.write(idict.dump())

    finish_run_record(run_record, results=dpath_result)


if __name__ == "__main__":
    cli()
