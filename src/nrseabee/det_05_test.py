# %% LIB
from datetime import datetime
from pathlib import Path

import click
import torch
from yacs.config import CfgNode as CN

from nrseabee.det_defaults import get_cfg_defaults
from nrseabee.utils import util_io

from nrseabee.model.model_multitask_rcnn import create_fasterrcnn_resnet50_fpn_v2_multitask, create_fasterrcnn_resnet101_fpn_multitask
import time
import json
import cv2
from nrseabee.utils.util_det_predict import predict_per_img
import os
import copy
from pycocotools.coco import COCO
import numpy as np
from pycocotools.cocoeval import COCOeval
from nrseabee.utils.util_det_eval import get_accuracy_per_subtask, get_confusion_matrix_for_main_task


# %% MAIN
def test_model(fpath_model, dpath_result, idict, cfg):
    print(f"Predictions to be saved in {str(dpath_result)}")

    device = torch.device(cfg.TEST.DEVICE if torch.cuda.is_available() else "cpu")

    score_threshold = idict.score_threshold
    tile_expand = idict.dataset.tile_expand  # [pixels] How much overlap the sub-images (patches) have on each side
    use_batched_nms = False  # If true, use non-maximum suppression independently per class

    # Load specified model from file, including meta info and the model_cfg
    state_dict, meta, model_cfg = util_io.load_model(fpath_model, map_location=device)
    if "module.model." in state_dict.keys():
        print(' WARNING: DataParallel wrapper found in stored file (found "module.model." in state_dict keys), so renaming the keys.')
        state_dict = {key.replace("module.model.", ""): value for key, value in state_dict.items()}

    if any(key.startswith("model.") for key in state_dict.keys()):
        print(' WARNING: Found "model.*" in state_dict keys, so renaming them.')
        state_dict = {key.replace("model.", ""): value for key, value in state_dict.items()}

    gt_annotations_provided = 'csv' in idict.dataset.annotations
    # TODO: If we have ground truth, ensure that classes and classes_subtasks match those found in the model_cfg!

    # TODO: Consider alternative to copy-pasting these values to the config
    cfg.DATASET.CLASSES_SUBTASKS = model_cfg.DATASET.CLASSES_SUBTASKS
    cfg.DATASET.IGNORE_LABEL_FOR_EACH_SUB_TASK = model_cfg.DATASET.IGNORE_LABEL_FOR_EACH_SUB_TASK
    if 'SUB_TASKS_MAIN_CLASS_DEPENDENT' in model_cfg.DATASET:
        cfg.DATASET.SUB_TASKS_MAIN_CLASS_DEPENDENT = model_cfg.DATASET.SUB_TASKS_MAIN_CLASS_DEPENDENT
    else:
        print(' WARNING: No SUB_TASKS_MAIN_CLASS_DEPENDENT found in model_cfg, so setting to default value of [False, False, False].')
        cfg.DATASET.SUB_TASKS_MAIN_CLASS_DEPENDENT = [False, False, False]
    cfg.DATASET.MULTITASK_CATEGORY_ID_NAMES = model_cfg.DATASET.MULTITASK_CATEGORY_ID_NAMES
    cfg.DATASET.CLASSES = model_cfg.DATASET.CLASSES

    # Parse the CLASSES_SUBTASKS strings found in cfg
    class_subtask_names = [subtask_str.split(':')[0] for subtask_str in cfg.DATASET.CLASSES_SUBTASKS]
    class_subtask_name_to_classes = {subtask_str.split(':')[0]: subtask_str.split(':')[1].split(',') for subtask_str in cfg.DATASET.CLASSES_SUBTASKS}
    n_classes_per_sub_task = [len(class_subtask_name_to_classes[subtask]) for subtask in class_subtask_names]

    test_time_ignore_classes = cfg.TEST.get("IGNORE_CLASSES", [])
    if test_time_ignore_classes:
        ignored_class_names = [cfg.DATASET.CLASSES[i - 1] for i in test_time_ignore_classes]
        print(f" NOTE: Ignoring classes: {test_time_ignore_classes} | {ignored_class_names}")

    # %% MODEL
    # Create a model with the extended, multi-task-handling RoiHeads ..
    if cfg.TRAIN.ARCHITECTURE == 'fasterrcnn_resnet50_fpn_v2_multitask':
        model = create_fasterrcnn_resnet50_fpn_v2_multitask(len(cfg.DATASET.CLASSES), n_classes_per_sub_task, cfg.DATASET.IGNORE_LABEL_FOR_EACH_SUB_TASK, cfg.DATASET.SUB_TASKS_MAIN_CLASS_DEPENDENT, min_size=224, max_size=224, use_batched_nms=use_batched_nms, test_time_ignore_classes=test_time_ignore_classes)  # Note that min_size/max_size will be overwritten
    else:
        model = create_fasterrcnn_resnet101_fpn_multitask(len(cfg.DATASET.CLASSES), n_classes_per_sub_task, cfg.DATASET.IGNORE_LABEL_FOR_EACH_SUB_TASK, cfg.DATASET.SUB_TASKS_MAIN_CLASS_DEPENDENT, min_size=224, max_size=224, use_batched_nms=use_batched_nms, test_time_ignore_classes=test_time_ignore_classes)  # Note that min_size/max_size will be overwritten
    # .. and then load (copy) its state from that already loaded from file
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    # Create the coco dict later to be exported
    coco = {
        'images': [],
        'annotations': [],
        'categories': [
            {"supercategory": "objekt", "id": i+1, "name": str(cfg.DATASET.CLASSES[i])} for i in range(len(cfg.DATASET.CLASSES))],
        "info": {"description": f"Predicted using {fpath_model}", "date_created": str(time.strftime("%Y%m%d_%H%M%S"))}
    }
    # .. add the sub-categories, e.g. categories_activity etc., based on that found in the cfg
    for subtask_name in class_subtask_names:
        subtask_classes = class_subtask_name_to_classes[subtask_name]
        coco[subtask_name] = [{"id": i, "name": str(subtask_classes[i])} for i in range(len(subtask_classes))]

    if 'test' in idict.dataset:
        # If test set is specified, use that ..
        fn_coco = idict.dataset.test.fpaths_coco[0]
        im_dir = idict.dataset.test.dpaths_img[0]
    else:
        # .. else use the validation set
        fn_coco = idict.dataset.val.fpaths_coco[0]
        im_dir = idict.dataset.val.dpaths_img[0]

    with open(fn_coco, 'r') as f:
        coco_input = json.load(f)

    list_of_image_fns = [im['file_name'] for im in coco_input['images']]

    cnt = 0
    time_inference = 0.01
    tic = time.time()
    image_id = 0
    ann_id = 0
    # Loop through every (sub) image and process it in turn
    for fn in list_of_image_fns:
        image_id += 1

        fn_full = os.path.join(im_dir, fn)
        tmp_eta = (time.time() - tic) / image_id * len(list_of_image_fns) - (time.time() - tic)
        print(f' eta {(tmp_eta/60):.1f} minutes | image_id {image_id:03d} / {len(list_of_image_fns)} | {fn}')
        tic_infer = time.time()
        img = cv2.cvtColor(cv2.imread(fn_full), cv2.COLOR_BGR2RGB)

        coco['images'].append({"id": image_id, "width": img.shape[1], "height": img.shape[0], "file_name": fn})

        # print(f'patch size as seen by the model: {img.shape[0:2]}')
        model.transform.fixed_size = img.shape[0:2]  # Ensure that the internals of the model do not alter the image size
        outputs = predict_per_img(model, img, device, input_image_size=img.shape[0:2])
        time_inference += time.time() - tic_infer

        for output in outputs:
            ids = output['objectness_scores'] > score_threshold  # Use objectness scores for filtering
            # ids = output['scores'] > score_threshold  # ... or use the class scores
            if torch.any(ids):
                boxes = output["boxes"][ids].cpu().numpy()  # x1y1x2y2
                labels = output['labels'][ids].tolist()
                scores = output['scores'][ids].tolist()
                objectness_scores = output['objectness_scores'][ids].tolist()

                if 'scores_subtasks' in output:
                    scores_subtasks = output['scores_subtasks'][ids].clone().detach()
                else:
                    scores_subtasks = torch.zeros([len(labels), 0])

                for box, label, score, subtask_scores, objectness_score in zip(boxes, labels, scores, scores_subtasks, objectness_scores):
                    # Filter boxes having a center point outside the [non-overlapping, central] tile
                    c_center = (box[0] + box[2]) / 2
                    r_center = (box[1] + box[3]) / 2
                    if not (tile_expand < r_center < img.shape[0]-tile_expand) or not (tile_expand < c_center < img.shape[1]-tile_expand):
                        continue
                    ann_id += 1
                    ann = {
                        'id': ann_id,
                        'bbox': [float(v) for v in [box[0], box[1], box[2] - box[0], box[3] - box[1]]],
                        'category_id': label,
                        'image_id': image_id,
                        'score': score,
                        'objectness_score': objectness_score
                    }
                    # Add the labels and scores of possible sub-tasks
                    labels_sub_pred = [torch.argmax(scores).item() for scores in torch.split(subtask_scores, n_classes_per_sub_task)]
                    scores_sub_pred = [torch.max(scores).item() for scores in torch.split(subtask_scores, n_classes_per_sub_task)]
                    for ii in range(len(labels_sub_pred)):
                        ann[cfg.DATASET.MULTITASK_CATEGORY_ID_NAMES[ii]] = int(labels_sub_pred[ii])
                        ann[f'score_{cfg.DATASET.MULTITASK_CATEGORY_ID_NAMES[ii]}'] = float(scores_sub_pred[ii])
                    coco['annotations'].append(ann)

        cnt += 1

    time_lapse = time.time() - tic
    print('Total time | {} images in {:.2f} seconds --> [{:.2f} FPS]'.format(cnt, time_lapse, cnt / time_lapse))
    print('Inference-time | {:.2f} seconds --> [{:.2f} FPS]'.format(time_inference, cnt / time_inference))

    # Write (multi-task) coco to file
    if n_classes_per_sub_task:
        fn_coco = dpath_result / 'mscoco_pred_MULTITASK.json'
    else:
        fn_coco = dpath_result / 'mscoco_pred.json'
    with open(fn_coco, "w") as outfile:
        outfile.write(json.dumps(coco, indent=4))
    print(f' Wrote {fn_coco}')

    if not gt_annotations_provided:
        print('No ground-truth annotations provided, so not running evaluation code.')
        return

    # Now, if we have a proper ground truth, use it to evaluate the model's output
    # NOTE: Slightly messily handled for now; if we at all should have such functionality here..

    assert all([coco[c] == coco_input[c] for c in coco.keys() if 'categories' in c]), 'Output and GT coco dicts must have identical (sub) categories'

    # Prepare the annotations for running COCOeval and the custom get_accuracy_per_subtask function
    multitask_category_id_names = cfg.DATASET.MULTITASK_CATEGORY_ID_NAMES
    for ann in coco['annotations']:
        ann['iscrowd'] = 0
        ann['area'] = np.prod(ann['bbox'][2:4])
        ann['subtasks_labels'] = [ann[multitask_category_id_names[i]] for i in range(len(multitask_category_id_names))]
    coco_input_border_filtered = copy.deepcopy(coco_input)
    coco_input_border_filtered['annotations'] = []
    for ann in coco_input['annotations']:
        ann['iscrowd'] = 0
        ann['area'] = np.prod(ann['bbox'][2:4])
        ann['subtasks_labels'] = [ann[multitask_category_id_names[i]] for i in range(len(multitask_category_id_names))]
        c_center = ann['bbox'][0] + ann['bbox'][2]/2
        r_center = ann['bbox'][1] + ann['bbox'][3] / 2
        if not (tile_expand < r_center < img.shape[0] - tile_expand) or not (tile_expand < c_center < img.shape[1] - tile_expand):  # Note that we have ignored border-predictions
            continue
        coco_input_border_filtered['annotations'].append(ann)
    coco_gt = COCO()
    coco_gt.dataset = coco_input_border_filtered
    coco_gt.createIndex()
    coco_dt = COCO()
    coco_dt.dataset = coco
    coco_dt.createIndex()

    # Run COCOeval and store results
    eval = COCOeval(coco_gt, coco_dt, iouType='bbox')
    eval.evaluate()
    eval.accumulate()#-> E.eval
    eval.summarize()
    results_string = f'Average Precision  (AP) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = {eval.stats[0]}\n'
    results_string += f'Average Precision  (AP) @[ IoU=0.50      | area=   all | maxDets=100 ] = {eval.stats[1]}\n'

    # Run our custom get_accuracy_per_subtask function and store results
    accuracy_per_subtask, n_subs_correct, n_subs_incorrect, n_subs_ignore = get_accuracy_per_subtask(coco, coco_input_border_filtered, n_classes_per_sub_task, cfg.DATASET.IGNORE_LABEL_FOR_EACH_SUB_TASK)
    results_string += f'accuracy_per_subtask: {accuracy_per_subtask}, n_subs_correct: {n_subs_correct}, n_subs_incorrect: {n_subs_incorrect}, n_subs_ignore: {n_subs_ignore}\n'

    # Get a confusion matrix for the main task, and store it as a comma-separated text file
    conf_matrix_main_task = get_confusion_matrix_for_main_task(coco, coco_input_border_filtered, iou_threshold=0.5)
    category_names = [cat['name'] for cat in coco['categories']]
    fn_conf_matrix = dpath_result / 'confusion_matrix_main_task.csv'
    np.savetxt(fn_conf_matrix, conf_matrix_main_task, delimiter=',', fmt='%d', header=','.join(category_names))  # Write the confusion matrix to a csv file, having the category names as column headers
    print(f' Wrote {fn_conf_matrix}')
    results_string += f'Accuracy main task: {np.sum(np.diag(conf_matrix_main_task)) / np.sum(conf_matrix_main_task)} (see separate file for confusion matrix)\n'

    # Now, ignore the different classes when running COCOEval; simply report on whether detecting the object or not
    for annotation in coco['annotations']:
        annotation['category_id'] = 1
    coco['categories'] = [coco['categories'][0]]
    for annotation in coco_input_border_filtered['annotations']:
        annotation['category_id'] = 1
    coco_input_border_filtered['categories'] = [coco_input_border_filtered['categories'][0]]
    coco_gt.dataset = coco_input_border_filtered
    coco_gt.createIndex()
    coco_dt.dataset = coco
    coco_dt.createIndex()
    eval_single_class = COCOeval(coco_gt, coco_dt, iouType='bbox')
    eval_single_class.evaluate()
    eval_single_class.accumulate()#-> E.eval
    eval_single_class.summarize()
    results_string += f'SINGLECLASS | Average Precision  (AP) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = {eval_single_class.stats[0]}\n'
    results_string += f'SINGLECLASS | Average Precision  (AP) @[ IoU=0.50      | area=   all | maxDets=100 ] = {eval_single_class.stats[1]}\n'
    # Store a plot of the precision-recall curve in this single-class case
    precisions = eval_single_class.eval['precision']  # [TxRxKxAxM] (T:IOU thresholds, R:recall thresholds, K:categories, A:area range, M:max detections)
    precision = precisions[0, :, 0, 0, -1]  # iou 50, :, category 0, area all, max det -1
    import matplotlib.pyplot as plt
    plt.plot(precision, eval_single_class.params.recThrs)
    plt.grid(True)
    plt.xlabel('Precision')
    plt.ylabel('Recall')
    plt.title('SINGLECLASS precision-recall curve')
    fn_plot = dpath_result / 'singleclass_iou50_precision_recall_curve.png'
    plt.savefig(fn_plot)

    fn_results_string = dpath_result / 'summary_test_eval_results.txt'
    with open(fn_results_string, "w") as text_file:
        text_file.write(results_string)
    print(f' Wrote {fn_results_string}')
    print(results_string)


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
    dpath_result = Path(cfg.DPATH_RESULTS) / model_id / ts
    dpath_result.mkdir(parents=True, exist_ok=False)

    test_model(dpath_model, dpath_result, idict, cfg)

    idict.dpath_results = str(dpath_result)

    if output is not None:
        with open(output, "w") as fid:
            fid.write(idict.dump())
