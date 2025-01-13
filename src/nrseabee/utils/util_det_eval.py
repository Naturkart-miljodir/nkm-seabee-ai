# %% LIB
# ref: https://github.com/AlphaJia/pytorch-faster-rcnn/blob/943ef668facaacf77a4822fe79331343a6ebca2d/utils/coco_utils.py#L97
import torch
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from torchvision.ops import box_convert, box_iou
import numpy as np


class SilencedCOCOeval(COCOeval):
    def __str__(self):
        pass


# %% FUNC LV1
def convert_to_batch_ds(imgs, targets, i_sample, ann_id=1):
    '''
    input:
        imgs: () x batchsize, [3,H,W]
        targets: () x batchsize, {'box':xyxy, 'labels'}
        ann_id:  the current starting point for annotation ids
    output:
        {'images': [], 'categories': [], 'annotations': []}
    N.B. 'categories' is simplified coco.dataset['categories']
    '''
    dataset = {'images': [], 'categories': [], 'annotations': []}
    categories = set()
    for i, (img, target) in enumerate(zip(imgs, targets), i_sample):
        img_dict = {'id': i, 'height': img.shape[-2], 'width': img.shape[-1]}
        dataset['images'].append(img_dict)

        bboxes = target["boxes"]
        bboxes[:, 2:] -= bboxes[:, :2]
        bboxes = bboxes.tolist()
        labels = target['labels'].tolist()
        for box, label in zip(bboxes, labels):
            ann = {'image_id': i, 'bbox': box}
            if isinstance(label, list):
                ann['category_id'] = label[0]
                ann['subtasks_labels'] = label[1:]
                categories.add(label[0])
            else:
                ann['category_id'] = label
                categories.add(label)
            ann['id'] = ann_id
            ann['area'] = box[2]*box[3]
            ann['iscrowd'] = 0
            dataset['annotations'].append(ann)
            ann_id += 1

    dataset['categories'] = list(sorted(categories))
    return dataset, ann_id


def load_output_to_batch_ds(gt_ds, outputs, i_sample, sc_thrsh=0, ann_id=1):
    '''
    input:
        gt_ds: {'images': [], 'categories': [], 'annotations': []}
        targets: () x batchsize
        outputs: () x batchsize
        sc_thrsh: if one wishes to score-threshold the detections here already
        ann_id:  the current starting point for annotation ids
    output:
        {'images': [], 'categories': [], 'annotations': []}
    '''
    dataset = {'images': [], 'categories': [], 'annotations': []}
    dataset['images'] = gt_ds['images']
    dataset['categories'] = gt_ds['categories']

    for i, output in enumerate(outputs, i_sample):
        ids = output["scores"] > sc_thrsh
        bboxes = output["boxes"][ids]
        bboxes[:, 2:] -= bboxes[:, :2]
        bboxes = bboxes.tolist()
        labels = output['labels'][ids].tolist()
        scores = output['scores'][ids].tolist()
        if 'scores_subtasks' in output:
            scores_subtasks = output['scores_subtasks'][ids].tolist()
        else:
            scores_subtasks = [[] for _ in labels]  # List the size of labels with empties
        for box, label, score, score_subtasks in zip(bboxes, labels, scores, scores_subtasks):
            ann = {'image_id': i, 'bbox': box, 'category_id': label, 'score': score}
            ann['score_subtasks'] = score_subtasks
            ann['id'] = ann_id
            ann['area'] = box[2]*box[3]
            ann['iscrowd'] = 0
            dataset['annotations'].append(ann)
            ann_id += 1

    return dataset, ann_id


def extend_to_epoch_ds(epoch_ds, batch_ds):
    for k in batch_ds:
        epoch_ds[k].extend(batch_ds[k])

    epoch_ds['categories'] = list(set(epoch_ds['categories']))
    return epoch_ds


def convert_ds_to_coco(ds):
    cats = list(sorted(ds['categories']))
    ds['categories'] = [{'id': _} for _ in cats]
    coco = COCO()
    coco.dataset = ds
    coco.createIndex()
    return coco


def find_best_iou_match(bbox, anns_gt, iou_threshold):
    ret = []
    best_iou = -1
    for ann_gt in anns_gt:
        bbox_gt = box_convert(torch.tensor(ann_gt['bbox']), in_fmt='xywh', out_fmt='xyxy')
        iou = box_iou(bbox[None, :], bbox_gt[None, :])[0]
        if iou > best_iou and iou > iou_threshold:
            ret = ann_gt
            best_iou = iou
    return ret


def get_accuracy_per_subtask(dt_ds, gt_ds, n_classes_per_sub_task, ignore_label_for_each_sub_task, iou_threshold=0.5):
    # NOTE/TODO: This is done very inelegantly/inefficiently for now.
    n_subs_correct = np.zeros(len(n_classes_per_sub_task))
    n_subs_incorrect = np.zeros(len(n_classes_per_sub_task))
    n_subs_ignore = np.zeros(len(n_classes_per_sub_task))
    for im in dt_ds['images']:
        im_id = im['id']
        anns_pred = [ann for ann in dt_ds['annotations'] if ann['image_id'] == im_id]
        anns_gt = [ann for ann in gt_ds['annotations'] if ann['image_id'] == im_id]

        for ann in anns_pred:
            bbox_dt = box_convert(torch.tensor(ann['bbox']), in_fmt='xywh', out_fmt='xyxy')
            ann_gt = find_best_iou_match(bbox_dt, anns_gt, iou_threshold)
            if ann_gt:
                labels_gt = ann_gt['subtasks_labels']

                if 'score_subtasks' in ann:
                    scores_per_subtask = torch.split(torch.tensor(ann['score_subtasks']), n_classes_per_sub_task)
                    labels_pred = [torch.argmax(scores).item() for scores in scores_per_subtask]
                else:
                    labels_pred = ann['subtasks_labels']

                for ii, (a, b) in enumerate(zip(labels_gt, labels_pred)):
                    if a == ignore_label_for_each_sub_task[ii]:
                        n_subs_ignore[ii] += 1
                        continue
                    if a == b:
                        n_subs_correct[ii] += 1
                    else:
                        n_subs_incorrect[ii] += 1
            # else:
            #     print('No match!')

    accuracy_per_sub = np.zeros(len(n_classes_per_sub_task))
    for i in range(len(n_classes_per_sub_task)):
        if n_subs_correct[i] + n_subs_incorrect[i] > 0:
            accuracy_per_sub[i] = n_subs_correct[i] / (n_subs_correct[i] + n_subs_incorrect[i])
    return accuracy_per_sub, n_subs_correct, n_subs_incorrect, n_subs_ignore


def get_confusion_matrix_for_main_task(dt_ds, gt_ds, iou_threshold=0.5):
    # NOTE/TODO: This is done very inelegantly/inefficiently for now.
    n_classes = len(gt_ds['categories'])
    confusion_matrix = np.zeros((n_classes, n_classes))
    for im in dt_ds['images']:
        im_id = im['id']
        anns_pred = [ann for ann in dt_ds['annotations'] if ann['image_id'] == im_id]
        anns_gt = [ann for ann in gt_ds['annotations'] if ann['image_id'] == im_id]

        for ann in anns_pred:
            bbox_dt = box_convert(torch.tensor(ann['bbox']), in_fmt='xywh', out_fmt='xyxy')
            ann_gt = find_best_iou_match(bbox_dt, anns_gt, iou_threshold)
            if ann_gt:
                confusion_matrix[ann_gt['category_id']-1, ann['category_id']-1] += 1
    return confusion_matrix


# %% EVALUATE ONE EPOCH
@torch.no_grad()
def evaluate_one_epoch(model, data_loader, device_primary, n_epochs=1, score_threshold=0):
    model.eval()
    epoch_gt_ds = {'images': [], 'categories': [], 'annotations': []}
    epoch_dt_ds = {'images': [], 'categories': [], 'annotations': []}

    i_sample = 0
    ann_gt_id = 1
    ann_dt_id = 1
    for epoch in range(n_epochs):
        for images, targets in data_loader:
            if device_primary != torch.device("cpu"):
                torch.cuda.synchronize(device_primary)

            images = list(_.to(device_primary) for _ in images)

            if isinstance(model, torch.nn.DataParallel):
                # Convert images into a single tensor so that DataParallel can split it across GPUs
                images = torch.stack(images).to(device_primary)  # Shape: [batch_size, 3, H, W]

            outputs = model(images)
            outputs = [{k: v.to(torch.device("cpu")) for k, v in _.items()} for _ in outputs]

            # Convert the outputs to COCO-(like)-format
            batch_gt_ds, ann_gt_id = convert_to_batch_ds(images, targets, i_sample, ann_id=ann_gt_id)
            batch_dt_ds, ann_dt_id = load_output_to_batch_ds(batch_gt_ds, outputs, i_sample, sc_thrsh=score_threshold, ann_id=ann_dt_id)
            i_sample += len(targets)

            # Accumulate outputs / predictions
            epoch_gt_ds = extend_to_epoch_ds(epoch_gt_ds, batch_gt_ds)
            epoch_dt_ds = extend_to_epoch_ds(epoch_dt_ds, batch_dt_ds)

            del images, targets

    # Get COCO objects out of GT and DT (the detections)
    coco_gt = convert_ds_to_coco(epoch_gt_ds)
    coco_dt = convert_ds_to_coco(epoch_dt_ds)

    if isinstance(model, torch.nn.DataParallel):
        accuracy_per_subtask, n_subs_correct, n_subs_incorrect, n_subs_ignore = get_accuracy_per_subtask(epoch_dt_ds, epoch_gt_ds, model.module.roi_heads.n_classes_per_sub_task, model.module.roi_heads.ignore_label_for_each_sub_task)
    else:
        accuracy_per_subtask, n_subs_correct, n_subs_incorrect, n_subs_ignore = get_accuracy_per_subtask(epoch_dt_ds, epoch_gt_ds, model.roi_heads.n_classes_per_sub_task, model.roi_heads.ignore_label_for_each_sub_task)

    # Run the COCOeval code to extract AP and AR
    eval = COCOeval(coco_gt, coco_dt, iouType='bbox')
    # eval = SilencedCOCOeval(coco_gt, coco_dt, iouType='bbox')
    eval.evaluate()
    eval.accumulate()#-> E.eval
    eval.summarize()

    # Now, ignore the different classes when running COCOEval; simply report on whether detecting the object or not
    for annotation in epoch_gt_ds['annotations']:
        annotation['category_id'] = 1
    epoch_gt_ds['categories'] = [1]
    for annotation in epoch_dt_ds['annotations']:
        annotation['category_id'] = 1
    epoch_dt_ds['categories'] = [1]
    coco_gt = convert_ds_to_coco(epoch_gt_ds)
    coco_dt = convert_ds_to_coco(epoch_dt_ds)
    eval_single_class = COCOeval(coco_gt, coco_dt, iouType='bbox')
    eval_single_class.evaluate()
    eval_single_class.accumulate()#-> E.eval
    eval_single_class.summarize()

    return eval, eval_single_class, accuracy_per_subtask, n_subs_correct, n_subs_incorrect, n_subs_ignore
