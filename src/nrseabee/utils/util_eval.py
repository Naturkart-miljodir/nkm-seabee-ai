# %% LIB
# ref: https://github.com/AlphaJia/pytorch-faster-rcnn/blob/943ef668facaacf77a4822fe79331343a6ebca2d/utils/coco_utils.py#L97
import torch
from pycocotools.coco import COCO

from utils.util_COCOeval import COCOEval

# %% FUNC LV1
def convert_to_batch_ds(imgs, targets, i_sample):
    '''
    input:
        imgs: () x batchsize, [3,H,W]
        targets: () x batchsize, {'box':xyxy, 'labels'}
    output:
        {'images': [], 'categories': [], 'annotations': []}
    N.B. 'categories' is simplified coco.dataset['categories']
    '''
    ann_id = 1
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
            ann = {'image_id': i, 'bbox': box, 'category_id': label}
            categories.add(label)
            ann['id'] = ann_id
            ann['area'] = box[2]*box[3]
            ann['iscrowd'] = 0
            dataset['annotations'].append(ann)
            ann_id += 1

    dataset['categories'] = list(sorted(categories))
    return dataset

def load_output_to_batch_ds(gt_ds, targets, outputs, i_sample, sc_thrsh):
    '''
    input:
        gt_ds: {'images': [], 'categories': [], 'annotations': []}
        targets: () x batchsize
        outputs: () x batchsize
    output:
        {'images': [], 'categories': [], 'annotations': []}
    '''
    ann_id = 1
    dataset = {'images': [], 'categories': [], 'annotations': []}
    dataset['images'] = gt_ds['images']
    dataset['categories'] = gt_ds['categories']

    for i, (target, output) in enumerate(zip(targets, outputs), i_sample):
        ids = output["scores"] > sc_thrsh
        bboxes = output["boxes"][ids]
        bboxes[:, 2:] -= bboxes[:, :2]
        bboxes = bboxes.tolist()
        labels = output['labels'][ids].tolist()
        scores = output['scores'][ids].tolist()
        for box, label, score in zip(bboxes, labels, scores):
            ann = {'image_id': i, 'bbox': box, 'category_id': label, 'score': score}
            ann['id'] = ann_id
            ann['area'] = box[2]*box[3]
            ann['iscrowd'] = 0
            dataset['annotations'].append(ann)
            ann_id += 1

    return dataset

def extend_to_epoch_ds(epoch_ds, batch_ds):
    for k in batch_ds:
        epoch_ds[k].extend(batch_ds[k])

    epoch_ds['categories'] = list(set(epoch_ds['categories']))
    return epoch_ds


def convert_ds_to_cocoapi(ds):
    cats = list(sorted(ds['categories']))
    ds['categories'] = [{'id': _} for _ in cats]
    coco = COCO()
    coco.dataset = ds
    coco.createIndex()
    return coco

# %% EVALUATE ONE EPOCH
@torch.no_grad()
def evaluate_one_epoch(model, data_loader, device, epoch, print_iters, sc_thrsh, eval_params):
    model.eval()
    # torch.set_num_threads(torch.get_num_threads())
    epoch_gt_ds = {'images': [], 'categories': [], 'annotations': []}
    epoch_dt_ds = {'images': [], 'categories': [], 'annotations': []}

    i_sample = 0
    count = 0
    for imgs, targets in data_loader:
        # time_tmp = time.time()
        if device != torch.device("cpu"):
            torch.cuda.synchronize(device)

        imgs = list(_.to(device) for _ in imgs)
        outputs = model(imgs)
        outputs = [{k: v.to(torch.device("cpu")) for k, v in _.items()} for _ in outputs]
        # model_time = time.time() - time_tmp

        # coco_ds
        batch_gt_ds = convert_to_batch_ds(imgs, targets, i_sample)
        batch_dt_ds = load_output_to_batch_ds(batch_gt_ds, targets, outputs, i_sample, sc_thrsh)
        i_sample += len(targets)

        epoch_gt_ds = extend_to_epoch_ds(epoch_gt_ds, batch_gt_ds)
        epoch_dt_ds = extend_to_epoch_ds(epoch_dt_ds, batch_dt_ds)
        if count % print_iters == 0 or count == len(data_loader) - 1:
            print(f'Val: Epoch - {epoch:<3d} [{count:3d}/{len(data_loader)}]')
        count += 1

    cocoGt = convert_ds_to_cocoapi(epoch_gt_ds)
    cocoDt = convert_ds_to_cocoapi(epoch_dt_ds)

    # n_threads = torch.get_num_threads()
    Eval = COCOEval(cocoGt, cocoDt, iouType='bbox')
    Eval.params.iouThrs = eval_params["iouThrs"]
    Eval.params.recThrs = eval_params["recThrs"]
    Eval.params.maxDets = eval_params["maxDets"]
    Eval.params.areaRng = eval_params["areaRng"]
    Eval.params.areaRngLbl = eval_params["areaRngLbl"]
    Eval.evaluate()
    Eval.accumulate()#-> E.eval
    Eval.summarize()

    # torch.set_num_threads(n_threads)

    return Eval
