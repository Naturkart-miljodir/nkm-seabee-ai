# %% LIB
import argparse
from pathlib import Path
import itertools
import copy
from datetime import date
import json

import torch
import numpy as np
from pycocotools import mask as mask_util
from pycocotools.coco import COCO
import cv2
from shapely.geometry import Polygon
from shapely.geometry.multipolygon import MultiPolygon

from det_defaults import get_cfg_defaults
from dataset.DetDataset import read_image_to_rgb_numpy
from model.model_torchvision_FasterRCNN import load_model_torchvision

# %% FUNC
def glob_multiple_ext(dpath, ext):
    fpaths = []
    for x in ext:
        fpaths.extend([_ for _ in dpath.glob(x)])
    return fpaths

def generate_testImg(flist_test: list[Path]):
    for f in flist_test:
        img = read_image_to_rgb_numpy(str(f))
        img = (np.float32(img) / 255.)
        yield img

def generate_testImg_id(flist_test_pairs: list[tuple]):
    for imgId, f in flist_test_pairs:
        img = read_image_to_rgb_numpy(str(f))
        img = (np.float32(img) / 255.)
        yield imgId, img

def _grouper(iterable, n, fillvalue=None):
    iters = [iter(iterable)]*n
    return itertools.zip_longest(*iters, fillvalue=fillvalue)

def _compute_sliding_windows(img_shape:list[int], window_hw:list[int], stride:int):
    assert window_hw[0] <= img_shape[0] and window_hw[1] <= img_shape[1], "window_hw can't be larger than image shape!"
    hs = np.arange(0, img_shape[0]-window_hw[0], stride, dtype=int)
    ws = np.arange(0, img_shape[1]-window_hw[1], stride, dtype=int)
    hs = np.append(hs, img_shape[0]-window_hw[0])
    ws = np.append(ws, img_shape[1]-window_hw[1])
    return [(h, w) for h in hs for w in ws]

# %% FUNC 2
@torch.no_grad()
def predict_one_img_patches(model, img, cfg, thrsh, device):
    win_hw = cfg.TEST.SIZE
    dict_box = {k: [] for k in range(len(cfg.DATASET.CLASSES)+1)}
    dict_score = {k: [] for k in range(len(cfg.DATASET.CLASSES)+1)}
    hws_all = _compute_sliding_windows(img.shape[:2], window_hw=cfg.TEST.SIZE, stride=cfg.TEST.STRIDE)

    for hws in _grouper(hws_all, cfg.TEST.BS, fillvalue=(None, None)):
        hws = [(x,y) for x,y in hws if x is not None]

        img_patches = [np.copy(img[h:h + win_hw[0], w:w + win_hw[1]]).transpose((2, 0, 1)) for h, w in hws]
        img_patches = [torch.from_numpy(_).to(device) for _ in img_patches]

        outputs = model(img_patches)
        outputs = [{k: v.to(torch.device("cpu")) for k, v in _.items()} for _ in outputs]

        for output, hw in zip(outputs, hws):
            ids = output["scores"] > thrsh
            if not torch.any(ids):
                continue
            boxes = output["boxes"][ids]
            boxes[:, 2:] -= boxes[:, :2]
            boxes = boxes.numpy()
            scores = output['scores'][ids].numpy()
            labels = output['labels'][ids].numpy()

            for key in np.unique(labels):
                boxes_sub = copy.deepcopy(boxes[labels==key,:]).astype(np.double)
                scores_sub = copy.deepcopy(scores[labels==key]).astype(np.double)
                boxes_sub[:,0] += hw[1]
                boxes_sub[:,1] += hw[0]
                dict_box[key].append(boxes_sub)
                dict_score[key].append(scores_sub)

    return dict_box, dict_score


# %% FUNC 3
def cocopolys_to_box(cocopolys):
    cocoboxes = []
    polys = [np.array(_).reshape(int(len(_)/2),2).tolist() for _ in cocopolys]# [[[x1,y1],[x2,y2]], [[]], ]
    for poly in polys:
        xs, ys = zip(*poly)
        box = [min(xs), min(ys), max(xs)-min(xs), max(ys)-min(ys)]
        cocoboxes.append(box)
    return cocoboxes

def binary_mask_to_cocopolys(mask_bin, minP=4, tolerance=1.0):
    polys=[]
    contours=cv2.findContours(mask_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[-2]
    for contour in contours:
        if contour.shape[0] < minP:
            continue
        poly=Polygon(np.squeeze(contour))
        poly=poly.simplify(tolerance, preserve_topology=False)
        if type(poly) != MultiPolygon:
            polys.append(np.array(poly.exterior.coords).astype(int).ravel().tolist())
    return [x for x in polys if x]

def pyobj_to_mask(pyobj, h, w):
    rle = mask_util.frPyObjects(pyobj, h, w)
    rle = mask_util.merge(rle)
    return mask_util.decode(rle)

def make_json(dict_color, ds_img, ds_anno):
    dict_json = {"info": {}, "licenses": [],  "categories": [], "images": [], "annotations": []}
    dict_json["info"] = {"year": date.today().year, "version": str(1.0), "description": "seabee detection", "contributor": "Izzie Yi Liu", "url": "None", "data_created": date.today().isoformat()}
    dict_json["licenses"] = [{"id": 1, "name": "unknow"}]

    for key, value in dict_color.items():
        dict_json["categories"].append({"id": int(key), "name": value["name"]})
    dict_json["images"] = ds_img
    dict_json["annotations"] = ds_anno
    return dict_json

def save_coco(fpath, dict_json):
    with open(fpath, "w", encoding='utf-8') as f:
        json.dump(dict_json, f, ensure_ascii=False, indent=4, sort_keys=False)
    print(f"Saved: {fpath}")

# %% ARGS
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Predict using the images listed in cocoGT.")
    parser.add_argument("-model", required=True, type=str, help="./output/2021-12-08-0920/model_best.pth")
    # parser.add_argument("-dpath_img", required=True, type=str, help="/path/to/img/directory/")
    # parser.add_argument("-cocoGT", required=True, type=str, help="/path/to/cocoGT.json")
    parser.add_argument("-thrsh", required=False, default=0.5, type=float, help="score threshold. default 0.5")
    args = parser.parse_args()
    # dpath_img = Path("/home/yil/Data/seabee/20201013_nina/ORG/")
    # fpath_model = Path("/home/yil/Data/seabee/20201013_nina/output/2022-07-22-1100/model_best.pth")
    fpath_model = args.model
    dpath_model = Path(args.model).parent
    thrsh = args.thrsh
    # cocoGT = COCO("/home/yil/Data/seabee/20201013_nina/COCO/coco_remapped.json")
    # thrsh = 0.4

    fpath_yaml = list(dpath_model.glob("*.yaml"))
    assert len(fpath_yaml) == 1, f"Make sure there is only 1 .yaml file in {dpath_model}"
    print(f"Found config file: {str(fpath_yaml[0])}")

    # yaml
    cfg = get_cfg_defaults()
    cfg.merge_from_file(fpath_yaml[0])

    dpath_img = Path(cfg.DATASET.TEST.DPATHS_IMG[0])
    cocoGT = COCO(cfg.DATASET.TEST.FPATHS_COCO[0])
    flist_test_pairs = [(_["id"],dpath_img /_["file_name"]) for _ in cocoGT.loadImgs(cocoGT.getImgIds())]
    dict_color = {k: {'name': name, 'color':(np.random.random((1,3))*0.6+0.4).tolist()[0]} for k, name in enumerate(cfg.DATASET.CLASSES, 1)}
    device = torch.device(cfg.TRAIN.DEVICE)

    # %% Model
    model = load_model_torchvision(backbone="resnet50", n_classes=len(cfg.DATASET.CLASSES)+1)
    model.load_state_dict(torch.load(fpath_model)["model"])
    model.to(device)
    model.eval()

    # %% SAVE PRED
    ds_img = []
    ds_anno = []
    count_anno = 0
    for i, (img_id, img) in enumerate(generate_testImg_id(flist_test_pairs)):
        ds_img.append({"id": img_id, "file_name": flist_test_pairs[i][1].name, "height": img.shape[0], "width": img.shape[1]})

        dict_box_tmp, dict_score_tmp = predict_one_img_patches(model, img, cfg, thrsh, device)
        if not any(dict_score_tmp.values()):
            continue
        for key, boxes in dict_box_tmp.items():
            if boxes:
                cocoboxes = cocopolys_to_box(binary_mask_to_cocopolys(pyobj_to_mask(np.vstack(boxes), img.shape[0], img.shape[1])))
                for box_final in cocoboxes:
                    ds_anno.append({"id": count_anno,
                                    "image_id": img_id,
                                    "category_id": key,
                                    "bbox": box_final,
                                    "area": box_final[2]*box_final[3],
                                    "iscrowd": 0})
                    count_anno += 1

        if img_id % 10 == 0:
            print(f"Finished {img_id} / {len(flist_test_pairs)}")

    dict_json = make_json(dict_color, ds_img, ds_anno)
    save_coco(dpath_model / ("result_"+str(thrsh)+".json"), dict_json)
