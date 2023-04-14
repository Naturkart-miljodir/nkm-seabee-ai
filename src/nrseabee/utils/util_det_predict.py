import cv2
import torch
import numpy as np
import torchvision.transforms


def predict_per_img(model, img, device, input_image_size, pre_norm=False, use_half_precision=False):
    im_size_org = img.shape
    img = cv2.resize(img, input_image_size[::-1])  # input_image_size = [height, width]
    img_torch = torch.from_numpy((np.float32(img) / 255.).transpose((2, 0, 1))).to(device)

    if pre_norm:
        # Note that the torchvision FasterRCNN model handles this normalization internally
        normalize = torchvision.transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))
        img_torch = normalize(img_torch)

    if use_half_precision:
        img_torch = img_torch.half()

    with torch.no_grad():
        outputs = model([img_torch])

    # Scale the bboxes to fit the original input image size
    for output in outputs:
        dx = im_size_org[0] / img.shape[0]
        dy = im_size_org[1] / img.shape[1]
        for bbox in output['boxes']:
            bbox[0] = bbox[0] * dy
            bbox[1] = bbox[1] * dx
            bbox[2] = bbox[2] * dy
            bbox[3] = bbox[3] * dx

    return outputs
