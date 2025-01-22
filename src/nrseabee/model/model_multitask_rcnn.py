import torch
from torchvision.ops import boxes as box_ops
import torch.nn.functional as F
from typing import Optional, List, Dict, Tuple
from torchvision.models.detection.roi_heads import fastrcnn_loss, maskrcnn_loss, maskrcnn_inference, keypointrcnn_loss, keypointrcnn_inference
from torchvision.models.detection.roi_heads import RoIHeads
from torch import nn
import torchvision
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

# %% CF MULTI-TASK MODEL


class MySubclassPredictor(nn.Module):
    """
    XXX
    Args:
        in_channels (int): number of input channels
        num_classes (int): number of output classes (including background)
    """

    def __init__(self, in_channels, num_classes):
        super().__init__()
        self.cls_score = nn.Linear(in_channels, num_classes)

    def forward(self, x):
        if x.dim() == 4:
            torch._assert(
                list(x.shape[2:]) == [1, 1],
                f"x has the wrong shape, expecting the last two dimensions to be [1,1] instead of {list(x.shape[2:])}",
            )
        x = x.flatten(start_dim=1)
        scores = self.cls_score(x)

        return scores


class MyMultitaskRoIHeads(RoIHeads):
    """
    XXX/TODO: Make docstring.
    """
    def __init__(self, *args, **kwargs):
        self.n_classes_per_sub_task = kwargs.pop('n_classes_per_sub_task')
        self.ignore_label_for_each_sub_task = kwargs.pop('ignore_label_for_each_sub_task')
        self.sub_tasks_main_class_dependent = kwargs.pop('sub_tasks_main_class_dependent')
        self.use_batched_nms = kwargs.pop('use_batched_nms') if 'use_batched_nms' in kwargs else False
        self.class_weights = kwargs.pop('class_weights') if 'class_weights' in kwargs else None
        needed_params_default = {'fg_iou_thresh': 0.5, 'bg_iou_thresh': 0.5, 'batch_size_per_image': 512, 'positive_fraction': 0.25, 'bbox_reg_weights': None, 'score_thresh': 0.05, 'nms_thresh': 0.5, 'detections_per_img': 1000}
        kwargs = {**needed_params_default, **kwargs}
        super(MyMultitaskRoIHeads, self).__init__(*args, **kwargs)

        self.n_classes = self.box_predictor.cls_score.out_features

        # Create the sub-class predictors
        self.sub_class_predictors_for_each_main_task = nn.ModuleList()
        for n in self.n_classes_per_sub_task:
            sub_class_predictors = nn.ModuleList()
            for main_task in range(self.n_classes):
                sub_class_predictors.append(MySubclassPredictor(self.box_predictor.cls_score.in_features, n))
            self.sub_class_predictors_for_each_main_task.append(sub_class_predictors)

    def forward(
            self,
            features,  # type: Dict[str, Tensor]
            proposals,  # type: List[Tensor]
            image_shapes,  # type: List[Tuple[int, int]]
            targets=None,  # type: Optional[List[Dict[str, Tensor]]]
    ):
        # type: (...) -> Tuple[List[Dict[str, Tensor]], Dict[str, Tensor]]
        """
        Args:
            features (List[Tensor])
            proposals (List[Tensor[N, 4]])
            image_shapes (List[Tuple[H, W]])
            targets (List[Dict])
        """
        if targets is not None:
            for t in targets:
                # TODO: https://github.com/pytorch/pytorch/issues/26731
                floating_point_types = (torch.float, torch.double, torch.half)
                if not t["boxes"].dtype in floating_point_types:
                    raise TypeError(f"target boxes must of float type, instead got {t['boxes'].dtype}")
                if not t["labels"].dtype == torch.int64:
                    raise TypeError("target labels must of int64 type, instead got {t['labels'].dtype}")
                if self.has_keypoint():
                    if not t["keypoints"].dtype == torch.float32:
                        raise TypeError(f"target keypoints must of float type, instead got {t['keypoints'].dtype}")

        if self.training:
            proposals, matched_idxs, labels, regression_targets = self.select_training_samples(proposals, targets)
        else:
            labels = None
            regression_targets = None
            matched_idxs = None

        box_features = self.box_roi_pool(features, proposals, image_shapes)
        box_features = self.box_head(box_features)
        class_logits, box_regression = self.box_predictor(box_features)

        # Get logits for each sub-task
        all_sub_class_logits_for_each_main_task = []
        for sub_class_predictors in self.sub_class_predictors_for_each_main_task:
            sub_class_logits_for_each_main_task = []
            for main_task in range(self.n_classes):
                sub_class_logits = sub_class_predictors[main_task](box_features)
                sub_class_logits_for_each_main_task.append(sub_class_logits)
            all_sub_class_logits_for_each_main_task.append(sub_class_logits_for_each_main_task)

        result: List[Dict[str, torch.Tensor]] = []
        losses = {}
        if self.training:
            if labels is None:
                raise ValueError("labels cannot be None")
            if regression_targets is None:
                raise ValueError("regression_targets cannot be None")
            labels_initial_task = [lab[:, 0] for lab in labels]
            loss_classifier, loss_box_reg = fastrcnn_loss(class_logits, box_regression, labels_initial_task, regression_targets)  # Note: Here using the labels from the initial (obligatory) task only
            if self.class_weights is not None:
                # NOTE: Overrides the CE loss with a class-weighted focal loss
                alpha = torch.tensor(self.class_weights, dtype=torch.float32).to(class_logits.device)
                gamma = 2.0
                labs_tmp = torch.cat(labels_initial_task, dim=0)
                CE_loss = nn.CrossEntropyLoss(reduction='none')(class_logits, labs_tmp)
                pt = torch.exp(-CE_loss)  # Equivalent to softmax probability for true class
                alpha_per_sample = alpha[labs_tmp]  # Get alpha values for each sample based on the true class labels
                F_loss = alpha_per_sample * (1 - pt) ** gamma * CE_loss
                loss_classifier = F_loss.mean()

            losses = {"loss_classifier": loss_classifier, "loss_box_reg": loss_box_reg}

            # Then we move on to the additional tasks, and store losses in their respective 'loss_classifier_sub{ind}'
            task_ind = 1
            labels_initial_task_cat = torch.cat(labels_initial_task, dim=0)
            for sub_class_logits_for_each_main_task in all_sub_class_logits_for_each_main_task:
                labels_for_this_task_cat = torch.cat([lab[:, task_ind] for lab in labels], dim=0)
                idx_not_ignore = (labels_initial_task_cat != 0) & (labels_for_this_task_cat != self.ignore_label_for_each_sub_task[task_ind-1])
                if torch.any(idx_not_ignore):
                    if not self.sub_tasks_main_class_dependent[task_ind-1]:
                        labels_initial_task_cat_TMP = torch.ones_like(labels_initial_task_cat)  # Let all subtasks share the same classifier independent of main class
                    else:
                        labels_initial_task_cat_TMP = labels_initial_task_cat
                    tmp = [sub_class_logits_for_each_main_task[labels_initial_task_cat_TMP[ix]][None, ix].mT for ix in range(len(labels_initial_task_cat_TMP))]
                    sub_class_logits = torch.stack(tmp, dim=0).squeeze(-1)
                    loss_sub_classifier = F.cross_entropy(sub_class_logits[idx_not_ignore], labels_for_this_task_cat[idx_not_ignore], reduction='sum') / idx_not_ignore.shape[0]  # Make loss for the sub-tasks on the same scale as those from the main one
                    losses[f"loss_classifier_sub{task_ind}"] = loss_sub_classifier
                task_ind += 1
        else:
            if self.n_classes_per_sub_task:
                pred_labels_initial_task_cat = torch.tensor([torch.argmax(cl) for cl in class_logits])
                all_pred_subtask_scores = []
                for sub_task_main_class_dependent, sub_class_logits_for_each_main_task in zip(self.sub_tasks_main_class_dependent, all_sub_class_logits_for_each_main_task):
                    if not sub_task_main_class_dependent:
                        pred_labels_initial_task_cat_TMP = torch.ones_like(pred_labels_initial_task_cat)  # Let all subtasks share the same classifier independent of main class
                    else:
                        pred_labels_initial_task_cat_TMP = pred_labels_initial_task_cat
                    tmp = [sub_class_logits_for_each_main_task[pred_labels_initial_task_cat_TMP[ix]][None, ix].mT for ix in range(len(pred_labels_initial_task_cat_TMP))]
                    sub_class_logits = torch.stack(tmp, dim=0).squeeze(-1)
                    pred_scores_subtask = F.softmax(sub_class_logits, -1)
                    all_pred_subtask_scores.append(pred_scores_subtask)
                all_pred_subtask_scores_combined = torch.cat(all_pred_subtask_scores, 1)
                boxes, scores, labels, sub_labels, objectness_scores = self.postprocess_detections(class_logits, box_regression, proposals, image_shapes, all_pred_subtask_scores_combined)
            else:
                dummy_pred_subtask_scores = torch.zeros((class_logits.shape[0], 1), device=class_logits.device)
                boxes, scores, labels, _, objectness_scores = self.postprocess_detections(class_logits, box_regression, proposals, image_shapes, dummy_pred_subtask_scores)

            num_images = len(boxes)
            for i in range(num_images):
                tmp = {
                        "boxes": boxes[i],
                        "labels": labels[i],
                        "scores": scores[i],
                        "objectness_scores": objectness_scores[i],
                    }
                if self.n_classes_per_sub_task:
                    tmp["scores_subtasks"] = sub_labels[i]
                result.append(tmp)

        if self.has_mask():
            mask_proposals = [p["boxes"] for p in result]
            if self.training:
                if matched_idxs is None:
                    raise ValueError("if in trainning, matched_idxs should not be None")

                # during training, only focus on positive boxes
                num_images = len(proposals)
                mask_proposals = []
                pos_matched_idxs = []
                for img_id in range(num_images):
                    pos = torch.where(labels[img_id] > 0)[0]
                    mask_proposals.append(proposals[img_id][pos])
                    pos_matched_idxs.append(matched_idxs[img_id][pos])
            else:
                pos_matched_idxs = None

            if self.mask_roi_pool is not None:
                mask_features = self.mask_roi_pool(features, mask_proposals, image_shapes)
                mask_features = self.mask_head(mask_features)
                mask_logits = self.mask_predictor(mask_features)
            else:
                raise Exception("Expected mask_roi_pool to be not None")

            loss_mask = {}
            if self.training:
                if targets is None or pos_matched_idxs is None or mask_logits is None:
                    raise ValueError("targets, pos_matched_idxs, mask_logits cannot be None when training")

                gt_masks = [t["masks"] for t in targets]
                gt_labels = [t["labels"] for t in targets]
                rcnn_loss_mask = maskrcnn_loss(mask_logits, mask_proposals, gt_masks, gt_labels, pos_matched_idxs)
                loss_mask = {"loss_mask": rcnn_loss_mask}
            else:
                labels = [r["labels"] for r in result]
                masks_probs = maskrcnn_inference(mask_logits, labels)
                for mask_prob, r in zip(masks_probs, result):
                    r["masks"] = mask_prob

            losses.update(loss_mask)

        # keep none checks in if conditional so torchscript will conditionally
        # compile each branch
        if (
                self.keypoint_roi_pool is not None
                and self.keypoint_head is not None
                and self.keypoint_predictor is not None
        ):
            keypoint_proposals = [p["boxes"] for p in result]
            if self.training:
                # during training, only focus on positive boxes
                num_images = len(proposals)
                keypoint_proposals = []
                pos_matched_idxs = []
                if matched_idxs is None:
                    raise ValueError("if in trainning, matched_idxs should not be None")

                for img_id in range(num_images):
                    pos = torch.where(labels[img_id] > 0)[0]
                    keypoint_proposals.append(proposals[img_id][pos])
                    pos_matched_idxs.append(matched_idxs[img_id][pos])
            else:
                pos_matched_idxs = None

            keypoint_features = self.keypoint_roi_pool(features, keypoint_proposals, image_shapes)
            keypoint_features = self.keypoint_head(keypoint_features)
            keypoint_logits = self.keypoint_predictor(keypoint_features)

            loss_keypoint = {}
            if self.training:
                if targets is None or pos_matched_idxs is None:
                    raise ValueError("both targets and pos_matched_idxs should not be None when in training mode")

                gt_keypoints = [t["keypoints"] for t in targets]
                rcnn_loss_keypoint = keypointrcnn_loss(
                    keypoint_logits, keypoint_proposals, gt_keypoints, pos_matched_idxs
                )
                loss_keypoint = {"loss_keypoint": rcnn_loss_keypoint}
            else:
                if keypoint_logits is None or keypoint_proposals is None:
                    raise ValueError(
                        "both keypoint_logits and keypoint_proposals should not be None when not in training mode"
                    )

                keypoints_probs, kp_scores = keypointrcnn_inference(keypoint_logits, keypoint_proposals)
                for keypoint_prob, kps, r in zip(keypoints_probs, kp_scores, result):
                    r["keypoints"] = keypoint_prob
                    r["keypoints_scores"] = kps
            losses.update(loss_keypoint)

        return result, losses


    def postprocess_detections(
        self,
        class_logits,  # type: Tensor
        box_regression,  # type: Tensor
        proposals,  # type: List[Tensor]
        image_shapes,  # type: List[Tuple[int, int]]
        all_pred_subtask_scores_combined,  # Note: Cf. multi-task
    ):
        # type: (...) -> Tuple[List[Tensor], List[Tensor], List[Tensor]]
        device = class_logits.device
        num_classes = class_logits.shape[-1]

        boxes_per_image = [boxes_in_image.shape[0] for boxes_in_image in proposals]
        pred_boxes = self.box_coder.decode(box_regression, proposals)

        pred_scores = F.softmax(class_logits, -1)

        pred_boxes_list = pred_boxes.split(boxes_per_image, 0)
        pred_scores_list = pred_scores.split(boxes_per_image, 0)

        all_pred_subtask_scores_combined_list = all_pred_subtask_scores_combined.split(boxes_per_image, 0)

        # NOTE: All the scores for all the subtasks are concatenated; at a later stage one has to decompose it into each sub-task

        all_boxes = []
        all_scores = []
        all_labels = []
        all_scores_subtasks = []
        all_objectness_scores = []
        for boxes, scores, image_shape, subtasks_scores in zip(pred_boxes_list, pred_scores_list, image_shapes, all_pred_subtask_scores_combined_list):
            boxes = box_ops.clip_boxes_to_image(boxes, image_shape)

            # create labels for each prediction
            labels = torch.arange(num_classes, device=device)
            labels = labels.view(1, -1).expand_as(scores)

            # Extract P(background) and compute objectness score as 1 - P(background)
            objectness_scores = 1 - scores[:, 0]  # 1 - P(background)
            objectness_scores = objectness_scores.unsqueeze(1)
            objectness_scores = objectness_scores.expand(-1, scores.shape[1])  # Expand to the number of classes

            # remove predictions with the background label
            boxes = boxes[:, 1:]
            scores = scores[:, 1:]
            labels = labels[:, 1:]
            objectness_scores = objectness_scores[:, 1:]

            # Copy the sub-task scores onto the box for every class | XXX/TODO clarify
            subtasks_scores_expanded = torch.zeros((boxes.shape[0], boxes.shape[1], subtasks_scores.shape[1]), device=device)
            for ii in range(subtasks_scores_expanded.shape[1]):
                subtasks_scores_expanded[:, ii, :] = subtasks_scores
            scores_subs_x = subtasks_scores_expanded.view(-1, subtasks_scores.shape[1])

            # batch everything, by making every class prediction be a separate instance
            boxes = boxes.reshape(-1, 4)
            scores = scores.reshape(-1)
            labels = labels.reshape(-1)
            objectness_scores = objectness_scores.reshape(-1)

            # remove low scoring boxes
            inds = torch.where(scores > self.score_thresh)[0]
            boxes, scores, labels = boxes[inds], scores[inds], labels[inds]
            scores_subs_x = scores_subs_x[inds]
            objectness_scores = objectness_scores[inds]

            # remove empty boxes
            keep = box_ops.remove_small_boxes(boxes, min_size=1e-2)
            boxes, scores, labels = boxes[keep], scores[keep], labels[keep]
            scores_subs_x = scores_subs_x[keep]
            objectness_scores = objectness_scores[keep]

            if self.use_batched_nms:
                # non-maximum suppression, independently done per class
                keep = box_ops.batched_nms(boxes, scores, labels, self.nms_thresh)
            else:
                keep = box_ops.nms(boxes, scores, self.nms_thresh)  # Ignoring class labels when doing the nms
            # keep only topk scoring predictions
            keep = keep[: self.detections_per_img]
            boxes, scores, labels = boxes[keep], scores[keep], labels[keep]
            scores_subs_x = scores_subs_x[keep]
            objectness_scores = objectness_scores[keep]

            all_boxes.append(boxes)
            all_scores.append(scores)
            all_labels.append(labels)
            all_scores_subtasks.append(scores_subs_x)
            all_objectness_scores.append(objectness_scores)

        return all_boxes, all_scores, all_labels, all_scores_subtasks, all_objectness_scores


    def assign_targets_to_proposals(self, proposals, gt_boxes, gt_labels):
        # type: (List[Tensor], List[Tensor], List[Tensor]) -> Tuple[List[Tensor], List[Tensor]]
        matched_idxs = []
        labels = []
        for proposals_in_image, gt_boxes_in_image, gt_labels_in_image in zip(proposals, gt_boxes, gt_labels):

            if gt_boxes_in_image.numel() == 0:
                # Background image
                device = proposals_in_image.device
                clamped_matched_idxs_in_image = torch.zeros(
                    (proposals_in_image.shape[0],), dtype=torch.int64, device=device
                )
                labels_in_image = torch.zeros((proposals_in_image.shape[0], gt_labels_in_image.shape[1]), dtype=torch.int64, device=device)  # Set all labels, for all sub-tasks, to zero
            else:
                #  set to self.box_similarity when https://github.com/pytorch/pytorch/issues/27495 lands
                match_quality_matrix = box_ops.box_iou(gt_boxes_in_image, proposals_in_image)
                matched_idxs_in_image = self.proposal_matcher(match_quality_matrix)

                clamped_matched_idxs_in_image = matched_idxs_in_image.clamp(min=0)

                labels_in_image = gt_labels_in_image[clamped_matched_idxs_in_image]
                labels_in_image = labels_in_image.to(dtype=torch.int64)

                # Label background (below the low threshold)
                bg_inds = matched_idxs_in_image == self.proposal_matcher.BELOW_LOW_THRESHOLD
                labels_in_image[bg_inds] = 0

                # Label ignore proposals (between low and high thresholds)
                ignore_inds = matched_idxs_in_image == self.proposal_matcher.BETWEEN_THRESHOLDS
                labels_in_image[ignore_inds] = -1  # -1 is ignored by sampler

            matched_idxs.append(clamped_matched_idxs_in_image)
            labels.append(labels_in_image)
        return matched_idxs, labels

def create_fasterrcnn_resnet50_fpn_v2_multitask(n_classes, n_classes_per_sub_task, ignore_label_for_each_sub_task, sub_tasks_main_class_dependent, min_size, max_size, class_weights=None, use_batched_nms=False):
    # Create a model with the extended, multi-task-handling RoiHeads
    model = torchvision.models.detection.fasterrcnn_resnet50_fpn_v2(weights='DEFAULT', trainable_backbone_layers=5, min_size=min_size, max_size=max_size, rpn_pre_nms_top_n_test=2000, rpn_post_nms_top_n_test=1000)
    model.roi_heads.box_predictor = FastRCNNPredictor(model.roi_heads.box_predictor.cls_score.in_features, n_classes+1)
    old_head = model.roi_heads
    model.roi_heads = MyMultitaskRoIHeads(box_roi_pool=old_head.box_roi_pool, box_head=old_head.box_head, box_predictor=old_head.box_predictor, detections_per_img=1000, n_classes_per_sub_task=n_classes_per_sub_task, ignore_label_for_each_sub_task=ignore_label_for_each_sub_task, use_batched_nms=use_batched_nms, sub_tasks_main_class_dependent=sub_tasks_main_class_dependent, class_weights=class_weights)
    return model

def create_fasterrcnn_resnet101_fpn_multitask(n_classes, n_classes_per_sub_task, ignore_label_for_each_sub_task, sub_tasks_main_class_dependent, min_size, max_size, class_weights=None, use_batched_nms=False):
    # Create a model with the extended, multi-task-handling RoiHeads
    from torchvision.models.detection import FasterRCNN
    from torchvision.models.detection.backbone_utils import resnet_fpn_backbone
    from torchvision.models.resnet import ResNet101_Weights, ResNet50_Weights

    # Try to do the same as in torchvision.models.detection.fasterrcnn_resnet50_fpn_v2, except for the final loading of the weights

    backbone = torchvision.models.resnet.resnet101(weights=ResNet101_Weights.DEFAULT)
    backbone = torchvision.models.detection.backbone_utils._resnet_fpn_extractor(backbone, 5, norm_layer=nn.BatchNorm2d)

    rpn_anchor_generator = torchvision.models.detection.faster_rcnn._default_anchorgen()
    rpn_head = torchvision.models.detection.rpn.RPNHead(backbone.out_channels, rpn_anchor_generator.num_anchors_per_location()[0], conv_depth=2)
    box_head = torchvision.models.detection.faster_rcnn.FastRCNNConvFCHead(
        (backbone.out_channels, 7, 7), [256, 256, 256, 256], [1024], norm_layer=nn.BatchNorm2d
    )
    model = FasterRCNN(
        backbone,
        num_classes=n_classes+1,
        rpn_anchor_generator=rpn_anchor_generator,
        rpn_head=rpn_head,
        box_head=box_head,
        min_size=min_size,
        max_size=max_size,
        rpn_pre_nms_top_n_test=2000,
        rpn_post_nms_top_n_test=1000,
    )

    # if weights is not None:
    #     model.load_state_dict(weights.get_state_dict(progress=progress))

    # model.roi_heads.box_predictor = FastRCNNPredictor(model.roi_heads.box_predictor.cls_score.in_features, n_classes+1)
    old_head = model.roi_heads
    model.roi_heads = MyMultitaskRoIHeads(box_roi_pool=old_head.box_roi_pool, box_head=old_head.box_head, box_predictor=old_head.box_predictor, detections_per_img=1000, n_classes_per_sub_task=n_classes_per_sub_task, ignore_label_for_each_sub_task=ignore_label_for_each_sub_task, use_batched_nms=use_batched_nms, sub_tasks_main_class_dependent=sub_tasks_main_class_dependent, class_weights=class_weights)

    return model

