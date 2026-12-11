import numpy
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from typing import List

EPS: float = 1e-10

# Region regularization loss
# From paper: https://arxiv.org/abs/2104.08717v4
# Do we really need dice? The Hidden Region-Size Biases of Segmentation Losses
# https://github.com/by-liu/SegLossBias/blob/81fb0a47748f3151f656b40b92f93cf27801f289/losses_nnunet/ce_bias.py#L144

def expand_onehot_labels(labels, target_shape, ignore_index):
    """Expand onehot labels to match the size of prediction."""
    bin_labels = labels.new_zeros(target_shape)
    valid_mask = (labels >= 0) & (labels != ignore_index)
    inds = torch.nonzero(valid_mask, as_tuple=True)

    if inds[0].numel() > 0:
        if labels.dim() == 3:
            bin_labels[inds[0], labels[valid_mask], inds[1], inds[2]] = 1
        elif labels.dim() == 4:
            bin_labels[inds[0], labels[valid_mask], inds[1], inds[2], inds[3]] = 1
        else:
            bin_labels[inds[0], labels[valid_mask]] = 1

    return bin_labels, valid_mask

def get_region_proportion(x: torch.Tensor, valid_mask: torch.Tensor = None) -> torch.Tensor:
    """Get region proportion
    Args:
        x : one-hot label map/mask
        valid_mask : indicate the considered elements
    """
    if valid_mask is not None:
        x = torch.einsum("bcxy,bxy->bcxy", x, valid_mask)
        cardinality = torch.einsum("bxy->b", valid_mask).unsqueeze(dim=1).repeat(1, x.shape[1])
        # if valid_mask.dim() == 4:
        #     x = torch.einsum("bcwh, bcwh->bcwh", x, valid_mask)
        #     cardinality = torch.einsum("bcwh->bc", valid_mask)
        # else:
        #     x = torch.einsum("bcwh,bwh->bcwh", x, valid_mask)
        #     cardinality = torch.einsum("bwh->b", valid_mask).unsqueeze(dim=1).repeat(1, x.shape[1])
    else:
        cardinality = x.shape[2] * x.shape[3] * x.shape[4]

    # region_proportion = (torch.einsum("bcxyz->bc", x) + EPS) / (cardinality + EPS)
    region_proportion = (torch.sum(x, dim=(2, 3)) + EPS) / (cardinality + EPS)

    return region_proportion

def get_gt_proportion(labels: torch.Tensor,
                target_shape,
                ignore_index: int = 255):

    bin_labels, valid_mask = expand_onehot_labels(labels, target_shape, ignore_index)

    gt_proportion = get_region_proportion(bin_labels, valid_mask)
    return gt_proportion, valid_mask

def get_pred_proportion(logits: torch.Tensor,
                        temp: float = 1.0,
                        activate: bool = True,
                        valid_mask=None):
    if activate:
        preds = F.log_softmax(temp * logits, dim=1).exp()
    else:
        preds = logits

    pred_proportion = get_region_proportion(preds, valid_mask)
    return pred_proportion

class DiceLoss:
    "Dice loss for segmentation"
    def __init__(self, 
        axis:int=1, # Class axis
        smooth:float=1e-6, # Helps with numerical stabilities in the IoU division
        reduction:str="sum", # PyTorch reduction to apply to the output
        square_in_union:bool=False, # Squares predictions to increase slope of gradients
        ignore_index:int=255
    ):
        # store_attr()
        self.axis = axis
        self.reduction = reduction
        self.smooth = smooth
        self.square_in_union = square_in_union
        self.ignore_index = ignore_index
        
    def __call__(self, pred:Tensor, targ:Tensor) -> Tensor:
        "One-hot encodes targ, then runs IoU calculation then takes 1-dice value"
        targ = self._one_hot(targ, pred.shape[self.axis])

        # pred, targ = TensorBase(pred), TensorBase(targ)
        assert pred.shape == targ.shape, 'input and target dimensions differ, DiceLoss expects non one-hot targs'
        pred = self.activation(pred)
        # sum_dims = list(range(2, len(pred.shape)))
        sum_dims = [0, 2, 3]
        inter = torch.sum(pred*targ, dim=sum_dims) #inter=0 if ignore_index        
        union = (torch.sum(pred**2+targ, dim=sum_dims) if self.square_in_union
            else torch.sum(pred+targ, dim=sum_dims))
        dice_score = (2. * inter + self.smooth)/(union + self.smooth)
        loss = 1.0 - dice_score

        if self.reduction == 'mean':
            loss = loss.mean()
        elif self.reduction == 'sum':
            loss = loss.sum()
        return loss

    @staticmethod
    def _one_hot(
        x:Tensor, # Non one-hot encoded targs
        classes:int, # The number of classes 
        axis:int=1 # The axis to stack for encoding (class dimension)
    ) -> Tensor:
        "Creates one binary mask per class"
        return torch.stack([torch.where(x==c, 1, 0) for c in range(classes)], axis=axis)
    
    def activation(self, x:Tensor) -> Tensor: 
        "Activation function applied to model output"
        return F.softmax(x, dim=self.axis)
    
    def decodes(self, x:Tensor) -> Tensor:
        "Converts model output to target format"
        return x.argmax(dim=self.axis)

class ComboLoss(nn.Module):
    def __init__(self, weight=None, size_average=True, 
                 ce_ratio=0.5, alpha=0.5, label_smoothing = 0.0,
                 ignore_index=None):
        super(ComboLoss, self).__init__()

        self.ignore_index = ignore_index
        self.ce_ratio = ce_ratio #weighted contribution of modified CE loss compared to Dice loss
        self.alpha = alpha # < 0.5 penalises FP more, > 0.5 penalises FN more
        self.dice_loss = DiceLoss(reduction="mean")
        self.ce_loss = nn.CrossEntropyLoss(ignore_index=self.ignore_index,
                                           label_smoothing=label_smoothing,
                                           )

    def forward(self, inputs, targets, smooth=1,  eps=1e-9):
        
        if self.ignore_index != None:
            mask = (targets == self.ignore_index)

        loss_dice = self.dice_loss(inputs, targets)
        loss_ce = self.ce_loss(inputs, targets)
        combo_loss = self.ce_ratio*loss_ce + (1.0 - self.ce_ratio)*loss_dice

        return combo_loss, None
    
    def eval(self, pred: Tensor) -> List[Tensor]:
        max_idx_3 = torch.argmax(pred, dim=1)
        return max_idx_3, pred

    def evaluate(self, outputs: Tensor):
        """Return (pred, probs, ood_scores) in one pass.

        Flat criteria have a single class level: ood_scores are the raw logits.
        """
        probs = torch.softmax(outputs, dim=1)
        return outputs.argmax(dim=1), probs, outputs