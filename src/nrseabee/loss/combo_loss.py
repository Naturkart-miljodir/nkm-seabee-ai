import numpy
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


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

        return combo_loss