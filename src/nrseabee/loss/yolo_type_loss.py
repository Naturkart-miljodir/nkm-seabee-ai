import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from nrseabee.loss.combo_loss import get_gt_proportion, get_pred_proportion


def marginalize_logits_torch(logits: Tensor, transition_mat: Tensor) -> Tensor:
    """Marginalize log-space predictions from a fine level to a coarser level.

    For each parent class, sums exp(logits) over its child classes,
    then takes the log.

    Note: numerically unstable (exp then log); use logsumexp for stability.

    Args:
        logits: (B, C_child, H, W) log-probability tensor
        transition_mat: (C_parent, C_child) boolean/float mapping matrix

    Returns:
        (B, C_parent, H, W) marginalized log-probability tensor
    """
    return torch.log(torch.einsum("bchw,pc->bphw", torch.exp(logits.float()), transition_mat.float())).contiguous()


def marginalize_probs_torch(probs: Tensor, transition_mat: Tensor) -> Tensor:
    """Marginalize probabilities from a fine level to a coarser level.

    For each parent class, sums probabilities over its child classes.

    Args:
        probs: (B, C_child, H, W) probability tensor (should sum to 1 along dim=1)
        transition_mat: (C_parent, C_child) boolean/float mapping matrix

    Returns:
        (B, C_parent, H, W) marginalized probability tensor
    """
    return torch.einsum("bchw,pc->bphw", probs.float(), transition_mat.float()).contiguous()


class YoloMarginalTypeLoss(nn.Module):
    """Compute hierarchical loss from finest-level logits."""

    def __init__(
        self,
        class_codes: Tensor,
        class_hier_mat: Tensor,
        *,
        ignore_index: int = 255,
        use_l1_region_loss: bool = False,
        use_multi_targ: bool = False,
    ):
        super().__init__()
        self.ind_lev1 = torch.where(class_codes < 1000)[0]
        self.ind_lev2 = torch.where((class_codes >= 1000) & (class_codes < 100000))[0]
        self.ind_lev3 = torch.where(class_codes >= 100000)[0]
        self.class_hier_mat = class_hier_mat
        self.ignore_index = ignore_index
        self.use_l1_region_loss = use_l1_region_loss
        self.use_multi_targ = use_multi_targ
        self.ce_loss = nn.NLLLoss(ignore_index=ignore_index)
        if self.use_l1_region_loss:
            print("Using L1 region loss")

    @staticmethod
    def one_hot_with_ignore_index(x: Tensor, classes: int) -> Tensor:
        return torch.stack(
            [torch.where(x == c, 1, 0) for c in range(classes)],
            dim=1,
        )

    def get_level_loss(self, level_target, level_prob, level_target_multi):
        if torch.all(level_target == self.ignore_index):
            return torch.tensor(0.0, device=level_prob.device, requires_grad=True)

        loss = self.ce_loss(torch.log(level_prob), level_target)
        if self.use_l1_region_loss:
            gt_proportion, valid_mask = get_gt_proportion(level_target_multi, level_prob.shape, self.ignore_index)
            pred_proportion = get_pred_proportion(level_prob, activate=False, valid_mask=valid_mask)
            loss += torch.abs(gt_proportion - pred_proportion).mean()
        return loss

    def get_level_targets(self, one_hot_target, indices_level):
        level_values, level_target = torch.max(one_hot_target[:, indices_level], dim=1)
        level_target[level_values == 0] = self.ignore_index
        return level_target

    def forward(self, logit: Tensor, targ: Tensor):
        self.class_hier_mat = self.class_hier_mat.to(targ.device)
        n_classes = self.class_hier_mat.shape[1]
        one_hot_targ = self.one_hot_with_ignore_index(targ, n_classes).float()
        B, _, H, W = one_hot_targ.shape
        multi_hot_targ = (
            torch.matmul(
                self.class_hier_mat.float(),
                one_hot_targ.reshape(B, n_classes, H * W),
            )
            .long()
            .reshape(B, n_classes, H, W)
        )

        l1_targ_multi = self.get_level_targets(multi_hot_targ, self.ind_lev1)
        l2_targ_multi = self.get_level_targets(multi_hot_targ, self.ind_lev2)
        l3_targ = self.get_level_targets(one_hot_targ, self.ind_lev3)
        targ_source = multi_hot_targ if self.use_multi_targ else one_hot_targ
        l1_targ = self.get_level_targets(targ_source, self.ind_lev1)
        l2_targ = self.get_level_targets(targ_source, self.ind_lev2)

        prob_lv3 = F.softmax(logit, dim=1)
        prob_lv2 = marginalize_probs_torch(prob_lv3, self.class_hier_mat[self.ind_lev2, :][:, self.ind_lev3])
        prob_lv1 = marginalize_probs_torch(prob_lv2, self.class_hier_mat[self.ind_lev1, :][:, self.ind_lev2])
        prob_lv1 = torch.clamp(prob_lv1, 1e-30, 1.0)
        prob_lv2 = torch.clamp(prob_lv2, 1e-30, 1.0)
        prob_lv3 = torch.clamp(prob_lv3, 1e-30, 1.0)

        loss1 = self.get_level_loss(l1_targ, prob_lv1, l1_targ_multi)
        loss2 = self.get_level_loss(l2_targ, prob_lv2, l2_targ_multi)
        loss3 = self.get_level_loss(l3_targ, prob_lv3, l3_targ)
        loss = loss1 + loss2 + loss3
        return loss, (loss1.item(), loss2.item(), loss3.item())

    def eval_hier(self, logit: Tensor):
        """Return predictions, probabilities and OOD scores for each level."""
        self.class_hier_mat = self.class_hier_mat.to(logit.device)
        prob_lv3 = F.softmax(logit, dim=1)
        prob_lv2 = marginalize_probs_torch(prob_lv3, self.class_hier_mat[self.ind_lev2, :][:, self.ind_lev3])
        prob_lv1 = marginalize_probs_torch(prob_lv2, self.class_hier_mat[self.ind_lev1, :][:, self.ind_lev2])
        pred_idx_3 = torch.argmax(prob_lv3, dim=1)
        pred_idx_2 = torch.argmax(prob_lv2, dim=1)
        pred_idx_1 = torch.argmax(prob_lv1, dim=1)

        ood_score_lv3 = logit
        ood_score_lv2 = marginalize_logits_torch(ood_score_lv3, self.class_hier_mat[self.ind_lev2, :][:, self.ind_lev3])
        ood_score_lv1 = marginalize_logits_torch(ood_score_lv2, self.class_hier_mat[self.ind_lev1, :][:, self.ind_lev2])
        return (
            (pred_idx_1, pred_idx_2, pred_idx_3),
            (prob_lv1, prob_lv2, prob_lv3),
            (ood_score_lv1, ood_score_lv2, ood_score_lv3),
        )

    def evaluate(self, outputs: Tensor):
        """Return finest-level preds/probs and all-level OOD scores."""
        preds, probs, oods = self.eval_hier(outputs)
        return preds[-1], probs[-1], torch.cat(oods, dim=1)
