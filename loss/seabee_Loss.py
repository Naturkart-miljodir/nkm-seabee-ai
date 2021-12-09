import torch
import torch.nn as nn
import torch.nn.functional as F

# %% ACW_LOSS
class ACW_loss(nn.Module):
    def __init__(self,  ini_weight=0, ini_iteration=0, eps=1e-5, ignore_index=None):
        super(ACW_loss, self).__init__()
        self.ignore_index = ignore_index
        self.weight = ini_weight
        self.itr = ini_iteration
        self.eps = eps

    def forward(self, prediction, target):
        """
        pred :    shape (N, C, H, W)
        target :  shape (N, H, W) ground truth, dtype: int64
        return:  loss_acw
        """
        pred = F.softmax(prediction, 1)
        one_hot_label, mask = self.encode_one_hot_label(pred, target)
        acw = self.adaptive_class_weight(pred, one_hot_label, mask)

        l2_error = torch.pow((one_hot_label - pred), 2)
        # one = torch.ones_like(l2_error)

        pnc = l2_error - ((1. - l2_error + self.eps) / (1. + l2_error + self.eps)).log()
        loss_pnc = torch.sum(acw * pnc, 1)

        # dice loss
        intersection = 2 * torch.sum(pred * one_hot_label, dim=(0, 2, 3)) + self.eps
        union = pred + one_hot_label
        if mask is not None:
            union[mask] = 0
        union = torch.sum(union, dim=(0, 2, 3)) + self.eps
        #denominator = np.sum(np.square(y_pred) + np.square(y_true), axes)
        loss_dice = intersection / union

        return loss_pnc.mean() - loss_dice.mean().log()

    def adaptive_class_weight(self, pred, one_hot_label, mask=None):
        self.itr += 1

        sum_class = torch.sum(one_hot_label, dim=(0, 2, 3))#size=(n_class,1):[class1_count, class2_count,...]
        sum_norm = sum_class / sum_class.sum()

        self.weight = (self.weight * (self.itr - 1) + sum_norm) / self.itr
        mfb = self.weight.mean() / (self.weight + self.eps)
        mfb = mfb / mfb.sum()#size(4)
        acw = (1. + pred + one_hot_label) * mfb.unsqueeze(-1).unsqueeze(-1)#size(4,1)

        if mask is not None:
            acw[mask] = 0

        return acw

    def encode_one_hot_label(self, pred, target):
        one_hot_label = pred.detach() * 0 # device: cuda
        # one_hot_label = torch.zeros(pred.size())
        if self.ignore_index is not None:
            mask = (target == self.ignore_index)
            target = target.clone()
            target[mask] = 0
            one_hot_label.scatter_(1, target.unsqueeze(1), 1)
            mask = mask.unsqueeze(1).expand_as(one_hot_label)
            one_hot_label[mask] = 0
            return one_hot_label, mask
        else:
            # target2 = torch.tensor([[[2,3,0],[1,0,0]], [[0,1,0], [0,0,0]]], dtype=torch.int64)
            # one_hot_label = torch.zeros(2,4,2,3)
            # one_hot_label.scatter_(1, target2.unsqueeze(1), 1)
            one_hot_label.scatter_(1, target.unsqueeze(1), 1)
            return one_hot_label, None

# class adaptive_wce2(nn.Module):
    # def __init__(self, reduction='mean', adpw=True, ignore=-1):
        # super(adaptive_wce2, self).__init__()
        # self.reduction = reduction
        # self.ignore = ignore
        # self.adpw = adpw
        # self.weight = 0
        # self.itr = 0

    # def forward(self, pred, label):
        # num_classes = pred.shape[1]
        # true_1_hot = torch.eye(num_classes)[label.squeeze(1)].cuda()
        # true_1_hot = true_1_hot.permute(0, 3, 1, 2).float()
        # if self.adpw:
            # self.itr += 1
            # sum_class = torch.sum(true_1_hot, dim=(0, 2, 3))
            # sum_norm = sum_class / sum_class.sum()

            # self.weight = (self.weight * (self.itr - 1) + sum_norm) / self.itr
            # median_freq = self.weight.mean()
            # adpw = median_freq / (self.weight + 1.e-5)
            # adpw = adpw * num_classes / adpw.sum()
            # adpw = adpw.cuda()
        # else:
            # adpw = torch.ones(num_classes).cuda()

        # w = adpw.unsqueeze(-1).unsqueeze(-1)
        # # true_1_hot = torch.eye(num_classes)[label.squeeze(1)].cuda()
        # # true_1_hot = true_1_hot.permute(0, 3, 1, 2).float()
        # p = F.softmax(pred, 1)
        # l1 = torch.pow((true_1_hot - p), 2)
        # ce = torch.log(1 - l1 + 1e-7)

        # # w_true = torch.ones_like(label)*w
        # # loss = F.nll_loss(
        # #     (1. - l1),  # F.softmax(pred, 1),
        # #     true,
        # #     weight=adpw,
        # #     ignore_index=self.ignore,
        # #     reduction=self.reduction)
        # # dims = (0,) + tuple(range(2, label.ndimension()))
        # loss1 = torch.sum(w*l1, 1)
        # loss2 = torch.sum(w*ce, 1)

        # return loss1.mean() - loss2.mean()


# class adaptive_wce3(nn.Module):
    # def __init__(self, reduction='mean', adpw=True, ignore=-1):
        # super(adaptive_wce3, self).__init__()
        # self.reduction = reduction
        # self.ignore = ignore
        # self.adpw = adpw
        # self.weight = 0
        # self.itr = 0

    # def forward(self, pred, label):
        # num_classes = pred.shape[1]
        # true_1_hot = torch.eye(num_classes)[label.squeeze(1)].cuda()
        # true_1_hot = true_1_hot.permute(0, 3, 1, 2).float()
        # p = F.softmax(pred, 1)
        # if self.adpw:
            # self.itr += 1
            # sum_class = torch.sum(true_1_hot, dim=(0, 2, 3))
            # sum_norm = sum_class / sum_class.sum()

            # self.weight = (self.weight * (self.itr - 1) + sum_norm) / self.itr
            # median_freq = self.weight.mean()
            # adpw = median_freq / (self.weight + 1.e-5)
            # adpw = adpw / adpw.sum()
            # adpw = adpw.cuda()
        # else:
            # adpw = torch.ones(num_classes).cuda()

        # un = torch.sum(p+true_1_hot, (0, 2, 3))+2e-7
        # jt = torch.sum(p*true_1_hot, (0, 2, 3))+1e-7
        # uio = 2*jt/un
        # uio = torch.log(uio.mean())
        # w = (1. + p + true_1_hot) * adpw.unsqueeze(-1).unsqueeze(-1)
        # l1 = torch.pow((true_1_hot - p), 2)
        # ce = torch.log((1 - l1 + 1e-7)/(1 + l1))

        # loss1 = torch.sum(w*l1, 1)
        # loss2 = torch.sum(w*ce, 1)

        # return loss1.mean() - loss2.mean() - uio


# class adaptive_wce(nn.Module):
    # def __init__(self, reduction='mean', adpw = True, ignore=-1):
        # super(adaptive_wce, self).__init__()
        # self.reduction = reduction
        # self.ignore = ignore
        # self.adpw = adpw
        # self.weight = 0
        # self.itr = 0

    # def forward(self, pred, label):
        # if self.adpw:
            # num_classes = pred.shape[1]
            # true_1_hot = torch.eye(num_classes)[label.squeeze(1)]
            # true_1_hot = true_1_hot.permute(0, 3, 1, 2).float()
            # self.itr += 1
            # # pn = torch.sum(true_1_hot, dims)
            # sum_class = torch.sum(true_1_hot, dim=(0, 2, 3))
            # sum_norm = sum_class / sum_class.sum()

            # self.weight = (self.weight * (self.itr - 1) + sum_norm) / self.itr
            # median_freq = self.weight.mean()
            # adpw = median_freq/(self.weight + 1.e-5)
            # adpw = adpw / adpw.sum()
            # adpw = adpw.cuda()
        # else:
            # adpw = None

        # loss = F.nll_loss(
            # F.log_softmax(pred, 1),
            # label,
            # weight=adpw,
            # ignore_index=self.ignore,
            # reduction=self.reduction)

        # return loss


# class Dice_loss(nn.Module):
    # def __init__(self, smooth=1e-5):
        # super(Dice_loss, self).__init__()
        # self.smooth = smooth

    # def forward(self, pred, target):
        # pred = pred.contiguous()
        # target = target.contiguous()
        # one_hot_label = pred.detach() * 0
        # one_hot_label.scatter_(1, target.unsqueeze(1), 1)

        # intersection = (pred * one_hot_label).sum(dim=2).sum(dim=2)

        # loss = (1 - ((2. * intersection + self.smooth) / (pred.sum(dim=2).sum(dim=2) + one_hot_label.sum(dim=2).sum(dim=2) + self.smooth)))

        # return loss.mean()

# %% LR
# def lr_poly(base_lr, iter, max_iter, power):
    # return base_lr * ((1 - float(iter) / max_iter) ** (power))

# def adjust_learning_rate(optimizer, i_iter, cfg):
    # # lr = lr_poly(opt.LR, i_iter, opt.MAX_ITER, opt.LR_DECAY)
    # lr = cfg.LR * ((1 - float(i_iter) / cfg.MAX_ITER) ** cfg.LR_DECAY)
    # optimizer.param_groups[0]['lr'] = lr  # weights
    # optimizer.param_groups[0]['weight_decay'] = cfg.WEIGHT_DECAY
    # optimizer.param_groups[1]['lr'] = lr * 2.0  # bias
    # return lr


