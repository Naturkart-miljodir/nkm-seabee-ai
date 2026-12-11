import numpy as np
import pandas as pd
import torch
from torchmetrics.classification import MulticlassAUROC

from nrseabee.seg_defaults import CLASS_CODE_LENGTHS_HIERARCHICAL
from nrseabee.utils.util_seg import get_targets_in_levels


def aggregate_to_level(df_cm: pd.DataFrame, level_name: str) -> pd.DataFrame:
    """
    Aggregate a confusion matrix to a specific level by truncating codes.

    Only includes entries where both true and predicted codes are at the
    target level or deeper (have enough characters to represent that level).

    For example, an entry (true="181110", pred="13") is included in level_1
    (truncated to true="18", pred="13") but excluded from level_2 and level_3
    because "13" doesn't have enough characters.
    """
    target_length = CLASS_CODE_LENGTHS_HIERARCHICAL[level_name]

    # Filter: only keep rows/columns with codes long enough for this level.
    # A 2-character code like "13" can only be represented at level_1.
    row_mask = df_cm.index.str.len() >= target_length
    col_mask = df_cm.columns.str.len() >= target_length
    df_level = df_cm.loc[row_mask, col_mask].copy()

    # Truncate codes to target level (e.g., "181110" -> "18" for level_1)
    df_level.index = df_level.index.str[:target_length]
    df_level.columns = df_level.columns.str[:target_length]

    # After truncation, multiple rows/columns may have the same code.
    # Group and sum to combine them (e.g., all "1811xx" codes -> "18").
    df_level = df_level.groupby(df_level.index).sum()
    df_level = df_level.T.groupby(df_level.columns).sum().T

    return df_level.sort_index(axis=0).sort_index(axis=1)


def compute_accuracy(pred, targets, ignore_index=255):
    mask_valid = (targets != ignore_index).cpu().numpy()
    pred_valid = pred[mask_valid]
    gt_valid = targets.cpu().numpy()[mask_valid]

    total_pixel = mask_valid.sum()
    if total_pixel > 0:
        intersection = pred_valid == gt_valid
        acc = (intersection.sum() / total_pixel) * 100
    else:
        acc = 0.0
    return acc


def compute_counts(gt, pred, class_bins):
    assert gt.shape == pred.shape, "gt and pred shapes mismatch"
    intersection = pred[pred == gt]

    n_t_i = np.histogram(gt, bins=class_bins)[0]
    n_p_i = np.histogram(pred, bins=class_bins)[0]
    n_tp_i = np.histogram(intersection, bins=class_bins)[0]
    n_union_i = n_t_i + n_p_i - n_tp_i

    return n_t_i, n_tp_i, n_union_i


def compute_zero_filled_miou_batch(pred, targets, bins_hist, ignore_index=255):
    """Compute a batch-level mIoU estimate for progress bar.
    
    Unlike standard mIoU, which is computed from confusion/count totals aggregated
    over the whole dataset, this function computes mIoU on a single batch. It
    averages over all classes in `bins_hist`, and classes absent from the batch are
    assigned IoU = 0 (because their union is zero). This makes the result
    downward-biased for small or sparse batches and unsuitable as an unbiased
    estimate of dataset-level mIoU.

    Warning:
        This helper is biased when used on individual batches because classes
        absent from the batch contribute zero IoU and each batch is weighted
        equally regardless of valid-pixel count.
    """
    
    mask_valid = (targets != ignore_index).cpu().numpy()
    gt_valid = targets.cpu().numpy()[mask_valid]
    pred_valid = pred[mask_valid]

    n_t_i, n_tp_i, n_union_i = compute_counts(gt_valid, pred_valid, bins_hist)
    iu_i = (
        np.divide(
            n_tp_i,
            n_union_i,
            out=np.zeros_like(n_tp_i).astype(float),
            where=n_union_i != 0,
        )
        * 100
    )
    if len(n_t_i) > 0:
        miou = float(iu_i.sum() / len(n_t_i))
    else:
        miou = 0.0
    return miou


def compute_seg_scores(n_t_i, n_tp_i, n_union_i):
    n_valid_class = np.count_nonzero(n_t_i)
    accs = np.divide(n_tp_i, n_t_i) * 100
    ious = np.divide(n_tp_i, n_union_i) * 100
    pA = float(n_tp_i.sum() / n_t_i.sum()) * 100
    mA = float(np.nansum(accs) / n_valid_class)
    mIoU = float(np.nansum(ious) / n_valid_class)
    fIU = float(np.nansum(ious * (n_t_i / n_t_i.sum())))
    return accs, ious, pA, mA, mIoU, fIU


class SegCountAccumulator:
    """Accumulate per-class TP / target / union counts across batches or tiles."""

    def __init__(self, n_classes):
        self.n_t = np.zeros(n_classes, dtype=np.int64)
        self.n_tp = np.zeros(n_classes, dtype=np.int64)
        self.n_union = np.zeros(n_classes, dtype=np.int64)

    def update(self, gt, pred, class_bins):
        n_t_i, n_tp_i, n_union_i = compute_counts(gt, pred, class_bins)
        self.n_t += n_t_i.astype(np.int64)
        self.n_tp += n_tp_i.astype(np.int64)
        self.n_union += n_union_i.astype(np.int64)

    def compute_seg_scores_from_counts(self):
        return compute_seg_scores(self.n_t, self.n_tp, self.n_union)


class AurocAccumulator:
    """Macro multiclass AUROC accumulator for segmentation validation.

    Wraps torchmetrics' `MulticlassAUROC` with a thresholded approximation so
    memory is O(n_classes * n_thresholds) regardless of the number of valid
    pixels fed in across batches. All valid validation pixels are passed
    through; there is no per-batch sampling.

    The final macro average is taken only over classes that have both positive
    and negative validation pixels. A class with no positives (placeholder or
    absent L3 codes) or no negatives has an undefined one-vs-rest AUROC;
    torchmetrics scores such a class as 0.0, which under `average="macro"`
    drags the mean toward random (~0.5 in our runs) even when the present
    classes score ~0.9. To avoid that, the metric is built with `average=None`
    and `compute()` macro-averages only the well-defined classes.

    Inputs are moved to CPU before being passed to torchmetrics. Validation may
    already be running on CUDA, but the thresholded AUROC state is small and the
    CPU path avoids backend-specific scatter/index behavior. The torchmetrics
    update is run with deterministic algorithms temporarily disabled because its
    deterministic bincount fallback can allocate O(n_pixels * n_thresholds)
    memory.

    """

    def __init__(self, n_classes, ignore_index, n_thresholds):
        self.n_classes = n_classes
        self.ignore_index = ignore_index
        self.target_counts = torch.zeros(n_classes, dtype=torch.long)
        self.total_valid = 0
        # No `ignore_index` here: `update` already strips ignored pixels before
        # calling `self.metric.update`, so the metric never sees them.
        self.metric = MulticlassAUROC(
            num_classes=n_classes,
            average=None,
            thresholds=n_thresholds,
        )

    def update(self, probs, targets_level):
        with torch.no_grad():
            probs_flat = probs.permute(0, 2, 3, 1).reshape(-1, probs.shape[1])
            gt_flat = targets_level.reshape(-1).to(probs_flat.device)
            valid = gt_flat != self.ignore_index
            probs_valid = probs_flat[valid].cpu()
            gt_valid = gt_flat[valid].cpu().long()

        if gt_valid.numel() == 0:
            return

        if gt_valid.min() < 0 or gt_valid.max() >= self.n_classes:
            raise ValueError(
                f"AUROC targets must be in [0, {self.n_classes}), "
                f"got min={int(gt_valid.min())}, max={int(gt_valid.max())}"
            )

        # See class docstring: keep torchmetrics on CPU.
        assert probs_valid.device.type == "cpu"
        assert gt_valid.device.type == "cpu"
        self.target_counts += torch.bincount(gt_valid, minlength=self.n_classes)
        self.total_valid += int(gt_valid.numel())
        deterministic_enabled = torch.are_deterministic_algorithms_enabled()
        deterministic_warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
        try:
            torch.use_deterministic_algorithms(False)
            self.metric.update(probs_valid, gt_valid)
        finally:
            torch.use_deterministic_algorithms(
                deterministic_enabled,
                warn_only=deterministic_warn_only,
            )

    def compute(self):
        # NaN is an intentional sentinel for "no usable data this epoch": either
        # no valid pixels at all, or no class had both positive and negative
        # pixels. Best-AUROC checkpoint selection starts from -inf and maximises
        # (see seg_04_train.py); since `nan > x` is always False, a sentinel
        # epoch can never win the checkpoint, unlike a 0.0 sentinel which would
        # beat the initial -inf on a no-data first epoch.
        if self.total_valid == 0:
            return float("nan")

        per_class_auroc = self.metric.compute()
        # A class needs both positives and negatives for a defined AUROC.
        defined = (self.target_counts > 0) & (self.target_counts < self.total_valid)
        if not bool(defined.any()):
            return float("nan")
        return float(per_class_auroc[defined].mean().item())


class OodScoreAccumulator:
    """Accumulate per-class score sum / sum-of-squares / count across batches.

    Tracks the first raw moment E[X] and second raw moment E[X^2] so mean and
    std can be recovered via std = sqrt(max(0, E[X^2] - E[X]^2)).

    `class_map=None` signals a flat (single-level) criterion; otherwise
    `class_map` is the [n_levels, n_classes_all] tensor used to project the
    full-class targets into per-level targets.
    """

    def __init__(self, n_classes_all, level, class_map, ignore_index):
        self.n_classes_all = n_classes_all
        self.class_code_to_level_idx = level
        self.class_map = class_map
        self.ignore_index = ignore_index
        self.sum = np.zeros(n_classes_all, dtype=np.float64)
        self.sum_square = np.zeros(n_classes_all, dtype=np.float64)
        self.count = np.zeros(n_classes_all, dtype=np.int64)

    def update(self, ood_scores, targets):
        with torch.no_grad():
            scores = ood_scores.cpu()
            targets_cpu = targets.cpu()
            if self.class_map is None:
                targets_levels = [targets_cpu]
            else:
                targets_levels = [
                    get_targets_in_levels(targets_cpu, self.class_map[level_idx], self.ignore_index)
                    for level_idx in range(3)
                ]

            for cl in range(self.n_classes_all):
                ind_cl = torch.where(targets_levels[self.class_code_to_level_idx[cl]] == cl)
                if len(ind_cl[0]) > 0:
                    scores_cl = scores[:, cl, :, :][ind_cl]
                    self.sum[cl] += float(scores_cl.sum())
                    self.sum_square[cl] += float((scores_cl ** 2).sum())
                    self.count[cl] += len(ind_cl[0])

    def compute_mean_std(self):
        """Return per-class OOD score mean/std and a mask of classes with data.

        Classes with no observed target pixels keep the initialized 0.0 mean
        and std values, with `has_scores=False`. This differs from
        `AurocAccumulator`, where undefined validation data is represented as
        NaN; `test_ood_outputs_have_expected_shape_and_absent_zero` depends on
        absent OOD classes staying finite zeros in saved model metadata.
        """
        mean = np.zeros(self.n_classes_all, dtype=np.float32)
        std = np.zeros(self.n_classes_all, dtype=np.float32)

        has_scores = self.count > 0
        mean[has_scores] = self.sum[has_scores] / self.count[has_scores]
        mean_square_nz = self.sum_square[has_scores] / self.count[has_scores]
        # std = sqrt(max(0, E[X^2] - E[X]^2))
        std[has_scores] = np.sqrt(
            np.maximum(0.0, mean_square_nz - mean[has_scores] ** 2)
        )

        return mean, std, has_scores
