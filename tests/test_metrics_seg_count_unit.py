import numpy as np
import pytest

from nrseabee.utils.util_metrics import SegCountAccumulator


GT = np.array([0, 0, 1, 1, 2, 2, 2])
PRED = np.array([0, 1, 1, 2, 2, 0, 2])
CLASS_BINS = np.arange(4)


def _accumulator():
    accum = SegCountAccumulator(n_classes=3)
    accum.update(GT, PRED, CLASS_BINS)
    return accum


def test_per_class_counts_match_confusion_matrix():
    accum = _accumulator()

    assert accum.n_t.tolist() == [2, 2, 3]
    assert accum.n_tp.tolist() == [1, 1, 2]
    assert accum.n_union.tolist() == [3, 3, 4]


def test_pixel_accuracy_matches_confusion_matrix():
    accum = _accumulator()

    _, _, pixel_accuracy, _, _, _ = accum.compute_seg_scores_from_counts()

    assert pixel_accuracy == pytest.approx(4 / 7 * 100)


def test_mean_iou_matches_confusion_matrix():
    accum = _accumulator()

    _, ious, _, _, mean_iou, frequency_weighted_iou = accum.compute_seg_scores_from_counts()

    np.testing.assert_allclose(ious, np.array([1 / 3, 1 / 3, 2 / 4]) * 100)
    assert mean_iou == pytest.approx(((1 / 3) + (1 / 3) + (2 / 4)) / 3 * 100)
    assert frequency_weighted_iou == pytest.approx(
        ((1 / 3) * (2 / 7) + (1 / 3) * (2 / 7) + (2 / 4) * (3 / 7)) * 100
    )
