import numpy as np
import pytest
import torch

from nrseabee.utils.util_metrics import OodScoreAccumulator


def _reference_mean_std(ood_scores, targets, n_classes):
    scores_np = ood_scores.numpy()
    targets_np = targets.numpy()
    mean = np.zeros(n_classes, dtype=np.float32)
    std = np.zeros(n_classes, dtype=np.float32)
    has_scores = np.zeros(n_classes, dtype=bool)

    for cl in range(n_classes):
        vals = scores_np[:, cl, :, :][targets_np == cl]
        if vals.size:
            has_scores[cl] = True
            mean[cl] = vals.mean()
            std[cl] = vals.std()

    return mean, std, has_scores


def test_mean_std_match_numpy_reference():
    ood_scores = torch.tensor(
        [
            [
                [[0.10, 0.20], [0.30, 0.40]],
                [[0.50, 0.60], [0.70, 0.80]],
                [[0.90, 0.10], [0.20, 0.30]],
            ]
        ],
        dtype=torch.float32,
    )
    targets = torch.tensor([[[0, 1], [2, 255]]])

    accum = OodScoreAccumulator(
        n_classes_all=3,
        level=np.zeros(3, dtype=np.uint16),
        class_map=None,
        ignore_index=255,
    )
    accum.update(ood_scores, targets)

    mean, std, has_scores = accum.compute_mean_std()
    expected_mean, expected_std, expected_has_scores = _reference_mean_std(ood_scores, targets, 3)

    np.testing.assert_allclose(mean, expected_mean, atol=1e-6)
    np.testing.assert_allclose(std, expected_std, atol=1e-6)
    np.testing.assert_array_equal(has_scores, expected_has_scores)


def test_absent_class_marked_has_scores_false():
    ood_scores = torch.rand(1, 3, 2, 2)
    targets = torch.tensor([[[0, 1], [1, 0]]])

    accum = OodScoreAccumulator(
        n_classes_all=3,
        level=np.zeros(3, dtype=np.uint16),
        class_map=None,
        ignore_index=255,
    )
    accum.update(ood_scores, targets)

    mean, std, has_scores = accum.compute_mean_std()

    assert has_scores.tolist() == [True, True, False]
    assert mean[2] == pytest.approx(0.0)
    assert std[2] == pytest.approx(0.0)


def test_single_pixel_per_class_yields_zero_std():
    ood_scores = torch.tensor(
        [
            [
                [[0.1, 0.2]],
                [[0.3, 0.4]],
            ]
        ],
        dtype=torch.float32,
    )
    targets = torch.tensor([[[0, 1]]])

    accum = OodScoreAccumulator(
        n_classes_all=2,
        level=np.zeros(2, dtype=np.uint16),
        class_map=None,
        ignore_index=255,
    )
    accum.update(ood_scores, targets)

    _, std, has_scores = accum.compute_mean_std()

    assert has_scores.tolist() == [True, True]
    np.testing.assert_allclose(std, np.zeros(2), atol=1e-6)


def test_flat_vs_hierarchical_class_map():
    flat_scores = torch.tensor(
        [
            [
                [[0.2, 0.8]],
                [[0.7, 0.1]],
            ]
        ],
        dtype=torch.float32,
    )
    flat_targets = torch.tensor([[[0, 1]]])
    flat = OodScoreAccumulator(
        n_classes_all=2,
        level=np.zeros(2, dtype=np.uint16),
        class_map=None,
        ignore_index=255,
    )
    flat.update(flat_scores, flat_targets)
    flat_mean, _, flat_has_scores = flat.compute_mean_std()

    np.testing.assert_allclose(flat_mean, np.array([0.2, 0.1], dtype=np.float32), atol=1e-6)
    np.testing.assert_array_equal(flat_has_scores, np.array([True, True]))

    hierarchical_scores = torch.tensor(
        [
            [
                [[0.10, 0.20]],
                [[0.30, 0.40]],
                [[0.50, 0.60]],
                [[0.70, 0.80]],
            ]
        ],
        dtype=torch.float32,
    )
    hierarchical_targets = torch.tensor([[[2, 3]]])
    class_map = torch.tensor(
        [
            [0, 1, 0, 1],
            [255, 255, 2, 3],
            [255, 255, 255, 255],
        ],
        dtype=torch.int16,
    )
    level = np.array([0, 0, 1, 1], dtype=np.uint16)
    hierarchical = OodScoreAccumulator(
        n_classes_all=4,
        level=level,
        class_map=class_map,
        ignore_index=255,
    )
    hierarchical.update(hierarchical_scores, hierarchical_targets)
    mean, _, has_scores = hierarchical.compute_mean_std()

    np.testing.assert_allclose(
        mean,
        np.array([0.10, 0.40, 0.50, 0.80], dtype=np.float32),
        atol=1e-6,
    )
    np.testing.assert_array_equal(has_scores, np.array([True, True, True, True]))


def test_streaming_equivalence():
    torch.manual_seed(456)
    n_classes = 3
    scores = torch.rand(5, n_classes, 2, 2)
    targets = torch.randint(0, n_classes, (5, 2, 2))

    single = OodScoreAccumulator(
        n_classes_all=n_classes,
        level=np.zeros(n_classes, dtype=np.uint16),
        class_map=None,
        ignore_index=255,
    )
    single.update(scores, targets)

    streamed = OodScoreAccumulator(
        n_classes_all=n_classes,
        level=np.zeros(n_classes, dtype=np.uint16),
        class_map=None,
        ignore_index=255,
    )
    for idx in range(scores.shape[0]):
        streamed.update(scores[idx : idx + 1], targets[idx : idx + 1])

    single_mean, single_std, single_has_scores = single.compute_mean_std()
    streamed_mean, streamed_std, streamed_has_scores = streamed.compute_mean_std()

    np.testing.assert_allclose(streamed_mean, single_mean, atol=1e-6)
    np.testing.assert_allclose(streamed_std, single_std, atol=1e-6)
    np.testing.assert_array_equal(streamed_has_scores, single_has_scores)
