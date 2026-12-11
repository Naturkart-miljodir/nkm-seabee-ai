import math

import pytest
import torch

from nrseabee.utils.util_metrics import AurocAccumulator


def _as_segmentation_probs(probs_flat: torch.Tensor, *, batch_size: int = 1) -> torch.Tensor:
    n_pixels, n_classes = probs_flat.shape
    assert n_pixels % batch_size == 0
    return probs_flat.reshape(batch_size, n_pixels // batch_size, 1, n_classes).permute(0, 3, 1, 2)


def test_perfect_separation_returns_one():
    targets_flat = torch.tensor([0, 1, 2, 0, 1, 2])
    probs = _as_segmentation_probs(torch.eye(3)[targets_flat])
    targets = targets_flat.reshape(1, -1, 1)

    accum = AurocAccumulator(n_classes=3, ignore_index=255, n_thresholds=256)
    accum.update(probs, targets)

    assert accum.compute() == pytest.approx(1.0)


def test_random_probs_near_half():
    torch.manual_seed(123)
    n_classes = 3
    n_pixels = 3000
    targets_flat = torch.arange(n_pixels) % n_classes
    probs_flat = torch.rand(n_pixels, n_classes)
    probs_flat = probs_flat / probs_flat.sum(dim=1, keepdim=True)

    accum = AurocAccumulator(n_classes=n_classes, ignore_index=255, n_thresholds=256)
    accum.update(_as_segmentation_probs(probs_flat), targets_flat.reshape(1, -1, 1))

    assert 0.45 <= accum.compute() <= 0.55


def test_inverted_probs_returns_zero():
    targets_flat = torch.tensor([0, 1, 0, 1, 0, 1])
    probs_flat = torch.eye(2)[1 - targets_flat]

    accum = AurocAccumulator(n_classes=2, ignore_index=255, n_thresholds=256)
    accum.update(_as_segmentation_probs(probs_flat), targets_flat.reshape(1, -1, 1))

    assert accum.compute() == pytest.approx(0.0)


def test_ignore_index_excluded():
    probs_flat = torch.tensor(
        [
            [0.9, 0.1, 0.0],
            [0.2, 0.7, 0.1],
            [0.1, 0.1, 0.8],
            [0.6, 0.3, 0.1],
            [0.2, 0.6, 0.2],
            [0.1, 0.3, 0.6],
        ],
        dtype=torch.float32,
    )
    targets_flat = torch.tensor([0, 1, 255, 0, 255, 2])
    valid = targets_flat != 255

    with_ignore = AurocAccumulator(n_classes=3, ignore_index=255, n_thresholds=256)
    with_ignore.update(_as_segmentation_probs(probs_flat), targets_flat.reshape(1, -1, 1))

    prefiltered = AurocAccumulator(n_classes=3, ignore_index=255, n_thresholds=256)
    prefiltered.update(
        _as_segmentation_probs(probs_flat[valid]),
        targets_flat[valid].reshape(1, -1, 1),
    )

    assert torch.equal(with_ignore.target_counts, prefiltered.target_counts)
    assert with_ignore.total_valid == prefiltered.total_valid
    assert with_ignore.compute() == pytest.approx(prefiltered.compute())


def test_empty_after_ignore_returns_nan():
    probs = torch.full((1, 3, 2, 2), 1.0 / 3.0)
    targets = torch.full((1, 2, 2), 255)

    accum = AurocAccumulator(n_classes=3, ignore_index=255, n_thresholds=256)
    accum.update(probs, targets)

    assert math.isnan(accum.compute())


def test_absent_class_does_not_drag_mean():
    probs_flat = torch.tensor(
        [
            [0.95, 0.04, 0.01],
            [0.90, 0.08, 0.02],
            [0.10, 0.85, 0.05],
            [0.05, 0.90, 0.05],
        ],
        dtype=torch.float32,
    )
    targets = torch.tensor([[[0, 0], [1, 1]]])

    accum = AurocAccumulator(n_classes=3, ignore_index=255, n_thresholds=256)
    accum.update(_as_segmentation_probs(probs_flat), targets)

    assert accum.target_counts.tolist() == [2, 2, 0]
    assert accum.compute() == pytest.approx(1.0)


def test_multi_batch_update_equals_single_batch():
    torch.manual_seed(321)
    n_classes = 3
    probs = torch.rand(4, n_classes, 3, 2)
    probs = probs / probs.sum(dim=1, keepdim=True)
    targets = torch.randint(0, n_classes, (4, 3, 2))

    single = AurocAccumulator(n_classes=n_classes, ignore_index=255, n_thresholds=256)
    single.update(probs, targets)

    streamed = AurocAccumulator(n_classes=n_classes, ignore_index=255, n_thresholds=256)
    streamed.update(probs[:2], targets[:2])
    streamed.update(probs[2:], targets[2:])

    assert torch.equal(streamed.target_counts, single.target_counts)
    assert streamed.total_valid == single.total_valid
    assert streamed.compute() == pytest.approx(single.compute())


def test_update_temporarily_disables_deterministic_algorithms(monkeypatch):
    probs_flat = torch.tensor(
        [
            [0.9, 0.1],
            [0.8, 0.2],
            [0.2, 0.8],
            [0.1, 0.9],
        ],
        dtype=torch.float32,
    )
    targets = torch.tensor([[[0, 0], [1, 1]]])
    accum = AurocAccumulator(n_classes=2, ignore_index=255, n_thresholds=256)
    original_update = accum.metric.update

    def checked_update(probs, targets):
        assert not torch.are_deterministic_algorithms_enabled()
        return original_update(probs, targets)

    monkeypatch.setattr(accum.metric, "update", checked_update)
    was_enabled = torch.are_deterministic_algorithms_enabled()
    was_warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)

        accum.update(_as_segmentation_probs(probs_flat), targets)

        assert torch.are_deterministic_algorithms_enabled()
        assert torch.is_deterministic_algorithms_warn_only_enabled()
    finally:
        torch.use_deterministic_algorithms(was_enabled, warn_only=was_warn_only)

    assert accum.compute() == pytest.approx(1.0)
