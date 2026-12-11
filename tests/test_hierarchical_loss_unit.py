import math

import pytest
import torch

from nrseabee.loss.yolo_type_loss import YoloMarginalTypeLoss
from nrseabee.seg_defaults import get_cfg_defaults
from nrseabee.utils.util_seg import build_criterion


@pytest.fixture
def hierarchy():
    codes = torch.tensor([10, 20, 1001, 1002, 2001, 100101, 100102, 100201, 200101])
    matrix = torch.tensor([
        [1, 0, 1, 1, 0, 1, 1, 1, 0],
        [0, 1, 0, 0, 1, 0, 0, 0, 1],
        [0, 0, 1, 0, 0, 1, 1, 0, 0],
        [0, 0, 0, 1, 0, 0, 0, 1, 0],
        [0, 0, 0, 0, 1, 0, 0, 0, 1],
        [0, 0, 0, 0, 0, 1, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 1, 0, 0],
        [0, 0, 0, 0, 0, 0, 0, 1, 0],
        [0, 0, 0, 0, 0, 0, 0, 0, 1],
    ])
    return codes, matrix


# Region penalties from target/predicted class proportions: L1=1/8, L2=1/45, L3=3/20.
@pytest.mark.parametrize(
    ("use_l1_region_loss", "use_multi_targ", "expected_levels"),
    [
        (False, False, (-math.log(0.6), -math.log(0.5), -math.log(0.24) / 2)),
        (True, False, (
            -math.log(0.6) + 1 / 8,
            -math.log(0.5) + 1 / 45,
            -math.log(0.24) / 2 + 3 / 20,
        )),
        (False, True, (
            -math.log(0.6 * 0.8 * 0.7 * 0.6) / 4,
            -math.log(0.5 * 0.5 * 0.6) / 3,
            -math.log(0.24) / 2,
        )),
        (True, True, (
            -math.log(0.6 * 0.8 * 0.7 * 0.6) / 4 + 1 / 8,
            -math.log(0.5 * 0.5 * 0.6) / 3 + 1 / 45,
            -math.log(0.24) / 2 + 3 / 20,
        )),
    ],
)
def test_loss_matches_known_probabilities(
    hierarchy, use_l1_region_loss, use_multi_targ, expected_levels
):
    codes, matrix = hierarchy
    criterion = YoloMarginalTypeLoss(
        codes, matrix,
        use_l1_region_loss=use_l1_region_loss,
        use_multi_targ=use_multi_targ,
    )
    probabilities = torch.tensor([
        [0.1, 0.2, 0.3, 0.4],
        [0.2, 0.1, 0.5, 0.2],
        [0.4, 0.1, 0.2, 0.3],
        [0.1, 0.1, 0.2, 0.6],
        [0.25, 0.25, 0.25, 0.25],
    ]).T.reshape(1, 4, 1, 5)
    logits = probabilities.log().detach().requires_grad_()
    # Targets identify codes 10, 1002, 100101, 200101, then an ignored pixel.
    targets = torch.tensor([[[0, 3, 5, 8, 255]]])

    total_loss, level_losses = criterion(logits, targets)

    assert level_losses == pytest.approx(expected_levels, abs=1e-6)
    assert total_loss.item() == pytest.approx(sum(expected_levels), abs=1e-6)
    total_loss.backward()
    assert torch.isfinite(logits.grad).all()
    assert torch.count_nonzero(logits.grad[..., :4]) > 0
    assert torch.count_nonzero(logits.grad[..., 4]) == 0


@pytest.mark.parametrize("loss_name", ["unknown", "yolo", "yolo_distance"])
def test_build_criterion_rejects_unsupported_loss(hierarchy, loss_name):
    codes, matrix = hierarchy
    with pytest.raises(ValueError, match="Unsupported.*loss"):
        build_criterion(loss_name, matrix, codes.tolist(), get_cfg_defaults(), "cpu")


def test_eval_uses_module_evaluation_mode(hierarchy):
    codes, matrix = hierarchy
    criterion = YoloMarginalTypeLoss(codes, matrix)

    assert criterion.training
    assert criterion.eval() is criterion
    assert not criterion.training
