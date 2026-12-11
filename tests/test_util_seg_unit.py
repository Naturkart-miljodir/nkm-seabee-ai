import sys
import types

import pytest
import torch

from nrseabee.seg_defaults import get_cfg_defaults
from nrseabee.utils.util_seg import load_seg_model, random_seed


def test_random_seed_false_disables_global_deterministic_algorithms():
    was_enabled = torch.are_deterministic_algorithms_enabled()
    was_warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)

        random_seed(42, deterministic=False)

        assert not torch.are_deterministic_algorithms_enabled()
    finally:
        torch.use_deterministic_algorithms(was_enabled, warn_only=was_warn_only)


def _thor_model_cfg(load_checkpoint="none"):
    cfg = get_cfg_defaults()
    cfg.defrost()
    cfg.MODEL.NAME = "thor"
    cfg.MODEL.BACKBONE = "thor"
    cfg.MODEL.LOAD_CHECKPOINT = load_checkpoint
    return cfg.MODEL


@pytest.mark.parametrize(
    ("load_checkpoint", "backbone_pretrained"),
    [("none", False), ("thor", True)],
)
def test_load_seg_model_thor_reads_thor_subnode(
    monkeypatch, load_checkpoint, backbone_pretrained
):
    class FakeTHOR:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    fake_module = types.ModuleType("nrseabee.model.model_thor")
    fake_module.THOR = FakeTHOR
    monkeypatch.setitem(sys.modules, "nrseabee.model.model_thor", fake_module)

    model_cfg = _thor_model_cfg(load_checkpoint)
    model_cfg.THOR.DECODER = "FCNDecoder"
    model_cfg.THOR.BACKBONE = "thor_v1_base"
    model_cfg.THOR.GROUND_COVER = 1440
    model_cfg.THOR.PATCH_SIZE = 8
    model_cfg.THOR.MERGE_METHOD = "concat"
    model_cfg.THOR.OUT_INDICES = [-2, -1]

    model = load_seg_model(in_channels=5, n_classes=7, model_cfg=model_cfg)

    assert model.kwargs == {
        "n_classes": 7,
        "backbone_pretrained": backbone_pretrained,
        "decoder": "FCNDecoder",
        "backbone": "thor_v1_base",
        "bands": ["NIR_BROAD", "RED_EDGE_1", "RED", "GREEN", "BLUE"],
        "ground_cover": 1440,
        "patch_size": 8,
        "merge_method": "concat",
        "out_indices": [-2, -1],
        "decoder_channels": [],
        "necks": [],
    }


def test_load_seg_model_thor_rejects_imagenet_checkpoint():
    model_cfg = _thor_model_cfg("imagenet")

    with pytest.raises(ValueError, match="supports MODEL.LOAD_CHECKPOINT='thor'"):
        load_seg_model(in_channels=5, n_classes=7, model_cfg=model_cfg)


def test_load_seg_model_thor_requires_honest_flat_backbone():
    model_cfg = _thor_model_cfg()
    model_cfg.BACKBONE = "resnet50"

    with pytest.raises(AssertionError, match='MODEL.BACKBONE="thor"'):
        load_seg_model(in_channels=5, n_classes=7, model_cfg=model_cfg)
