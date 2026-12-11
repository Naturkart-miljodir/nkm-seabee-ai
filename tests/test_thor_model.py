import importlib.util

import pytest
import torch

# find_spec does not import THOR, so model_thor still sets USE_FLEX_ATTENTION first.
if importlib.util.find_spec("thor_terratorch_ext") is None:
    pytest.skip("needs the 'thor' extra", allow_module_level=True)

from nrseabee.model.model_thor import THOR  # noqa: E402
from nrseabee.seg_defaults import get_cfg_defaults


def _thor_kwargs(decoder):
    thor_cfg = get_cfg_defaults().MODEL.THOR
    return {
        "decoder": decoder,
        "backbone": thor_cfg.BACKBONE,
        "bands": list(thor_cfg.BANDS),
        "ground_cover": thor_cfg.GROUND_COVER,
        "patch_size": thor_cfg.PATCH_SIZE,
        "merge_method": thor_cfg.MERGE_METHOD,
        "out_indices": list(thor_cfg.OUT_INDICES),
        "backbone_pretrained": False,
    }


@pytest.fixture(scope="module")
def thor_mlp():
    return THOR(n_classes=3, **_thor_kwargs(decoder="MLPDecoder"))


def test_thor_builds_and_freezes_encoder(thor_mlp):
    assert not any(p.requires_grad for p in thor_mlp.encoder.parameters())
    assert any(p.requires_grad for p in thor_mlp.decoder.parameters())


def test_thor_mlp_forward_shape(thor_mlp):
    y = thor_mlp(torch.randn(1, 5, 256, 256))
    assert y.shape == (1, 3, 256, 256)


def test_thor_mlp_non_square_input(thor_mlp):
    y = thor_mlp(torch.randn(1, 5, 200, 248))
    assert y.shape == (1, 3, 200, 248)


@pytest.fixture(scope="module")
def thor_fcn():
    # TerraTorch's built-in FCNDecoder, selected by name (no re-implementation).
    return THOR(n_classes=3, **_thor_kwargs(decoder="FCNDecoder"))


def test_thor_fcn_forward_shape(thor_fcn):
    y = thor_fcn(torch.randn(1, 5, 256, 256))
    assert y.shape == (1, 3, 256, 256)


def test_thor_fcn_non_square_input(thor_fcn):
    # FCNDecoder upsamples via ConvTranspose2d (16x), unlike MLP's 1x1 convs;
    # non-square sizes are where transpose-conv arithmetic is most likely to
    # drift before the final interpolate, so guard it explicitly.
    y = thor_fcn(torch.randn(1, 5, 200, 248))
    assert y.shape == (1, 3, 200, 248)


def test_thor_rejects_unknown_decoder():
    # Bad name must fail fast with a clear error, not a bare KeyError from deep
    # inside the factory after the encoder has already loaded.
    with pytest.raises(ValueError, match="not registered"):
        THOR(n_classes=3, **_thor_kwargs(decoder="NotADecoder"))


@pytest.fixture(scope="module")
def thor_unet():
    kwargs = _thor_kwargs(decoder="UNetDecoder")
    kwargs["out_indices"] = [2, 5, 8, 11]
    kwargs["necks"] = ["LearnedInterpolateToPyramidal"]
    kwargs["decoder_channels"] = [128, 64, 32, 16]
    return THOR(n_classes=3, **kwargs)


def test_thor_unet_forward_shape(thor_unet):
    y = thor_unet(torch.randn(1, 5, 256, 256))
    assert y.shape == (1, 3, 256, 256)


def test_thor_unet_trains_necks_and_decoder(thor_unet):
    assert not any(p.requires_grad for p in thor_unet.encoder.parameters())
    assert any(p.requires_grad for p in thor_unet.decoder.parameters())


def test_flex_attention_enabled_before_thor_import():
    # THOR reads FlexAttention settings at import time.
    import thor.models.patch_timm as patch_timm

    assert patch_timm.USE_FLEX_ATTENTION, (
        "THOR was imported before USE_FLEX_ATTENTION was set — check the import "
        "order at the top of nrseabee/model/model_thor.py"
    )


def test_thor_encoder_stays_in_eval_mode(thor_unet):
    thor_unet.train()
    assert not thor_unet.encoder.training
    neck_params = [p for p in thor_unet.model.neck.parameters()]
    assert neck_params and all(p.requires_grad for p in neck_params)


def test_thor_rejects_unknown_neck():
    kwargs = _thor_kwargs(decoder="UNetDecoder")
    kwargs["necks"] = ["NotANeck"]
    with pytest.raises(ValueError, match="not registered"):
        THOR(n_classes=3, **kwargs)
