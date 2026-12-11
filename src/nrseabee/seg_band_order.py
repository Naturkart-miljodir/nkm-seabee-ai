import warnings

from rasterio.enums import ColorInterp

from nrseabee.seg_constants import (
    LOAD_CHECKPOINT_BAND_ORDERS,
    SEABEE_LEGACY_CHECKPOINT_BAND_ORDERS,
)


def reorder_to_model_band_order(*, img, dataset_band_order, model_band_order):
    """Select/reorder a channel-first image to the model band order."""
    dataset_order = list(dataset_band_order)
    model_order = list(model_band_order)
    if dataset_order == model_order:
        return img
    return img[[dataset_order.index(name) for name in model_order]]


def read_declared_bands(src, dataset_band_order):
    """Read the leading bands that the declared band_order describes.

    Extra trailing bands are dropped only when they are alpha or undefined, so
    a data band is never discarded silently.
    """
    declared_count = len(dataset_band_order)
    if src.count == declared_count:
        return src.read()
    extra_interpretations = src.colorinterp[declared_count:]
    allowed = (ColorInterp.alpha, ColorInterp.undefined)
    if src.count < declared_count or any(
            interpretation not in allowed for interpretation in extra_interpretations):
        raise ValueError(
            f"{src.name} has {src.count} bands "
            f"({[interpretation.name for interpretation in src.colorinterp]}) but "
            f"band_order declares {declared_count}: {list(dataset_band_order)}. Only "
            "trailing alpha or undefined bands can be ignored.")
    return src.read(indexes=list(range(1, declared_count + 1)))


def get_training_band_order(datasetinfo):
    """Read and validate the model-consumed band order from training metadata."""
    n_bands = int(datasetinfo.n_bands)
    if "band_order" not in datasetinfo:
        raise ValueError(
            "dataset.band_order is missing from the training input. This is "
            "usually stale preproc/EDA output; re-run nrseabee_seg_preproc and "
            "nrseabee_seg_EDA with a train config that declares the source "
            "band_order."
        )

    band_order = list(datasetinfo.band_order)
    if len(band_order) != n_bands:
        raise ValueError(
            f"dataset.band_order has {len(band_order)} entries but dataset.n_bands is "
            f"{n_bands}. Re-run preprocessing with a matching MODEL.BAND_ORDER "
            "or fix stale dataset metadata."
        )
    return band_order


def validate_checkpoint_band_order_compatibility(cfg, band_order):
    """Validate the selected checkpoint against the model input band order."""
    checkpoint_id = cfg.MODEL.LOAD_CHECKPOINT
    if checkpoint_id not in LOAD_CHECKPOINT_BAND_ORDERS:
        raise ValueError(
            f"Unsupported MODEL.LOAD_CHECKPOINT={checkpoint_id!r}. "
            f"Expected one of {sorted(LOAD_CHECKPOINT_BAND_ORDERS)}."
        )

    expected_band_order = LOAD_CHECKPOINT_BAND_ORDERS[checkpoint_id]
    actual_band_order = tuple(band_order)
    if expected_band_order is not None:
        if actual_band_order != expected_band_order:
            raise ValueError(
                f"MODEL.LOAD_CHECKPOINT={checkpoint_id!r} requires "
                f"band_order={list(expected_band_order)}, got "
                f"{list(actual_band_order)} with "
                f"in_channels={len(actual_band_order)}."
            )

    if checkpoint_id == "imagenet":
        kernel_sources = ["RED", "GREEN", "BLUE"]
        if len(actual_band_order) > len(kernel_sources):
            kernel_sources.extend(
                ["BLUE"] * (len(actual_band_order) - len(kernel_sources))
            )
        kernel_sources = kernel_sources[: len(actual_band_order)]
        warnings.warn(
            "MODEL.LOAD_CHECKPOINT='imagenet' ignores MODEL.BAND_ORDER "
            "semantics when initializing the input layer. "
            f"Configured band_order={list(actual_band_order)}; ImageNet kernels are "
            f"assigned positionally as {kernel_sources}.",
            UserWarning,
            stacklevel=2,
        )


def validate_checkpoint_metadata_band_order(
    *, checkpoint_id, checkpoint_meta, model_band_order
):
    """Validate archive band-order metadata against the model input order."""
    model_band_order = tuple(model_band_order)
    if checkpoint_meta is None or "band_order" not in checkpoint_meta:
        legacy_band_order = SEABEE_LEGACY_CHECKPOINT_BAND_ORDERS.get(checkpoint_id)
        if legacy_band_order is None:
            raise ValueError(
                f"Checkpoint {checkpoint_id!r} does not declare meta.band_order, "
                "and no known legacy band-order contract is available."
            )
        if model_band_order != legacy_band_order:
            raise ValueError(
                f"Checkpoint {checkpoint_id!r} requires legacy band_order="
                f"{list(legacy_band_order)}, but the model input band order is "
                f"{list(model_band_order)}."
            )
        warnings.warn(
            f"Checkpoint {checkpoint_id!r} does not declare meta.band_order; "
            "falling back to its known legacy band-order contract. The "
            "checkpoint archive should be republished with band-order metadata.",
            UserWarning,
            stacklevel=2,
        )
        return

    metadata_band_order = tuple(checkpoint_meta["band_order"])
    if metadata_band_order != model_band_order:
        raise ValueError(
            f"Checkpoint {checkpoint_id!r} declares meta.band_order="
            f"{list(metadata_band_order)}, but the model input band order is "
            f"{list(model_band_order)}."
        )


def validate_training_band_order(cfg, datasetinfo):
    band_order = get_training_band_order(datasetinfo)
    validate_checkpoint_band_order_compatibility(cfg, band_order)
    return band_order
