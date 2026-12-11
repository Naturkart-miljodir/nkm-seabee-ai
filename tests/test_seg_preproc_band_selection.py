"""Integration tests for model-band-order selection in segmentation preprocessing.

Runs pre_process_annotation end-to-end on synthetic rasters and GeoPackages.
Each raster band is written with a constant value equal to its 1-based file
position, so band identity is assertable in the output memmaps.
"""

from pathlib import Path
import zipfile

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import box
from yacs.config import CfgNode as CN

from nrseabee.seg_defaults import get_cfg_defaults
from nrseabee.seg_pre_processing import pre_process_annotation, pre_process_no_annotation
from nrseabee.utils.util_io import model_id_for_metric


NIR_RE_RGB = ["NIR_BROAD", "RED_EDGE_1", "RED", "GREEN", "BLUE"]
SEVEN_BANDS = [
    "COASTAL_AEROSOL",
    "BLUE",
    "GREEN",
    "RED",
    "RED_EDGE_1",
    "RED_EDGE_2",
    "NIR_BROAD",
]

CRS = "EPSG:32633"
NODATA = -9999.0
IMG_SIZE = 8  # raster covers (0, 0)-(8, 8) at 1 m resolution
SUBAREA_BOUNDS = (2.0, 2.0, 6.0, 6.0)  # 4x4 pixels
SUBAREA_SIZE = 4


def _write_image(*, path: Path, band_values: list[float]) -> None:
    profile = {
        "driver": "GTiff",
        "height": IMG_SIZE,
        "width": IMG_SIZE,
        "count": len(band_values),
        "dtype": rasterio.float32,
        "crs": CRS,
        "transform": from_origin(0, IMG_SIZE, 1, 1),
        "nodata": NODATA,
    }
    data = np.stack(
        [
            np.full((IMG_SIZE, IMG_SIZE), band_value, dtype=np.float32)
            for band_value in band_values
        ]
    )
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(data)


def _write_gpkg(*, path: Path, dataset_name: str) -> None:
    geometry = box(*SUBAREA_BOUNDS)
    subareas = gpd.GeoDataFrame(
        {"subarea_id": [1]}, geometry=[geometry], crs=CRS
    )
    subareas.to_file(path, layer=f"{dataset_name}_subareas", driver="GPKG")

    annotations = gpd.GeoDataFrame(
        {
            "lev1_name": ["ALGAE"],
            "lev2_name": ["BROWN"],
            "lev3_name": ["SUGAR_KELP"],
            "lev1_code": [10],
            "lev2_code": [1010],
            "lev3_code": [101010],
        },
        geometry=[geometry],
        crs=CRS,
    )
    annotations.to_file(
        path, layer=f"{dataset_name}_annotation_v1", driver="GPKG"
    )


def _make_dataset_block(
    *,
    root: Path, dataset_name: str, band_order: list[str], band_values: list[float]
) -> CN:
    root.mkdir(parents=True, exist_ok=True)
    _write_image(path=root / "image.tif", band_values=band_values)
    _write_gpkg(path=root / "annotations.gpkg", dataset_name=dataset_name)

    block = CN(new_allowed=True)
    block.root = str(root)
    block.band_order = list(band_order)
    block.annotations = "annotations.gpkg"
    block.test_areas = []
    block.val_areas = []
    block.images = CN(new_allowed=True)
    block.images.image_1 = CN(new_allowed=True)
    block.images.image_1.image_path = "image.tif"
    return block


def _make_idict(*, dataset_blocks: dict[str, CN]) -> CN:
    idict = CN(new_allowed=True)
    idict.mode = "train"
    idict.task = "segmentation"
    idict.model = CN(new_allowed=True)
    idict.model.classifier_type = "flat"
    idict.dataset = CN(new_allowed=True)
    idict.dataset.area_attr = "subareas"
    idict.dataset.annotation_version = "v1"
    idict.dataset.class_attr = "lev1_name"
    idict.dataset.code_attr = "lev1_code"
    idict.dataset.datasets = CN(new_allowed=True)
    for dataset_name, block in dataset_blocks.items():
        idict.dataset.datasets[dataset_name] = block
    return idict


def _make_cfg(*, tmp_path: Path, model_band_order: list[str]) -> CN:
    cfg = get_cfg_defaults()
    cfg.DPATH_WORK = str(tmp_path / "work")
    cfg.MODEL.BAND_ORDER = list(model_band_order)
    return cfg


def _read_output_memmap(*, odict: CN, subarea: str) -> np.ndarray:
    mmap_path = odict.dataset.images[subarea].mmap_path
    n_bands = int(odict.dataset.n_bands)
    return np.array(
        np.memmap(
            mmap_path,
            dtype=np.float32,
            mode="r",
            shape=(n_bands, SUBAREA_SIZE, SUBAREA_SIZE),
        )
    )


def _write_model_meta(*, path: Path, band_order: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = CN(new_allowed=True)
    meta.band_order = list(band_order)
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("meta.yml", meta.dump())


def test_preproc_selects_model_bands_from_7_and_5_band_datasets(tmp_path):
    dataset_blocks = {
        "karlsoy": _make_dataset_block(
            root=tmp_path / "karlsoy",
            dataset_name="karlsoy",
            band_order=SEVEN_BANDS,
            band_values=[1, 2, 3, 4, 5, 6, 7],
        ),
        "runde": _make_dataset_block(
            root=tmp_path / "runde",
            dataset_name="runde",
            band_order=NIR_RE_RGB,
            band_values=[1, 2, 3, 4, 5],
        ),
    }
    idict = _make_idict(dataset_blocks=dataset_blocks)
    cfg = _make_cfg(tmp_path=tmp_path, model_band_order=NIR_RE_RGB)

    odict = pre_process_annotation(idict=idict, cfg=cfg)

    assert int(odict.dataset.n_bands) == len(NIR_RE_RGB)
    assert list(odict.dataset.band_order) == NIR_RE_RGB

    # karlsoy is 7-band in SEVEN_BANDS order; model band order NIR_RE_RGB picks
    # the file positions of NIR_BROAD, RED_EDGE_1, RED, GREEN, BLUE = 7, 5, 4, 3, 2
    karlsoy_img = _read_output_memmap(
        odict=odict,
        subarea="karlsoy_area_1",
    )
    assert karlsoy_img[:, 0, 0].tolist() == [7, 5, 4, 3, 2]

    # runde is already in model band order, so bands pass through unchanged
    runde_img = _read_output_memmap(
        odict=odict,
        subarea="runde_area_1",
    )
    assert runde_img[:, 0, 0].tolist() == [1, 2, 3, 4, 5]


def test_preproc_model_band_order_equal_to_source_writes_native_memmaps(tmp_path):
    runde_band_values = [1, 2, 3, 4, 5]
    vega_band_values = [10, 20, 30, 40, 50]
    dataset_blocks = {
        "runde": _make_dataset_block(
            root=tmp_path / "runde",
            dataset_name="runde",
            band_order=NIR_RE_RGB,
            band_values=runde_band_values,
        ),
        "vega": _make_dataset_block(
            root=tmp_path / "vega",
            dataset_name="vega",
            band_order=NIR_RE_RGB,
            band_values=vega_band_values,
        ),
    }
    idict = _make_idict(dataset_blocks=dataset_blocks)
    cfg = _make_cfg(tmp_path=tmp_path, model_band_order=NIR_RE_RGB)

    odict = pre_process_annotation(idict=idict, cfg=cfg)

    assert list(odict.dataset.band_order) == NIR_RE_RGB

    # identity path: memmaps are byte-identical to the native-order subarea
    # extraction that pre-band-selection preprocessing wrote
    for subarea, band_values in [
        ("runde_area_1", runde_band_values),
        ("vega_area_1", vega_band_values),
    ]:
        expected = np.stack(
            [
                np.full((SUBAREA_SIZE, SUBAREA_SIZE), band_value, dtype=np.float32)
                for band_value in band_values
            ]
        )
        mmap_path = Path(odict.dataset.images[subarea].mmap_path)
        assert mmap_path.read_bytes() == expected.tobytes()


def test_no_annotation_preproc_uses_image_level_production_band_order(tmp_path):
    root = tmp_path / "raw"
    root.mkdir()
    _write_image(path=root / "seven_band.tif", band_values=[1, 2, 3, 4, 5, 6, 7])
    _write_image(path=root / "five_band.tif", band_values=[10, 20, 30, 40, 50])

    cfg = _make_cfg(tmp_path=tmp_path, model_band_order=NIR_RE_RGB)
    cfg.DPATH_MODELS = str(tmp_path / "models")

    model_id = "test_model"
    _write_model_meta(
        path=Path(cfg.DPATH_MODELS)
        / f"{model_id_for_metric(model_id, cfg.TEST.MODEL_SELECTION_METRIC)}.zip",
        band_order=NIR_RE_RGB,
    )

    idict = CN(new_allowed=True)
    idict.mode = "production"
    idict.task = "segmentation"
    idict.model = CN(new_allowed=True)
    idict.model.id = model_id
    idict.dataset = CN(new_allowed=True)
    idict.dataset.root = str(root)
    idict.dataset.nodata = NODATA
    idict.dataset.images = CN(new_allowed=True)
    idict.dataset.images.image_1 = CN(new_allowed=True)
    idict.dataset.images.image_1.image_path = "seven_band.tif"
    idict.dataset.images.image_1.band_order = list(SEVEN_BANDS)
    idict.dataset.images.image_2 = CN(new_allowed=True)
    idict.dataset.images.image_2.image_path = "five_band.tif"
    idict.dataset.images.image_2.band_order = list(NIR_RE_RGB)

    odict = pre_process_no_annotation(idict=idict, cfg=cfg)

    assert "band_order" not in odict.dataset
    assert list(odict.dataset.images.image_1.band_order) == NIR_RE_RGB
    assert list(odict.dataset.images.image_2.band_order) == NIR_RE_RGB

    with rasterio.open(odict.dataset.images.image_1.image_path) as src:
        assert src.count == len(NIR_RE_RGB)
        assert src.read()[:, 0, 0].tolist() == [7, 5, 4, 3, 2]

    with rasterio.open(odict.dataset.images.image_2.image_path) as src:
        assert src.count == len(NIR_RE_RGB)
        assert src.read()[:, 0, 0].tolist() == [10, 20, 30, 40, 50]
