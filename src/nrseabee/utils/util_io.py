
from datetime import datetime
import io
from pathlib import Path
import shutil
from typing import Union
import zipfile

import numpy as np
import rasterio
import torch
from yacs.config import CfgNode as CN


def read_tiff(
    fpath: Union[str, Path],
    bands: list = None
) -> np.ndarray:
    """Read tif file using rasterio """
    with rasterio.open(fpath) as f:
        if bands is None:
            img = np.squeeze((np.moveaxis(f.read(), 0, -1)))
        else:
            img = np.dstack(([f.read(b) for b in bands]))
    return img


def save_model(
    path: Union[str, Path],
    state_dict: dict,
    meta: Union[CN, dict],
    cfg: CN
):
    if isinstance(meta, dict):
        meta = CN(meta, new_allowed=True)

    meta.timestamp = datetime.now().isoformat()

    buffer = io.BytesIO()
    torch.save(state_dict, buffer)
    buffer.seek(0)
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("state_dict.pth", buffer.read())
        zf.writestr("meta.yml", meta.dump())
        zf.writestr("cfg.yml", cfg.dump())


def load_model(
    path: Union[str, Path],
) -> (dict, CN):
    with zipfile.ZipFile(path) as zf:
        buffer = io.BytesIO(zf.read("state_dict.pth"))
        state_dict = torch.load(buffer)
        meta = CN.load_cfg(
            zf.read("meta.yml").decode("utf8")
        )
        cfg = CN.load_cfg(
            zf.read("cfg.yml").decode("utf8")
        )
        return state_dict, meta, cfg


def export_model(model_path, model_id, cfg):
    dpath_export = Path(cfg.DPATH_MODELS) / f"{model_id}.zip"
    dpath_export.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(model_path, dpath_export)


def import_model(model_id, cfg):
    fpath_model = Path(cfg.DPATH_MODELS) / f"{model_id}.zip"
    assert fpath_model.exists(), "Model '{model_id}' does not exist"
    return fpath_model
