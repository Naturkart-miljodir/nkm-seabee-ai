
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
    """Save model in a zip archive

    Save model parameters along with a meta dict and config

    Parameters
    ----------
    path : Union[str, Path]
        Path to save file
    state_dict : dict
        state_dict from torch
    meta : Union[CN, dict]
        meta dict with arbitrary meta information
    cfg : CN
        Config used while training the model
    """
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
    map_location=None,
) -> (dict, dict, CN):
    """Load model from zip archive

    See `save_model` for more details about return values

    Parameters
    ----------
    path : Union[str, Path]
        Path to file
    map_location: device
        Load to specific device, default None

    Returns
    -------
        Tuple with state_dict (from torch), meta dict and config

    """
    with zipfile.ZipFile(path) as zf:
        buffer = io.BytesIO(zf.read("state_dict.pth"))
        state_dict = torch.load(buffer, map_location=map_location)
        meta = CN.load_cfg(
            zf.read("meta.yml").decode("utf8")
        )
        cfg = CN.load_cfg(
            zf.read("cfg.yml").decode("utf8")
        )
        return state_dict, meta, cfg


def export_model(
    model_path: Union[str, Path],
    model_id: str,
    cfg: CN
):
    """Export model to model database

    Parameters
    ----------
    model_path : Union[str, Path]
        Path to the model zip file (from `save_model`)
    model_id : str
        Id of the model
    cfg : CN
        Config
    """
    dpath_export = Path(cfg.DPATH_MODELS) / f"{model_id}.zip"
    dpath_export.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(model_path, dpath_export)


def import_model(
    model_id: str,
    cfg: CN,
    pretrained: bool = False
) -> Path:
    """Import model from model database

    Parameters
    ----------
    model_id : str
        Unique Id of model to import
    cfg : CN
        Config Node
    pretrained : bool
        Import a pretrained model or regular

    Returns
    -------
        Path to imported model
    """
    if pretrained:
        fpath_model = Path(cfg.DPATH_PRETRAINED) / f"{model_id}.zip"
    else:
        fpath_model = Path(cfg.DPATH_MODELS) / f"{model_id}.zip"
    assert fpath_model.exists(), "Model '{model_id}' does not exist"
    return fpath_model
