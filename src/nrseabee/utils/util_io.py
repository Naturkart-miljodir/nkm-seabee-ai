
from datetime import datetime
import io
import os
import csv
from pathlib import Path
import shutil
from typing import Union
from urllib.parse import urlparse
import zipfile

import numpy as np
import rasterio
import torch
from yacs.config import CfgNode as CN


class ModelNotFoundError(FileNotFoundError):
    pass


def read_memmap(mmap_path, shape, dtype):

    img = np.memmap(mmap_path, dtype=dtype, mode='r', shape=shape)
    img = np.squeeze((np.moveaxis(img, 0, -1)))
    return img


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


def read_fpath_txt(fpath_txt):
    with open(fpath_txt) as f:
        flist_img = [line.rstrip() for line in f]
    return flist_img


def save_to_csv(dict_score, fpath, precision=2):
    with open(fpath, 'w') as f:
        w = csv.writer(f)  # w = csv.writer(sys.stderr)
        w.writerow(dict_score.keys())
        w.writerow(map(lambda x: (round(x, precision)), dict_score.values()))
        print(f"saved: {fpath}")


def save_model(
    path: Union[str, Path],
    state_dict: dict,
    meta: Union[CN, dict],
    cfg: CN,
    fpath_train_config: Union[str, Path, None] = None,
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
    fpath_train_config : Union[str, Path, None]
        train_config.yaml to store under its own file name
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
        if fpath_train_config is not None:
            zf.write(fpath_train_config, Path(fpath_train_config).name)

def load_model_meta(
    path: Union[str, Path],
    ) -> dict:

    """Load model from zip archive

    See `save_model` for more details about return values

    Parameters
    ----------
    path : Union[str, Path]
        Path to file

    Returns
    -------
        meta dict
    """

    with zipfile.ZipFile(path) as zf:
        meta = CN.load_cfg(
            zf.read("meta.yml").decode("utf8")
        )
        return meta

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

    if cfg.MINIO.USE:
        try:
            export_to_minio(dpath_export, model_id, cfg)
        except Exception as e:
            print(e)
            print("ERROR: Failed to export model")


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
    if cfg.MINIO.USE:
        try:
            fpath = import_from_minio(model_id, cfg, pretrained)
        except Exception as e:
            print(e)
            print(f"WARNING: Failed to import model '{model_id}' from minio")
        else:
            if fpath is not None and fpath.exists():
                fpath_model = fpath
    if not fpath_model.exists():
        raise ModelNotFoundError(model_id)
    return fpath_model


def get_minio_client(cfg: CN):
    """Create Minio client from config and env

    Parameters
    ----------
    cfg : CN
        Input config

    Returns
    -------
    Minio client
    """
    try:
        from minio import Minio
    except ImportError:
        print("'minio' must be install to use Minio")
        return

    acc_key = os.environ.get("MINIO_ACCESS_KEY")
    sec_key = os.environ.get("MINIO_SECRET_KEY")
    if not acc_key:
        print("MINIO_ACCESS_KEY must be set to access Minio")
        return
    if not sec_key:
        print("MINIO_SECRET_KEY must be set to access Minio")
        return

    url = os.environ.get("MINIO_URL", cfg.MINIO.URL)
    netloc = urlparse(url).netloc

    return Minio(
        netloc,
        access_key=acc_key,
        secret_key=sec_key
    )


def export_to_minio(model_path: Union[Path, str], model_id: str, cfg: CN):
    """Export model to Minio bucket

    Parameters
    ----------
    model_path : Union[Path, str]
        Path to model file
    cfg : CN
        Config with connection settings

    """
    minio_client = get_minio_client(cfg)
    if not minio_client:
        return

    bucket = os.environ.get(
        "MINIO_BUCKET_MODELS", cfg.MINIO.BUCKET_MODELS
    )
    if not minio_client.bucket_exists(bucket):
        minio_client.make_bucket(bucket)

    minio_client.fput_object(
        bucket,
        f"{model_id}.zip",
        str(model_path)
    )


def import_from_minio(
    model_id: str,
    cfg: CN,
    pretrained: bool = False
) -> Path:
    """Download model file from minio

    Parameters
    ----------
    model_id : str
        Id of model to download
    cfg : CN
        Config with connection settings


    Returns
    -------
    `Path` to model

    """
    minio_client = get_minio_client(cfg)
    if not minio_client:
        return

    from minio import S3Error

    fname_model = f"{model_id}.zip"

    if pretrained:
        bucket = os.environ.get(
            "MINIO_BUCKET_PRETRAINED", cfg.MINIO.BUCKET_PRETRAINED
        )
        fpath_model = Path(cfg.DPATH_PRETRAINED) / fname_model
    else:
        bucket = os.environ.get(
            "MINIO_BUCKET_MODELS", cfg.MINIO.BUCKET_MODELS
        )
        fpath_model = Path(cfg.DPATH_MODELS) / fname_model

    fpath_model.parent.mkdir(parents=True, exist_ok=True)
    try:
        minio_client.fget_object(
            bucket,
            fname_model,
            str(fpath_model)
        )
    except S3Error as s3e:
        if s3e.code == "NoSuchKey":
            raise ModelNotFoundError(model_id)
        raise

    return fpath_model


def model_id_for_metric(model_id: str, metric: str) -> str:
    """Build the exported model ID for a metric-specific checkpoint."""
    return f"{model_id}_best_{metric}"


def resolve_model_path(model_inputs: CN, metric: str, cfg: CN) -> Path:
    """Use `model.path` if set, else import the `model.id` checkpoint for `metric`."""
    model_path = model_inputs.get("path")
    if model_path:
        model_path = Path(model_path)
        if not model_path.exists():
            raise ModelNotFoundError(str(model_path))
        return model_path
    return import_model(model_id_for_metric(model_inputs.id, metric), cfg)


def model_exists(model_id: str, cfg: CN) -> bool:
    """Check if a model  with `model_id` exists

    Parameters
    ----------
    model_id : str
        The model id
    cfg : CN
        Config object


    Returns
    -------
    `bool` wether model exists or not

    """
    try:
        import_model(model_id, cfg)
    except ModelNotFoundError:
        print(f"Model {model_id} does not exist")
        return False
    print(f"Model {model_id} exists")
    return True
