# %% LIB
from pathlib import Path
from typing import Union

import click
import numpy as np
import pandas as pd
import rasterio
from PIL import Image

Image.MAX_IMAGE_PIXELS = 1073741824
from yacs.config import CfgNode as CN

from nrseabee.config import load_config
from nrseabee.run_record import finish_run_record, start_run_record
from nrseabee.utils.util_seg import aggregate_stats, compute_band_stats, plot_stacked_hist


# %% FUNC
def read_tiff_with_rasterio(fpath: Union[str, Path], bands: list = None) -> np.ndarray:
    "bands=None: read all bands"
    with rasterio.open(fpath) as f:
        if bands is None:
            img = np.squeeze((np.moveaxis(f.read(), 0, -1)))
        else:
            img = np.dstack(([f.read(_) for _ in bands]))
    return img


def read_pngGT_as_uint(fpath: Union[str, Path]) -> np.ndarray:
    with Image.open(fpath) as f:
        gt = np.asarray(f, dtype=np.uint8)
    return gt


def read_mmap(fpath: Union[str, Path], shape: tuple, dtype: np.dtype):
    img = np.memmap(fpath, dtype=dtype, mode="r", shape=shape)
    img = np.squeeze((np.moveaxis(img, 0, -1)))
    return img


def perform_and_save_EDA(dataset: CN, bins: np.ndarray, classes: list, ignore_index: int = 255, nodata=None):
    """Perform EDA on dataset.

    Returns:
        df_eda: DataFrame with class histograms per subarea
        histograms: List of histogram arrays
        band_stats_per_area: Dict mapping area_id to band statistics
    """
    subarea_stats = {}
    histograms = []
    band_stats_per_area = {}

    for area_id, area_info in dataset.images.items():
        image_path = area_info.mmap_path
        annotation_path = area_info.mmap_annotation_path
        if dataset.get("root") is not None:
            image_path = Path(dataset.root) / image_path
            annotation_path = Path(dataset.root) / annotation_path

        area_name = Path(image_path).stem
        print(f"checking: {area_name}")

        image = read_mmap(
            image_path,
            shape=(dataset.n_bands, area_info.height, area_info.width),
            dtype=np.float32,
        )
        annotation = read_mmap(
            annotation_path,
            shape=(1, area_info.height, area_info.width),
            dtype=np.uint8,
        )

        assert (annotation != ignore_index).any(), f"{area_name} has only ignore_values! ABORT! Remove bad subarea!"

        histogram = np.histogram(annotation.ravel(), bins=bins, density=False)[0]
        histogram_percent = np.round(histogram / histogram.sum() * 100, 2)
        histograms.append(histogram)

        counts = dict(zip(classes, histogram))
        percentages = dict(zip([c + "(%)" for c in classes], histogram_percent))
        subarea_stats[area_name] = {"shape": image.shape, **counts, **percentages}

        # Compute band statistics for this area
        stats, n_pixels = compute_band_stats(image, nodata=nodata)
        band_stats_per_area[area_id] = {"n_pixels": n_pixels, "bands": stats}

    df_eda = pd.DataFrame.from_dict(subarea_stats, orient="index")
    return df_eda, histograms, band_stats_per_area


def eda(idict, cfg):
    dataset = idict.dataset
    dpath_eda = Path(cfg.DPATH_WORK) / "eda"
    dpath_eda.mkdir(exist_ok=True)

    bins = np.arange(0 - 0.5, len(dataset.classes) + 0.5)
    ignore_index = cfg.DATASET.IGNORE_INDEX
    nodata = dataset.get("nodata", None)

    print("Performing EDA...")
    if idict.model.classifier_type == "flat":  # hasattr(cfg.DATASET, 'name_attr'):
        classes = dataset.classes
    else:
        classes = [f"{cl}_{len(str(code)) // 2}" for cl, code in zip(dataset.classes, dataset.codes)]
    dfEDA, hists, band_stats_per_area = perform_and_save_EDA(dataset, bins, classes, ignore_index, nodata=nodata)

    # Aggregate band statistics over train areas only. The aggregate feeds
    # norm_mean/norm_std at train time, so including val/test areas would
    # leak their pixel distribution into normalization.
    train_area_ids = [
        area_id for area_id in band_stats_per_area
        if area_id not in dataset.test_areas + dataset.val_areas
    ]
    if not train_area_ids:
        raise ValueError(
            "No train areas left for aggregate band statistics: every area is "
            "listed in test_areas or val_areas."
        )
    stats_list = [
        {"stats": band_stats_per_area[area_id]["bands"], "n_pixels": band_stats_per_area[area_id]["n_pixels"]}
        for area_id in train_area_ids
    ]
    agg_stats, total_pixels = aggregate_stats(stats_list)

    # Build band_statistics as CfgNode structure
    band_statistics = CN()
    band_statistics.per_area = CN()
    for area_id, area_stats in band_stats_per_area.items():
        band_statistics.per_area[area_id] = CN()
        band_statistics.per_area[area_id].n_pixels = area_stats["n_pixels"]
        band_statistics.per_area[area_id].bands = area_stats["bands"]  # list of dicts is allowed
    band_statistics.aggregate = CN()
    band_statistics.aggregate.n_pixels = total_pixels
    band_statistics.aggregate.bands = agg_stats  # list of dicts is allowed
    idict.dataset.band_statistics = band_statistics

    fpath_hist = dpath_eda / "stacked_hist.png"
    plot_stacked_hist(fpath_hist, hists, dfEDA.index.tolist(), classes)

    # without IGNORE class
    df_tmp = dfEDA.loc[:, classes]
    df_tmp["sum"] = df_tmp.sum(axis=1)
    # a = df_tmp.iloc[:, :-1].div(df_tmp["sum"], axis=0) * 100

    bnamesTest = [
        Path(dataset.images[k]["mmap_annotation_path"]).stem for k in dataset.images.keys() if k in dataset.test_areas
    ]
    bnamesTrain = [
        Path(dataset.images[k]["mmap_annotation_path"]).stem
        for k in dataset.images.keys()
        if k not in dataset.test_areas + dataset.val_areas
    ]

    dfTest = dfEDA.loc[bnamesTest, classes]
    dfTest.loc["Test (%)"] = dfTest.sum(axis=0).div(dfTest.sum(axis=1).sum(), axis=0) * 100

    dfTrain = dfEDA.loc[bnamesTrain, classes]
    dfTrain.loc["Train (%)"] = dfTrain.sum(axis=0).div(dfTrain.sum(axis=1).sum(), axis=0) * 100

    df_check = pd.concat([dfTrain.loc["Train (%)"], dfTest.loc["Test (%)"]], axis=1).T
    for k in df_check.columns:
        a = df_check.loc["Train (%)", k]
        b = df_check.loc["Test (%)", k]
        if a < b * 0.1:
            print(f"Warning: class {k} is {a:.2f}% in Train, but {b:.2f}% in Test!!")

    dfEDA.iloc[:, 0 : (1 + len(classes))].to_markdown(dpath_eda / "eda_count.txt")
    dfEDA.iloc[:, -len(classes) :].to_markdown(dpath_eda / "eda_percent.txt")
    fpath_report = dpath_eda / "summary.csv"
    dfEDA.to_markdown(fpath_report)
    print(f"Report is written to: {fpath_report}")
    # print(tabulate(dfEDA.iloc[:,-len(classes):].T, headers="keys", tablefmt="psql"))

    # Print samples per class
    df_classes = dfTrain.keys()
    nof_samples = []
    for i, code in enumerate(idict.dataset.codes):
        nof_samples.append(int(dfTrain.iloc[:-1, i].sum()))
    df_to_print = pd.DataFrame({"code": idict.dataset.codes, "nof_samples": nof_samples, "classes": df_classes})
    print("Train areas: ")
    print(df_to_print)

    df_classes = dfTest.keys()
    nof_samples = []
    for i, code in enumerate(idict.dataset.codes):
        nof_samples.append(int(dfTest.iloc[:-1, i].sum()))
    df_to_print = pd.DataFrame({"code": idict.dataset.codes, "nof_samples": nof_samples, "classes": df_classes})
    print("   ")
    print("Test areas: ")
    print(df_to_print)


# %% CLI
@click.command()
@click.argument("input", nargs=-1, type=click.Path(exists=True, dir_okay=False))
@click.option("--output", "-o", default=None, type=click.Path(dir_okay=False), help="Filename to write output")
@click.option("--config", "-c", default=None, multiple=True, type=click.Path(dir_okay=False))
def cli(input, output, config):
    cfg, idict = load_config("eda", input_paths=input, config_paths=config)
    run_record = start_run_record("eda", cfg, idict, input[0], output)

    eda(idict, cfg)

    if output is not None:
        with open(output, "w") as fid:
            fid.write(idict.dump())

    finish_run_record(run_record)


if __name__ == "__main__":
    cli()
