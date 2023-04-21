import os
import warnings
import rasterio
import rasterio.features as features
import click
from pathlib import Path
import numpy as np
import geopandas as gpd
from yacs.config import CfgNode as CN

from nrseabee.seg_defaults import get_cfg_defaults


def initalize_odict(idict, output_dataset):
    odict = CN(init_dict={"mode": idict.mode,
                          "task": idict.task,
                          "dataset": {"root": str(output_dataset),
                                      }
                          })
    if "model" in idict:
        odict.model = CN()
        odict.model = idict.model

    return odict


def create_area_mask(subareas, id, image_meta):
    geom_area = [(shapes[1].geometry, shapes[1]["id"]) for shapes in
                 subareas.iterrows() if shapes[1]["id"] == id]
    bbox = geom_area[0][0].bounds
    xmin, ymin, xmax, ymax = bbox
    res = image_meta["transform"][0]
    w = int(np.round((xmax - xmin) / res)) 
    h = int(np.round((ymax - ymin) / res))
    transform_mask = rasterio.transform.from_bounds(xmin, ymin, xmax, ymax, w, h)
    area_mask = features.rasterize(geom_area, out_shape=(h, w), fill=0,
                                   transform=transform_mask,
                                   all_touched=False,
                                   dtype=None)
    area_meta = {
        "driver": "GTiff",
        "dtype": "uint8",
        "height": h,
        "width": w,
        "count": 1,
        "crs": image_meta["crs"],
        "transform": transform_mask,
        "compress": 'lzw',
    }  
    return area_mask, area_meta


def create_annotation_mask(annotations, dataset, ignore_index, area_meta): 
    geom_anno = [(shapes[1].geometry, int(shapes[1][dataset.code_attr]))
                 for shapes in annotations.iterrows()]
    mask = features.rasterize(geom_anno, 
                              out_shape=(area_meta["height"], area_meta["width"]),
                              fill=ignore_index,
                              transform=area_meta["transform"],
                              all_touched=False, dtype=None).copy()
    code_polys = np.array([int(shapes[1][dataset.code_attr])
                           for shapes in annotations.iterrows()])
    codes = np.sort(np.unique(code_polys))
    class_polys = [shapes[1][dataset.class_attr]
                   for shapes in annotations.iterrows()]
    classes = []
    for i, code in enumerate(codes):
        mask[mask == code] = i
        ind_code = np.where(code_polys == code)[0][0]
        classes.append(class_polys[ind_code])

    anno_mask = mask.astype(np.uint8)
    anno_meta = {"codes": codes, "classes": classes}

    return anno_mask, anno_meta


def get_image_meta(dataset):
    images = dataset.images
    img_0 = [i for i in images.keys()][0]
    img_path = Path(dataset.root) / images[img_0].image_path
    with rasterio.open(img_path, "r") as src:
        profile = src.profile
        n_bands = src.count
        crs = src.crs
        transform = src.transform
        nodata = src.nodata

    image_meta = {"profile": profile, "crs": crs, 
                  "transform": transform, "n_bands": n_bands,
                  "nodata": nodata}
    return image_meta


def extract_image_subarea(dataset, area_meta, n_bands):
    area_transform = area_meta["transform"]
    h, w = area_meta["height"], area_meta["width"]
    img_out = np.zeros((n_bands, h, w)).astype(np.float32)
    for i, img_i in enumerate(dataset.images.keys()):
        img_path = Path(dataset.root) / dataset.images[img_i].image_path
        with rasterio.open(img_path, "r") as src:
            window_bounds = rasterio.windows.from_bounds(
                            area_transform[2],
                            area_transform[5] + area_transform[4] * h,
                            area_transform[2] + area_transform[0] * w,
                            area_transform[5], src.transform)

            img_n = src.read(window=window_bounds)
        if ((window_bounds.col_off+window_bounds.width) < 0 or
           (window_bounds.row_off+window_bounds.height) < 0):
            continue

        start_row = max([int(np.floor(-window_bounds.row_off)), 0])
        start_col = max([int(np.floor(-window_bounds.col_off)), 0])
        img_sub = img_out[:, start_row:(start_row + img_n.shape[1]),
                          start_col:(start_col + img_n.shape[2])]

        img_sub[img_n != dataset["nodata"]] = img_n[img_n != dataset["nodata"]]
        img_out[:, start_row:(start_row + img_n.shape[1]),
                start_col:(start_col + img_n.shape[2])] = img_sub
    return img_out


def pre_process(idict, cfg):
    dataset = idict.dataset

    if "annotations" in dataset.keys():
        odict = pre_process_annotation(idict, cfg)
    else:
        odict = pre_process_no_annotation(idict, cfg)

    if int(odict["dataset"]["n_bands"]) == 5:
        odict["dataset"]["bands"] = [3,4,5,2,1]
    else:
        odict["dataset"]["bands"] = [i for i in range(1,odict["dataset"]["n_bands"]+1)]

    if odict["dataset"]["n_bands"] > 10:
        Warnings.warn("The number of bands is more than 10!")

    return odict


def pre_process_annotation(idict, cfg):
    dataset = idict.dataset

    # Paths
    output_dataset = Path(cfg.DPATH_WORK) / "dataset"
    Path.mkdir(output_dataset, parents=True, exist_ok=True)
    main_path = dataset.root
    output_image_path = output_dataset / "images"
    Path.mkdir(output_image_path, parents=True, exist_ok=True)
    output_anno_path = output_dataset / "annotations" / dataset.class_attr
    Path.mkdir(output_anno_path, parents=True, exist_ok=True)

    image_meta = get_image_meta(dataset)
    profile = image_meta["profile"]
    dataset["nodata"] = idict["dataset"].get("nodata", image_meta["nodata"])

    gpkg_file = Path(main_path) / dataset.annotations
    subareas = gpd.read_file(gpkg_file, layer=dataset.area_attr)
    subareas = subareas.to_crs(image_meta["crs"])
    subareas_indices = subareas["id"].unique()

    annotations = gpd.read_file(gpkg_file, layer="annotation")
    annotations = annotations.to_crs(image_meta["crs"])
    annotations.dropna(subset=[dataset.class_attr], inplace=True)

    valid_subareas = []
    for id_subarea in subareas_indices:
        area_mask, area_meta = create_area_mask(
            subareas, 
            id_subarea, 
            image_meta
        )
        anno_mask, anno_meta = create_annotation_mask(
            annotations,
            dataset,
            cfg.DATASET.IGNORE_INDEX,
            area_meta
        )
        if (np.all(anno_mask == cfg.DATASET.IGNORE_INDEX) and
           id_subarea not in dataset.test_areas):
            continue

        valid_subareas.append(id_subarea)
        
        img_subarea = extract_image_subarea(dataset, 
                                            area_meta, 
                                            image_meta["n_bands"])

        # Output images
        nodata_value = idict["dataset"].get("nodata")
        profile.update(compress="lzw", 
                       count=img_subarea.shape[0],
                       height=area_meta["height"],
                       width=area_meta["width"],
                       crs=image_meta["crs"],
                       transform=area_meta["transform"],
                       nodata=nodata_value,
                       dtype=img_subarea.dtype)

        output_img_name = Path.joinpath(output_image_path, "subarea_" +
                                        str(id_subarea) + ".tif")

        with rasterio.open(output_img_name, 'w', **profile) as dst:
            dst.write(img_subarea)

        profile.update(count=1, 
                       nodata=cfg.DATASET.IGNORE_INDEX, 
                       dtype=anno_mask.dtype)
        anno_mask[img_subarea[0] == nodata_value] = cfg.DATASET.IGNORE_INDEX

        output_anno_name = Path.joinpath(output_anno_path, "subarea_" +
                                         str(id_subarea) + ".tif")
        with rasterio.open(output_anno_name, "w", **profile) as dst:
            dst.write(np.expand_dims(anno_mask, 0))

    test_areas_str = ["area_" + str(id) for id in dataset.test_areas]
    val_areas_str = ["area_" + str(id) for id in dataset.val_areas]
    odict = initalize_odict(idict, output_dataset)
    odict.dataset.test_areas = test_areas_str
    odict.dataset.val_areas = val_areas_str
    odict.dataset.codes = anno_meta["codes"].tolist()
    odict.dataset.classes = anno_meta["classes"]

    images = {}
    for id_subarea in valid_subareas:
        subarea = "area_" + str(id_subarea)
        img_path = str(Path.joinpath(output_image_path, "subarea_" +
                       str(id_subarea) + ".tif"))
        anno_path = str(Path.joinpath(output_anno_path, "subarea_" +
                        str(id_subarea) + ".tif"))
        images[subarea] = {"image_path": img_path,
                           "annotation_path": anno_path}

    odict["dataset"]["images"] = CN(init_dict=images)
    odict["dataset"]["n_bands"] = image_meta["n_bands"]
    odict["dataset"]["nodata"] = nodata_value

    return odict


def pre_process_no_annotation(idict, cfg):
    dataset = idict.dataset
    output_dataset = Path(cfg.DPATH_WORK) / "dataset"

    main_path = dataset.root
    images = dataset.images
    out_images = {}
    for i, img_i in enumerate(images.keys()):
        img_path = Path(main_path) / images[img_i].image_path

        with rasterio.open(img_path, "r") as src:
            profile = src.profile
            n_bands = src.count
            img = src.read()

        img_fn = img_i + ".tif"
        out_img_fn = output_dataset / "images" / img_fn
        nodata = idict["dataset"].get("nodata", profile["nodata"])
        profile.update({'nodata': nodata})
        with rasterio.open(out_img_fn, "w", **profile) as dst:
            dst.write(img)
        out_images[img_i] = {"image_path": str(out_img_fn)}

    odict = initalize_odict(idict, output_dataset)
    odict["dataset"]["images"] = CN(init_dict=out_images)
    odict["dataset"]["n_bands"] = n_bands
    odict["dataset"]["nodata"] = nodata

    return odict


@click.command()
@click.argument("input", nargs=-1,
                type=click.Path(exists=True, dir_okay=False))
@click.option("--output", "-o", default=None,
              type=click.Path(dir_okay=False),
              help="Filename to write output")
@click.option("--config", "-c", default=None, multiple=True,
              type=click.Path(dir_okay=False))
def cli(input, output, config):
    cfg = get_cfg_defaults()
    for c in config:
        cfg.merge_from_file(c)

    with open(input[0]) as fid:
        idict = CN.load_cfg(fid)

    for ifile in input[1:]:
        idict.merge_from_file(ifile)

    odict = pre_process(idict, cfg)

    os.makedirs(os.path.dirname(output), exist_ok=True)
    if output is not None:
        with open(output, "w") as fid:
            fid.write(odict.dump())
