import os
import rasterio
import rasterio.features as features
from rasterio.windows import Window
import click
from pathlib import Path
import numpy as np
import geopandas as gpd
from yacs.config import CfgNode as CN

from nrseabee.seg_defaults import get_cfg_defaults


def initalize_odict(idict, output_dataset):
    dataset = idict.dataset
    odict = CN(init_dict={"mode": idict.mode,
                          "task": idict.task,
                          "dataset": {"root": str(output_dataset),
                                      }
                          })
    if "model" in idict:
        odict.model = CN()
        odict.model = idict.model

    return odict


def pre_process(idict, cfg):
    dataset = idict.dataset

    if "annotations" in dataset.keys():
        odict = pre_process_annotation(idict, cfg)
    else:
        odict = pre_process_no_annotation(idict, cfg)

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


def pre_process_annotation(idict, cfg):
    dataset = idict.dataset
    output_dataset = Path(cfg.DPATH_WORK) / "dataset"

    main_path = dataset.root
    images = dataset.images

    # Loop all images for dataset
    up, down, left, right = -np.inf, np.inf, np.inf, -np.inf
    for i, img_i in enumerate(images.keys()):
        img_path = Path(main_path) / images[img_i].image_path

        with rasterio.open(img_path, "r") as src:
            transform = src.transform
            h, w = src.height, src.width
            crs = src.crs
            profile = src.profile
            n_bands = src.count

        nodata_value = idict.get("dataset").get("nodata", profile["nodata"])
        up = max(up, transform[5])
        left = min(left, transform[2])
        down = min(down, transform[5] + transform[4]*h)
        right = max(right, transform[2] + transform[0]*w)
        transform = rasterio.Affine(transform[0], transform[1], left,
                                    transform[3], transform[4], up)
        h = np.ceil((down-up)/transform[4]).astype(int)
        w = np.ceil((right-left)/transform[0]).astype(int)

        # Get annotations
        gpkg_file = Path(main_path) / dataset.annotations
        subareas = gpd.read_file(gpkg_file, layer=dataset.area_attr)
        subareas = subareas.to_crs(crs)
        subareas_indices = subareas["id"].unique()

        # Check that test_areas and val_areas are in subareas
        check = [item in subareas_indices for item in dataset.test_areas]
        if len(dataset.test_areas) > 0 and not all(check):
            print("Error: Test areas not in subareas.")
            return

        check = [item in subareas_indices for item in dataset.val_areas]
        if len(dataset.val_areas) > 0 and not all(check):
            print("Error: Val areas not in subareas.")
            return

        annotations = gpd.read_file(gpkg_file, layer="annotation")
        annotations = annotations.to_crs(crs)
        geom_area = [(shapes[1].geometry, shapes[1]["id"]) for shapes in
                     subareas.iterrows()]
        area_mask = features.rasterize(geom_area, out_shape=(h, w), fill=0,
                                       transform=transform, all_touched=False,
                                       dtype=None)

        annotations.dropna(subset=[dataset.class_attr], inplace=True)
        geom_anno = [(shapes[1].geometry, int(shapes[1][dataset.code_attr]))
                     for shapes in annotations.iterrows()]
        mask = features.rasterize(geom_anno, out_shape=(h, w),
                                  fill=cfg.DATASET.IGNORE_INDEX,
                                  transform=transform,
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

        # Output files
        Path.mkdir(output_dataset, parents=True, exist_ok=True)
        output_subareas_name = output_dataset / "subareas.tif"
        profile.update({'height': h, 'width': w, 'count': 1,
                        'transform': transform, 'dtype': np.uint8,
                        'nodata': cfg.DATASET.IGNORE_INDEX})
        with rasterio.open(output_subareas_name, 'w', **profile) as dst:
            dst.write(np.expand_dims(area_mask, 0))

        for id_subarea in subareas_indices:
            print(id_subarea)
            indices = np.where(area_mask == id_subarea)
            min_y, max_y = indices[0].min(), indices[0].max()
            min_x, max_x = indices[1].min(), indices[1].max()

            window = Window(min_x, min_y, max_x-min_x, max_y-min_y)
            with rasterio.open(output_subareas_name, "r") as src:
                transform_win = src.window_transform(window)
                profile = src.profile
                profile.update({'height': max_y-min_y, 'width': max_x-min_x,
                                'transform': transform_win})

            output_image_path = output_dataset / "images"
            Path.mkdir(output_image_path, parents=True, exist_ok=True)
            output_img_name = Path.joinpath(output_image_path, "subarea_" +
                                            str(id_subarea) + ".tif")

            img_out = np.zeros((n_bands, max_y-min_y, max_x-min_x)).astype(np.float32)
            for i, img_i in enumerate(images.keys()):
                img_path = Path(main_path) / images[img_i].image_path
                with rasterio.open(img_path, "r") as src:
                    window_bounds = rasterio.windows.from_bounds(
                                  transform_win[2],
                                  transform_win[5] + transform_win[4] * (max_y - min_y),
                                  transform_win[2] + transform_win[0] * (max_x - min_x),
                                  transform_win[5], src.transform)

                    if ((window_bounds.col_off+window_bounds.width) < 0 or
                       (window_bounds.row_off+window_bounds.height)) < 0:
                        continue

                    img_n = src.read(window=window_bounds)
                    start_row = max([-int(np.floor(window_bounds.row_off)), 0])
                    start_col = max([-int(np.floor(window_bounds.col_off)), 0])
                    img_sub = img_out[:, start_row:img_n.shape[1],
                                      start_col:(start_col+img_n.shape[2])]

                    img_sub[img_n > 0] = img_n[img_n > 0]
                    img_out[:, start_row:img_n.shape[1],
                            start_col:(start_col+img_n.shape[2])] = img_sub
            nodata = idict["dataset"].get("nodata", profile["nodata"])
            profile.update(compress="lzw", count=img_out.shape[0],
                           nodata=nodata_value,
                           dtype=img_out.dtype, driver="GTiff")
            with rasterio.open(output_img_name, 'w', **profile) as dst:
                dst.write(img_out)

            profile.update(compress="lzw", count=1, nodata=0,
                           dtype=anno_mask.dtype, driver="GTiff")
            anno_mask_id = anno_mask[min_y:max_y, min_x:max_x]
            anno_mask_id[img_out[0] == nodata_value] = cfg.DATASET.IGNORE_INDEX
            output_anno_path = output_dataset / "annotations" / dataset.class_attr
            Path.mkdir(output_anno_path, parents=True, exist_ok=True)

            output_anno_name = Path.joinpath(output_anno_path, "subarea_" +
                                             str(id_subarea) + ".tif")
            with rasterio.open(output_anno_name, "w", **profile) as dst:
                dst.write(np.expand_dims(anno_mask_id, 0))

    test_areas_str = ["area_" + str(id) for id in dataset.test_areas]
    val_areas_str = ["area_" + str(id) for id in dataset.val_areas]
    odict = initalize_odict(idict, output_dataset)
    odict.dataset.test_areas = test_areas_str
    odict.dataset.val_areas = val_areas_str
    odict.dataset.codes = codes.tolist()
    odict.dataset.classes = classes

    images = {}
    for id_subarea in subareas_indices:
        subarea = "area_" + str(id_subarea)
        img_path = str(Path.joinpath(output_image_path, "subarea_" +
                       str(id_subarea) + ".tif"))
        anno_path = str(Path.joinpath(output_anno_path, "subarea_" +
                        str(id_subarea) + ".tif"))
        images[subarea] = {"image_path": img_path,
                           "annotation_path": anno_path}

    odict["dataset"]["images"] = CN(init_dict=images)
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