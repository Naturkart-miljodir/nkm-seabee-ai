import os
import shutil
from pathlib import Path

import click
import fiona
import geopandas as gpd
import numpy as np
import rasterio
import rasterio.features as features
import rasterio.mask
from rasterio.windows import Window
import pandas as pd
from yacs.config import CfgNode as CN

from nrseabee.config import load_config
from nrseabee.run_record import finish_run_record, start_run_record
from nrseabee.seg_band_order import read_declared_bands, reorder_to_model_band_order
from nrseabee.seg_defaults import MODEL_SELECTION_METRICS
from nrseabee.utils import util_io
from nrseabee.utils.util_hsi import (
    optimal_band_merging,
    subset_pcfa,
)
from nrseabee.utils.util_graph import (
    expand_codes_to_all_levels,
)


def save_memmap(data, file_path, dtype):
    f = np.memmap(file_path, dtype=dtype, mode='w+', shape=data.shape)
    f[:] = data
    del f


def initalize_odict(idict, output_dataset):
    odict = CN(init_dict={"mode": idict.mode,
                          "task": idict.task,
                          "dataset": {"root": str(output_dataset),
                                      }
                          })
    if "DPATH_RUN" in idict:
        odict.DPATH_RUN = idict.DPATH_RUN
    if "model" in idict:
        odict.model = CN()
        odict.model = idict.model

    return odict


def create_area_mask(subareas, id, image_meta):
    geom_area = [(shapes[1].geometry, 1) for shapes in
                 subareas.iterrows() if shapes[1]["subarea_id"] == id]
    bbox = geom_area[0][0].bounds
    xmin, ymin, xmax, ymax = bbox
    res_x = image_meta["resolution_x"]
    res_y = image_meta["resolution_y"]
    w = int(np.round((xmax - xmin) / res_x))
    h = int(np.round((ymax - ymin) / res_y))
    transform_mask = rasterio.transform.from_bounds(xmin, ymin, xmax, ymax, w, h)
    area_mask = features.rasterize(geom_area, out_shape=(h, w), fill=0,
                                   transform=transform_mask,
                                   all_touched=False,
                                   dtype='uint8')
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


def create_annotation_meta(annotations_sets, dataset, classifier_type, name_levels, code_levels):
    """
    Create annotation meta data from multiple annotation sets
    """

    anno_meta = {}
    if classifier_type == "flat":  # the annotation level is specified in input config
        all_annotations = gpd.GeoDataFrame([])
        for annotations in annotations_sets:
            all_annotations = pd.concat([all_annotations, 
                                        annotations.drop_duplicates(
                                            subset=name_levels+code_levels)[
                                                name_levels+code_levels]],
                                        ignore_index=True)    
  
        names_codes = all_annotations[[dataset.class_attr, dataset.code_attr]].drop_duplicates()
        codes = names_codes[dataset.code_attr].tolist()
        anno_meta["codes"] = [int(code) for code in codes]
        anno_meta["classes"] = names_codes[dataset.class_attr].tolist() 

    else: # consider all class levels (hierarchical classification)
        annotated_classes = []
        annotated_code_polys = []
        annotated_class_polys = []

        for code_level, name_level in zip(code_levels, name_levels):
            code_polys_level_all = []
            for annotations in annotations_sets:
                anno_level = annotations.dropna(subset=[name_level], 
                                                inplace=False)
                code_polys_level = [int(shapes[1][code_level]) 
                                    for shapes in anno_level.iterrows()]
                annotated_code_polys += code_polys_level
                class_polys_level = [shapes[1][name_level]
                                     for shapes in anno_level.iterrows()]
                annotated_class_polys += class_polys_level
                code_polys_level_all += code_polys_level
            
            anno_meta[code_level] = np.sort(np.unique(code_polys_level_all)).tolist()

        annotated_code_polys = np.array(annotated_code_polys)
        annotated_codes = np.sort(np.unique(annotated_code_polys)).tolist()
        for i, code in enumerate(annotated_codes):
            ind_code = np.where(annotated_code_polys == code)[0][0]
            annotated_classes.append(annotated_class_polys[ind_code])
        
        # Get the tree structure of the classes
        codes, classes = expand_codes_to_all_levels(annotated_codes, annotated_classes)

        anno_meta["codes"] = codes
        anno_meta["classes"] = classes

    # Make class-code dictionary
    class_codes_dict = dict(zip(anno_meta["classes"], 
                                anno_meta["codes"]))
    anno_meta["class_codes_dict"] = class_codes_dict

    return anno_meta


def create_annotation_mask(
    annotations, ignore_index, dataset,
    classifier_type,  
    area_meta, anno_meta, 
    name_levels, code_levels
):
    # Write geom_anno using the new class codes, not the ones in the geopackage file
    if classifier_type == "flat":  # hasattr(dataset, 'class_attr'):  # the annotation level is specified in input config
        class_attr = dataset.class_attr
        geom_anno = [
            (shapes.geometry, 
            int(anno_meta["class_codes_dict"][getattr(shapes, class_attr)]))
            for shapes in annotations.itertuples()
        ]
        mask = features.rasterize(
            geom_anno,
            out_shape=(area_meta["height"], area_meta["width"]),
            fill=ignore_index,
            transform=area_meta["transform"],
            all_touched=False,
            dtype=None,
        ).copy()
    else:  # consider all class levels (hierarchical classification)
        mask = np.zeros((area_meta["height"], 
                         area_meta["width"])).astype(int) + ignore_index
        for code_level, name_level in zip(code_levels, name_levels):
            anno_level = annotations.dropna(subset=[name_level], 
                                            inplace=False)
            geom_anno = [(shapes[1].geometry, 
                          int(shapes[1][code_level]))
                         for shapes in anno_level.iterrows()]
            mask_level = features.rasterize(geom_anno, 
                                            out_shape=(area_meta["height"],
                                                       area_meta["width"]),
                                            fill=ignore_index,
                                            transform=area_meta["transform"],
                                            all_touched=False, dtype=None).copy()
            mask[mask_level != ignore_index] = \
                mask_level[mask_level != ignore_index]
    
    anno_mask = np.zeros((area_meta["height"], 
                          area_meta["width"])).astype(np.uint8) + ignore_index
    for i, code in enumerate(anno_meta["codes"]):
        anno_mask[mask == code] = i

    anno_mask = anno_mask.astype(np.uint8)

    return anno_mask

def check_and_extract_datasets_meta(
    *,
    datasets,
    max_res_diff,
):
    img_resolutions_x = []
    img_resolutions_y = []
    img_crs = []
    img_nodata = []
    image_metas = {}
    dataset_names = []
    for dataset_name, dataset in datasets.items():
        images = dataset.images
        for img_i in images.keys():
            img_path = Path(dataset.root) / images[img_i].image_path
            with rasterio.open(img_path, "r") as src:
                n_bands = src.count
                crs = src.crs
                transform = src.transform
                nodata = src.nodata

            assert nodata != None, f"Image {img_i} does not have a nodata value"

            image_meta = {"crs": crs,
                        "n_bands": n_bands,
                        "nodata": nodata,
                        "band_order": list(dataset.band_order),
                        "resolution_x": transform[0],
                        "resolution_y": abs(transform[4])}
            img_resolutions_x.append(transform[0])
            img_resolutions_y.append(abs(transform[4]))
            img_crs.append(crs.to_epsg())
            img_nodata.append(nodata)
            image_metas[dataset_name] = image_meta
            dataset_names.append(dataset_name)
    img_resolutions_x = np.array(img_resolutions_x)
    img_resolutions_y = np.array(img_resolutions_y)
    img_crs = np.array(img_crs)
    img_nodata = np.array(img_nodata)
    dataset_names = np.array(dataset_names)

    # assert (img_resolutions.max()/img_resolutions.min() < max_res_diff), \
    #     f"Resolutions of images in {dataset_names} are {img_resolutions}, and not equal"
    max_ratio_x = img_resolutions_x.max() / img_resolutions_x.min()
    max_ratio_y = img_resolutions_y.max() / img_resolutions_y.min()
    max_ratio = max(max_ratio_x, max_ratio_y)
    if max_ratio >= max_res_diff:
        error_message = f"Resolutions of images have a ratio of {max_ratio}, which exceeds the maximum allowed ratio of {max_res_diff}.\n"
        error_message += "Individual dataset resolutions (x, y):\n"
        for dataset_name, res_x, res_y in zip(dataset_names, img_resolutions_x, img_resolutions_y):
            error_message += f"- {dataset_name}: {res_x}, {res_y}\n"
        raise AssertionError(error_message)
    assert (np.any(img_crs == img_crs[0])), \
        f"CRS of images in dataset are {img_crs}, and not equal"
    assert (np.any(img_nodata == img_nodata[0])), \
        f"CRS of images in dataset are {img_crs}, and not equal"

    return image_metas


def extract_image_subarea(dataset, area_meta, image_meta):    
    area_transform = area_meta["transform"]
    h, w = area_meta["height"], area_meta["width"]
    img_out = np.zeros((image_meta["n_bands"], h, w)).astype(np.float32)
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
        if np.prod(img_n.shape) == 0:
            # If the image is empty, skip it
            continue

        start_row = max([int(np.floor(-window_bounds.row_off)), 0])
        start_col = max([int(np.floor(-window_bounds.col_off)), 0])
        img_sub = img_out[:, start_row:(start_row + img_n.shape[1]),
                          start_col:(start_col + img_n.shape[2])]

        img_sub[img_n != image_meta["nodata"]] = img_n[img_n != image_meta["nodata"]]
        img_out[:, start_row:(start_row + img_n.shape[1]),
                start_col:(start_col + img_n.shape[2])] = img_sub
    return img_out

def merge_bands(img, break_points):
    # Reduce the resolution of the hyperspectral image using the PCFA method.
    img_merged= subset_pcfa(img, break_points)
    return img_merged

def pre_process(idict, cfg):
    dataset = idict.dataset
    source = dataset.clone()

    if "annotations" in dataset.keys():
        odict = pre_process_annotation(idict, cfg)
    elif "datasets" in dataset.keys() and len(dataset.datasets) >= 1:
        assert (
            "annotations" in dataset.datasets[list(dataset.datasets.keys())[0]].keys()
        ), "No annotations found in multiple dataset configuration. Please provide annotations for each"
        odict = pre_process_annotation(idict, cfg)
    else:
        odict = pre_process_no_annotation(idict, cfg)

    if "class_definition_file" in dataset.keys():
        class_def_file = dataset.class_definition_file
        class_def_file_odict = os.path.join(odict["dataset"]["root"],
                                            os.path.basename(dataset.class_definition_file))

        # Copy to output root
        shutil.copy(class_def_file, class_def_file_odict)

        odict["dataset"]["class_definition_file"] = class_def_file_odict
    else:
        odict["dataset"]["class_definition_file"] = None
    odict["dataset"]["source"] = source

    return odict


def pre_process_annotation(idict, cfg):
    dataset_cfg = idict.dataset

    # Class name levels
    name_levels = cfg.NAME_LEVELS
    code_levels = cfg.CODE_LEVELS
    max_res_diff = cfg.DATASET.MAX_RES_DIFF

    # Paths
    output_dataset = Path(cfg.DPATH_WORK) / "dataset"
    Path.mkdir(output_dataset, parents=True, exist_ok=True)
    output_image_path = output_dataset / "images"
    Path.mkdir(output_image_path, parents=True, exist_ok=True)

    if hasattr(dataset_cfg, 'class_attr'):
        output_anno_path = output_dataset / "annotations" / dataset_cfg.class_attr
    else:
        output_anno_path = output_dataset / "annotations" / "all_levels"
    Path.mkdir(output_anno_path, parents=True, exist_ok=True)

    datasets = dataset_cfg.get("datasets", None)
    if datasets is None:
        datasets = CN(init_dict={dataset_cfg.name: dataset_cfg})

    # check if the image meta (n_bands, crs, and resolution) 
    # is equal accross all images in all datasets 
    image_metas = check_and_extract_datasets_meta(
        datasets=datasets,
        max_res_diff=max_res_diff,
    )
    model_band_order = list(cfg.MODEL.BAND_ORDER)

    annotations_sets = []
    for dataset_name, dataset in datasets.items():
        try:
            _image_meta = image_metas[dataset_name]
            _main_path = dataset.root
            _gpkg_file = Path(_main_path) / dataset.annotations
            _layers = fiona.listlayers(_gpkg_file)
            if "annotation_version" not in dataset_cfg:
                raise ValueError("dataset.annotation_version is missing (e.g. 'v1-2')")
            _layer_suffix = "annotation_" + dataset_cfg.annotation_version
            _matching_layers = [layer for layer in _layers if layer.endswith(_layer_suffix)]
            if len(_matching_layers) != 1:
                raise ValueError(
                    f"Expected one layer ending with '{_layer_suffix}' in {_gpkg_file}, "
                    f"found {_matching_layers}. Layers: {_layers}"
                )
            _annotation_name = _matching_layers[0]
            _annotations = gpd.read_file(_gpkg_file, layer=_annotation_name)
            _annotations = _annotations.to_crs(_image_meta["crs"])
            if idict.model.classifier_type == "flat":  # hasattr(dataset_cfg, 'class_attr'):
                _annotations.dropna(subset=[dataset_cfg.class_attr], inplace=True)
            annotations_sets.append(_annotations)
            print(f"Using annotation layer {_annotation_name}.")
        except Exception as e:
            print(f"Error in reading annotations for dataset {dataset_name}: {e}")
            print(f"Check file path: {_gpkg_file}")
            print("Exiting...")
            raise

    # get annotation meta for all datasets
    anno_meta = create_annotation_meta(annotations_sets, 
                                       dataset_cfg,
                                       idict.model.classifier_type, 
                                       name_levels, 
                                       code_levels)
    break_points = []

    # get random samples from the dataset
    if "n_merged_bands" in dataset:
        np.random.seed(cfg.TRAIN.SEEDS)
        n_bands_reduced = dataset.n_merged_bands
        data_all = []
        for dataset_name, dataset in datasets.items():
            for i, img_i in enumerate(dataset.images.keys()):
                img_path = Path(dataset.root) / dataset.images[img_i].image_path
                with rasterio.open(img_path, "r") as src:
                    height = src.height
                    width = src.width
                    n_lines = 50
                    r_col = np.random.randint(n_lines, width - n_lines, 1)  # random n_lines

                    window = Window(r_col[0], 0, n_lines, height)                            
                    data = src.read(window=window)[:, 0::5, ::5]
                    data = reorder_to_model_band_order(
                        img=data,
                        dataset_band_order=image_metas[dataset_name]["band_order"],
                        model_band_order=model_band_order,
                    )
                    data = data.reshape(data.shape[0], -1)
                    ind_valid = np.where(data.mean(axis=0) != src.nodata)[0]
                    data = data[:, ind_valid]
                    data_all.append(data)
                             
        data_all = np.concatenate(data_all, axis=1)
        
        # compute the optimal band merging (break points)
        break_points = optimal_band_merging(data_all, n_bands_reduced)
        break_points = [int(i) for i in break_points]

    height = {}
    width = {}

    nodata_value = idict["dataset"].get("nodata")

    valid_subareas = []
    for (dataset_name, dataset), annotations in zip(datasets.items(), annotations_sets):
        _image_meta = image_metas[dataset_name]

        _main_path = dataset.root
        _gpkg_file = Path(_main_path) / dataset.annotations
        _layers = fiona.listlayers(_gpkg_file)
        _subarea_name = [layer for layer in _layers if dataset_cfg.area_attr in layer][0]
        subareas = gpd.read_file(_gpkg_file, layer=_subarea_name)
        subareas = subareas.to_crs(_image_meta["crs"])
        subareas.columns = [col.lower() for col in subareas.columns]
        subareas_indices = subareas["subarea_id"].unique()

        for id_subarea in subareas_indices:
            area_mask, area_meta = create_area_mask(subareas, id_subarea, _image_meta)
            anno_mask = create_annotation_mask(
                annotations,
                cfg.DATASET.IGNORE_INDEX,
                dataset_cfg,
                idict.model.classifier_type,
                area_meta,
                anno_meta,
                name_levels, 
                code_levels,
            )
            if np.all(anno_mask == cfg.DATASET.IGNORE_INDEX):
                continue

            img_subarea = extract_image_subarea(
                dataset, area_meta, _image_meta
            )
            img_subarea = reorder_to_model_band_order(
                img=img_subarea,
                dataset_band_order=_image_meta["band_order"],
                model_band_order=model_band_order,
            )

            if "n_merged_bands" in dataset:
                # break_points = [9, 20, 41, 48, 62, 82, 98, 111, 114, 116, 120, 
                #                 125, 127, 135, 136, 138, 139, 147, 183, 224]
                img_subarea = merge_bands(img_subarea, break_points)

            # If image nodata value is different from the defined dataset nodata value
            if nodata_value == None:
                # use image nodata value as dataset nodata value
                nodata_value = _image_meta["nodata"]  
            if _image_meta["nodata"] != nodata_value:
                img_subarea[img_subarea == _image_meta["nodata"]] = nodata_value

            # Bounding boxes can overlap neighboring train/validation/test areas.
            outside_subarea = area_mask == 0
            img_subarea[:, outside_subarea] = nodata_value
            anno_mask[outside_subarea] = cfg.DATASET.IGNORE_INDEX
            anno_mask[img_subarea[0] == nodata_value] = cfg.DATASET.IGNORE_INDEX
            if np.all(anno_mask == cfg.DATASET.IGNORE_INDEX):
                continue

            subarea = f"{dataset_name}_area_" + str(id_subarea)
            height[subarea] = area_meta["height"]
            width[subarea] = area_meta["width"]

            valid_subareas.append((dataset_name, id_subarea))

            output_mmap_name = Path.joinpath(
                output_image_path, f"{dataset_name}_subarea_{id_subarea}.dat"
            )
            save_memmap(img_subarea, output_mmap_name, img_subarea.dtype)

            output_anno_mmap_name = Path.joinpath(
                output_anno_path, f"{dataset_name}_subarea_{id_subarea}.dat"
            )
            save_memmap(anno_mask, output_anno_mmap_name, anno_mask.dtype)


    test_areas_str = []
    val_areas_str = []
    for dataset_name, dataset in datasets.items():
        test_areas_str += [
            f"{dataset_name}_area_{id}" for id in dataset.test_areas
        ]
        val_areas_str += [f"{dataset_name}_area_{id}" for id in dataset.val_areas]

    odict = initalize_odict(idict, output_dataset)
    odict.dataset.test_areas = test_areas_str
    odict.dataset.val_areas = val_areas_str
    odict.dataset.codes = anno_meta["codes"]
    odict.dataset.classes = anno_meta["classes"]

    if "n_merged_bands" in dataset:
        odict.dataset["break_points"] = break_points
 
    images = {}
    for dataset_name, id_subarea in valid_subareas:
        subarea = f"{dataset_name}_area_" + str(id_subarea)
        mmap_path = str(
            Path.joinpath(
                output_image_path, f"{dataset_name}_subarea_{id_subarea}.dat"
            )
        )
        mmap_anno_path = str(
            Path.joinpath(
                output_anno_path, f"{dataset_name}_subarea_{id_subarea}.dat"
            )
        )
        images[subarea] = {
            "mmap_path": mmap_path,
            "mmap_annotation_path": mmap_anno_path,
            "height": height[subarea],
            "width": width[subarea],
        }

    odict["dataset"]["images"] = CN(init_dict=images)
    if "n_merged_bands" in dataset:
        odict["dataset"]["n_bands"] = int(dataset.n_merged_bands)
        odict["dataset"]["band_order"] = [
            f"MERGED_BAND_{idx + 1}" for idx in range(int(dataset.n_merged_bands))
        ]
    else:
        odict["dataset"]["n_bands"] = len(model_band_order)
        odict["dataset"]["band_order"] = list(model_band_order)
    odict["dataset"]["nodata"] = nodata_value

    return odict


def pre_process_no_annotation(idict, cfg):
    dataset = idict.dataset
    output_dataset = Path(cfg.DPATH_WORK) / "dataset"

    main_path = dataset.root
    images = dataset.images

    # Read the metadata from model training
    model_id = idict.model.id
    metric = cfg.TEST.MODEL_SELECTION_METRIC
    allowed_metrics = MODEL_SELECTION_METRICS
    if metric not in allowed_metrics:
        raise ValueError(
            f"TEST.MODEL_SELECTION_METRIC must be one of {allowed_metrics}, got '{metric}'")
    full_model_id = util_io.model_id_for_metric(model_id, metric)
    fpath_model = Path(cfg.DPATH_MODELS) / f"{full_model_id}.zip"
    meta = util_io.load_model_meta(fpath_model)
    model_band_order = meta["band_order"]

    nodata_value = idict["dataset"].get("nodata")

    out_images = {}
    for i, img_i in enumerate(images.keys()):
        image_cfg = images[img_i]
        if "band_order" not in image_cfg:
            raise ValueError(
                f"Production image '{img_i}' must define band_order"
            )
        dataset_band_order = list(image_cfg.band_order)
        img_path = Path(main_path) / image_cfg.image_path
        img_fn = img_i + ".tif"
        out_img_fn = output_dataset / "images" / img_fn
        out_img_fn.parent.mkdir(parents=True, exist_ok=True)

        with rasterio.open(img_path, "r") as src:
            profile = src.profile
            if nodata_value is None:
                nodata_value = src.nodata
            
            # Check if the image nee to be written as BIGTIFF
            big_tiff_flag = "NO"
            if src.meta["width"] * src.meta["height"] > 4e8:
                big_tiff_flag = "YES"
                profile.update({"blockxsize": 256, "blockysize": 256, 
                                "tiled": True, "BIGTIFF": big_tiff_flag})

            if "break_points" in meta.keys():
                raise NotImplementedError(
                    "Production for band-merged models is disabled: it merges bands "
                    "in source order, but training merges them in MODEL.BAND_ORDER.")
                break_points = meta["break_points"]
                n_bands = len(break_points)
                profile["count"] = n_bands
                img = src.read()

                if src.nodata != nodata_value:
                    img[img == src.nodata] = nodata_value
                    profile["nodata"] = nodata_value
                img = merge_bands(img, break_points)
                with rasterio.open(out_img_fn, "w", **profile) as dst:
                    dst.write(img)
            else:
                n_bands = len(model_band_order)
                img = read_declared_bands(src, dataset_band_order)
                img = reorder_to_model_band_order(
                    img=img,
                    dataset_band_order=dataset_band_order,
                    model_band_order=model_band_order,
                )
                if src.nodata != nodata_value:
                    img[img == src.nodata] = nodata_value
                profile["count"] = n_bands
                profile["nodata"] = nodata_value
                with rasterio.open(out_img_fn, "w", **profile) as dst:
                    dst.write(img)

        assert profile["nodata"] != None, f"Image {img_i} does not have a nodata value"

        out_images[img_i] = {
            "image_path": str(out_img_fn),
            "band_order": list(model_band_order),
        }

    odict = initalize_odict(idict, output_dataset)
    odict["dataset"]["images"] = CN(init_dict=out_images)
    odict["dataset"]["n_bands"] = n_bands
    odict["dataset"]["nodata"] = nodata_value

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
    cfg, idict = load_config("preproc", input_paths=input, config_paths=config)
    run_record = start_run_record("preproc", cfg, idict, input[0], output)

    odict = pre_process(idict, cfg)

    os.makedirs(os.path.dirname(output), exist_ok=True)
    if output is not None:
        with open(output, "w") as fid:
            fid.write(odict.dump())

    finish_run_record(run_record)
