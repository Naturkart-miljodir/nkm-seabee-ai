import os
from pathlib import Path
import shutil
import rasterio
import rasterio.features as features
import rasterio.mask
from rasterio.windows import Window
import click
import numpy as np
import geopandas as gpd
import pandas as pd
from yacs.config import CfgNode as CN
import fiona

from nrseabee.seg_defaults import get_cfg_defaults
from nrseabee.utils.util_hsi import subset_pcfa, optimal_band_merging
from nrseabee.utils import util_io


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
    if "model" in idict:
        odict.model = CN()
        odict.model = idict.model

    return odict


def create_area_mask(subareas, id, image_meta):
    geom_area = [(shapes[1].geometry, shapes[1]["subarea_id"]) for shapes in
                 subareas.iterrows() if shapes[1]["subarea_id"] == id]
    bbox = geom_area[0][0].bounds
    xmin, ymin, xmax, ymax = bbox
    res = image_meta["resolution"]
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


def create_annotation_meta(annotations_sets, dataset, name_levels, code_levels):
    """
    Create annotation meta data from multiple annotation sets
    """
    # code_polys = []
    # class_polys = []

    anno_meta = {}
    all_annotations = gpd.GeoDataFrame([])
    for annotations in annotations_sets:
        all_annotations = pd.concat([all_annotations, 
                                      annotations.drop_duplicates(
                                          subset=name_levels+code_levels)[
                                              name_levels+code_levels]],
                                      ignore_index=True)    
    unique_names = all_annotations.drop_duplicates(subset=name_levels)[name_levels]

    anno_meta = {}
    codes = all_annotations[code_levels][dataset.code_attr].drop_duplicates().tolist()
    anno_meta["codes"] = [int(code) for code in codes]
    anno_meta["classes"] = all_annotations[name_levels][dataset.class_attr].drop_duplicates().tolist() 

    # for i, name_level in enumerate(name_levels):
    #     names = np.asarray([val for val in unique_names[name_level] if val != None])
    #     anno_meta[name_level] = np.sort(np.unique(names)).tolist()

    # anno_meta["unique_names"] = unique_names
    
    # unique_codes = unique_names.copy()
    # for k, name_level in enumerate(name_levels[0:-1]):
    #     for i, class_name in enumerate(anno_meta[name_levels[k]]):
    #         class_code = anno_meta[code_levels[k]][i]
    #         unique_codes.replace({name_levels[k]: class_name}, str(10 + i), inplace=True)
    #         indices = unique_names.index[unique_names[name_levels[k]] == class_name].tolist()
            
    #         unique_names_next_lev = unique_names.loc[indices, name_levels[k+1]].drop_duplicates()
    #         unique_names_next_list = [val for val in unique_names_next_lev if val != None]

    #         for ii, class_name_lext_lev in enumerate(unique_names_next_list):
    #             ind = unique_names_next_lev[unique_names_next_lev == class_name_lext_lev].index
    #             unique_codes.replace({name_levels[k+1]:class_name_lext_lev}, 
    #                                  unique_codes[name_levels[k]][indices[0]] + str(10 + ii), 
    #                                  inplace=True)

    # anno_meta["unique_codes"] = unique_codes

    # # Convert codes to integers
    # for name_level in name_levels:
    #     unique_codes[name_level] = pd.to_numeric(unique_codes[name_level], 
    #                                              errors='coerce').astype("Int64")

    # anno_meta["codes"] = unique_codes[dataset.class_attr].drop_duplicates().tolist()
    # anno_meta["classes"] = unique_names[dataset.class_attr].drop_duplicates().tolist()

    # # Sort the codes and classes with respect to the codes
    # sort_index = [i for i, x in sorted(enumerate(anno_meta["codes"]), 
    #                                    key=lambda x: x[1])]
    # anno_meta["codes"] = [anno_meta["codes"][i] for i in sort_index]
    # anno_meta["classes"] = [anno_meta["classes"][i] for i in sort_index]

    # Make class-code dictionary
    class_codes_dict = dict(zip(anno_meta["classes"], 
                                anno_meta["codes"]))
    anno_meta["class_codes_dict"] = class_codes_dict

    return anno_meta


def create_annotation_mask(
    annotations, ignore_index, class_attr, area_meta, anno_meta
):
    # Write geom_anno using the new class codes, not the ones in the geopackage file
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

    for i, code in enumerate(anno_meta["codes"]):
        mask[mask == code] = i

    anno_mask = mask.astype(np.uint8)

    return anno_mask


# def get_image_meta(dataset):
#     images = dataset.images
#     resolutions = []
#     for img_i in images.keys():
#         # img_0 = [i for i in images.keys()][0]
#         img_path = Path(dataset.root) / images[img_i].image_path
#         with rasterio.open(img_path, "r") as src:
#             profile = src.profile
#             n_bands = src.count
#             crs = src.crs
#             transform = src.transform
#             nodata = src.nodata

#         assert nodata != None, f"Image {img_i} does not have a nodata value"

#         image_meta = {"profile": profile, "crs": crs, 
#                     "transform": transform, "n_bands": n_bands,
#                     "nodata": nodata}
#         resolutions.append(image_meta["profile"]["transform"][0])
#     resolutions = np.array(resolutions)

#     assert (resolutions.max() - resolutions.min() < 1e-5), \
#            f"Resolutions of images in dataset are {resolutions}, and not equal"
#     return image_meta

def check_and_extract_datasets_meta(datasets, max_res_diff):
    img_resolutions = []
    img_bands = []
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
                        "resolution": transform[0]}
            img_resolutions.append(transform[0])
            img_bands.append(n_bands)
            img_crs.append(int(crs['init'].lstrip('epsg:')))
            img_nodata.append(nodata)
            image_metas[dataset_name] = image_meta
            dataset_names.append(dataset_name)
    img_resolutions = np.array(img_resolutions)
    img_bands = np.array(img_bands)
    img_crs = np.array(img_crs)
    img_nodata = np.array(img_nodata)
    dataset_names = np.array(dataset_names)

    # assert (img_resolutions.max()/img_resolutions.min() < max_res_diff), \
    #     f"Resolutions of images in {dataset_names} are {img_resolutions}, and not equal"
    max_ratio = img_resolutions.max() / img_resolutions.min()
    if max_ratio >= max_res_diff:
        error_message = f"Resolutions of images have a ratio of {max_ratio}, which exceeds the maximum allowed ratio of {max_res_diff}.\n"
        error_message += "Individual dataset resolutions:\n"
        for dataset_name, resolution in zip(dataset_names, img_resolutions):
            error_message += f"- {dataset_name}: {resolution}\n"
        raise AssertionError(error_message)
    assert (img_bands.max() - img_bands.min() == 0), \
        f"Number of image bands in dataset are {img_bands}, and not equal"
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

    if "annotations" in dataset.keys():
        odict = pre_process_annotation(idict, cfg)
    elif "datasets" in dataset.keys() and len(dataset.datasets) >= 1:
        assert (
            "annotations" in dataset.datasets[list(dataset.datasets.keys())[0]].keys()
        ), "No annotations found in multiple dataset configuration. Please provide annotations for each"
        odict = pre_process_annotation(idict, cfg)
    else:
        odict = pre_process_no_annotation(idict, cfg)

    if int(odict["dataset"]["n_bands"]) == 5:
        odict["dataset"]["bands"] = [3, 4, 5, 2, 1]
    else:
        odict["dataset"]["bands"] = [i for i in range(1,odict["dataset"]["n_bands"]+1)]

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
    output_anno_path = output_dataset / "annotations" / dataset_cfg.class_attr
    Path.mkdir(output_anno_path, parents=True, exist_ok=True)

    datasets = dataset_cfg.get("datasets", None)
    if datasets is None:
        datasets = CN(init_dict={dataset_cfg.name: dataset_cfg})

    # check if the image meta (n_bands, crs, and resolution) 
    # is equal accross all images in all datasets 
    image_metas = check_and_extract_datasets_meta(datasets, max_res_diff)

    annotations_sets = []
    for dataset_name, dataset in datasets.items():
        _image_meta = image_metas[dataset_name]
        _main_path = dataset.root
        _gpkg_file = Path(_main_path) / dataset.annotations
        _layers = fiona.listlayers(_gpkg_file)
        _annotation_name = [layer for layer in _layers if "annotation" in layer][0]
        _annotations = gpd.read_file(_gpkg_file, layer=_annotation_name)
        _annotations = _annotations.to_crs(_image_meta["crs"])
        _annotations.dropna(subset=[dataset_cfg.class_attr], inplace=True)
        annotations_sets.append(_annotations)

    # get annotation meta for all datasets
    anno_meta = create_annotation_meta(annotations_sets, 
                                       dataset_cfg, 
                                       name_levels, 
                                       code_levels)
    break_points = []

    # get random samples from the dataset
    if "n_merged_bands" in dataset:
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
        # profile = image_meta["profile"]
        # dataset["nodata"] = dataset.get(
        #     "nodata", image_meta["nodata"]
        # )  # TODO remove? or make it write to parent dataset yml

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
                dataset_cfg.class_attr,
                area_meta,
                anno_meta,
            )
            if np.all(anno_mask == cfg.DATASET.IGNORE_INDEX):
                continue

            img_subarea = extract_image_subarea(
                dataset, area_meta, _image_meta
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

            # Update the number of bands in the dataset
            image_metas[dataset_name]["n_bands"] = img_subarea.shape[0]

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
    odict["dataset"]["n_bands"] = _image_meta["n_bands"]
    odict["dataset"]["nodata"] = nodata_value

    return odict


def pre_process_no_annotation(idict, cfg):
    dataset = idict.dataset
    output_dataset = Path(cfg.DPATH_WORK) / "dataset"

    main_path = dataset.root
    images = dataset.images

    # Read the metadata from model training
    model_id = idict.model.id
    fpath_model = Path(cfg.DPATH_MODELS) / f"{model_id}.zip"
    meta = util_io.load_model_meta(fpath_model)

    nodata_value = idict["dataset"].get("nodata")

    out_images = {}
    for i, img_i in enumerate(images.keys()):
        img_path = Path(main_path) / images[img_i].image_path
        img_fn = img_i + ".tif"
        out_img_fn = output_dataset / "images" / img_fn

        with rasterio.open(img_path, "r") as src:
            profile = src.profile
            
            # Check if the image nee to be written as BIGTIFF
            big_tiff_flag = "NO"
            if src.meta["width"] * src.meta["height"] > 4e8:
                big_tiff_flag = "YES"
                profile.update({"blockxsize": 256, "blockysize": 256, 
                                "tiled": True, "BIGTIFF": big_tiff_flag})

            if "break_points" in meta.keys():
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
                n_bands = src.count
                if src.nodata == nodata_value:
                    shutil.copy(img_path, out_img_fn)
                else:
                    img[img == src.nodata] = nodata_value
                    profile["count"] = n_bands
                    profile["nodata"] = nodata_value
                    with rasterio.open(out_img_fn, "w", **profile) as dst:
                        dst.write(img)

        assert profile["nodata"] != None, f"Image {img_i} does not have a nodata value"

        out_images[img_i] = {"image_path": str(out_img_fn)}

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
