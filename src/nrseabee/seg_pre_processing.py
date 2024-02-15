import os
import rasterio
import rasterio.features as features
import click
from pathlib import Path
import numpy as np
import geopandas as gpd
from yacs.config import CfgNode as CN
import shutil

from nrseabee.seg_defaults import get_cfg_defaults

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


def create_annotation_meta(annotations_sets, dataset):
    '''
    Create annotation meta data from multiple annotation sets
    '''
    code_polys = []
    class_polys = []

    for annotations in annotations_sets:
        code_polys_level = annotations[dataset.code_attr].map(int).tolist()
        code_polys += code_polys_level
        class_polys_level = annotations[dataset.class_attr].tolist()
        class_polys += class_polys_level

    classes = []
    code_polys = np.array(code_polys)
    codes = np.sort(np.unique(code_polys)).tolist()
    for i, code in enumerate(codes):
        ind_code = np.where(code_polys == code)[0][0]
        classes.append(class_polys[ind_code])

    anno_meta = {}
    anno_meta["codes"] = codes
    anno_meta["classes"] = classes

    return anno_meta

def create_annotation_mask(annotations, dataset, ignore_index, code_attr, class_attr, area_meta, anno_meta):

    geom_anno = [(shapes.geometry, int(shapes.__getattribute__(code_attr)))
                 for shapes in annotations.itertuples()]
    mask = features.rasterize(geom_anno, 
                              out_shape=(area_meta["height"], area_meta["width"]),
                              fill=ignore_index,
                              transform=area_meta["transform"],
                              all_touched=False, dtype=None).copy()

    for i, code in enumerate(anno_meta["codes"]):
        mask[mask == code] = i

    anno_mask = mask.astype(np.uint8)

    return anno_mask


def get_image_meta(dataset):
    images = dataset.images
    resolutions = []
    for img_i in images.keys():
        # img_0 = [i for i in images.keys()][0]
        img_path = Path(dataset.root) / images[img_i].image_path
        with rasterio.open(img_path, "r") as src:
            profile = src.profile
            n_bands = src.count
            crs = src.crs
            transform = src.transform
            nodata = src.nodata

        assert nodata != None, f"Image {img_i} does not have a nodata value"

        image_meta = {"profile": profile, "crs": crs, 
                    "transform": transform, "n_bands": n_bands,
                    "nodata": nodata}
        resolutions.append(image_meta["profile"]["transform"][0])
    resolutions = np.array(resolutions)
   
    assert (resolutions.max() - resolutions.min() < 1e-5), \
           f"Resolutions of images in dataset are {resolutions}, and not equal"
 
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
    elif "datasets" in dataset.keys() and len(dataset.datasets) > 1:
        assert "annotations" in dataset.datasets[list(dataset.datasets.keys())[0]].keys(), \
                "No annotations found in multiple dataset configuration. Please provide annotations for each"
        odict = pre_process_annotation(idict, cfg)
    else:
        odict = pre_process_no_annotation(idict, cfg)

    if int(odict["dataset"]["n_bands"]) == 5:
        odict["dataset"]["bands"] = [3,4,5,2,1]
    else:
        odict["dataset"]["bands"] = [i for i in range(1,odict["dataset"]["n_bands"]+1)]

    return odict


def pre_process_annotation(idict, cfg):
    dataset_cfg = idict.dataset

    # Paths
    output_dataset = Path(cfg.DPATH_WORK) / "dataset"
    Path.mkdir(output_dataset, parents=True, exist_ok=True)
    output_image_path = output_dataset / "images"
    Path.mkdir(output_image_path, parents=True, exist_ok=True)
    output_anno_path = output_dataset / "annotations" / dataset_cfg.class_attr
    Path.mkdir(output_anno_path, parents=True, exist_ok=True)

    datasets = dataset_cfg.get("datasets",None)
    if datasets is None:
        datasets = CN(init_dict={dataset_cfg.name: dataset_cfg})

    annotations_sets = []
    for dataset_name, dataset in datasets.items():
        _image_meta = get_image_meta(dataset)
        _main_path = dataset.root
        _gpkg_file = Path(_main_path) / dataset.annotations
        _annotations = gpd.read_file(_gpkg_file, layer="annotation")
        _annotations = _annotations.to_crs(_image_meta["crs"])
        _annotations.dropna(subset=[dataset_cfg.class_attr], inplace=True)
        annotations_sets.append(_annotations)

    # get annotation meta for all datasets
    anno_meta = create_annotation_meta(annotations_sets, dataset_cfg)

    valid_subareas = []
    for (dataset_name, dataset), annotations in zip(datasets.items(), annotations_sets):
        image_meta = get_image_meta(dataset)
        profile = image_meta["profile"]
        dataset["nodata"] = dataset.get("nodata", image_meta["nodata"]) #TODO remove? or make it write to parent dataset yml

        main_path = dataset.root
        gpkg_file = Path(main_path) / dataset.annotations
        subareas = gpd.read_file(gpkg_file, layer=dataset_cfg.area_attr)
        subareas = subareas.to_crs(image_meta["crs"])
        subareas_indices = subareas["id"].unique()

        for id_subarea in subareas_indices:
            area_mask, area_meta = create_area_mask(
                subareas, 
                id_subarea, 
                image_meta
            )
            anno_mask = create_annotation_mask(
                annotations,
                dataset,
                cfg.DATASET.IGNORE_INDEX,
                dataset_cfg.code_attr,
                dataset_cfg.class_attr,
                area_meta,
                anno_meta
            )
            if np.all(anno_mask == cfg.DATASET.IGNORE_INDEX):
                continue

            img_subarea = extract_image_subarea(dataset, 
                                                area_meta, 
                                                image_meta["n_bands"])
            nodata_value = idict["dataset"].get("nodata")

            anno_mask[img_subarea[0] == nodata_value] = cfg.DATASET.IGNORE_INDEX
            if np.all(anno_mask == cfg.DATASET.IGNORE_INDEX):
                continue

            valid_subareas.append((dataset_name,id_subarea))

            # Output images
            profile.update(compress="lzw", 
                        count=img_subarea.shape[0],
                        height=area_meta["height"],
                        width=area_meta["width"],
                        crs=image_meta["crs"],
                        transform=area_meta["transform"],
                        nodata=nodata_value,
                        dtype=img_subarea.dtype)

            output_img_name = Path.joinpath(output_image_path, f"{dataset_name}_subarea_" +
                                            str(id_subarea) + ".tif")
            with rasterio.open(output_img_name, 'w', **profile) as dst:
                dst.write(img_subarea)

            output_mmap_name = Path.joinpath(output_image_path, f"{dataset_name}_subarea_" +
                                            str(id_subarea) + ".dat")
            save_memmap(img_subarea, output_mmap_name, img_subarea.dtype)

            profile.update(count=1, 
                        nodata=cfg.DATASET.IGNORE_INDEX, 
                        dtype=anno_mask.dtype)

            output_anno_name = Path.joinpath(output_anno_path, f"{dataset_name}_subarea_" +
                                            str(id_subarea) + ".tif")
            with rasterio.open(output_anno_name, "w", **profile) as dst:
                dst.write(np.expand_dims(anno_mask, 0))

            output_anno_mmap_name = Path.joinpath(output_anno_path, f"{dataset_name}_subarea_" +
                                            str(id_subarea) + ".dat")
            save_memmap(anno_mask, output_anno_mmap_name, anno_mask.dtype)

    test_areas_str = []
    val_areas_str = []
    for dataset_name, dataset in datasets.items():
        test_areas_str += [f"{dataset_name}_area_" + str(id) for id in dataset.test_areas]
        val_areas_str += [f"{dataset_name}_area_" + str(id) for id in dataset.val_areas]

    odict = initalize_odict(idict, output_dataset)
    odict.dataset.test_areas = test_areas_str
    odict.dataset.val_areas = val_areas_str
    odict.dataset.codes = anno_meta["codes"]
    odict.dataset.classes = anno_meta["classes"]

    images = {}
    for dataset_name, id_subarea in valid_subareas:
        subarea = f"{dataset_name}_area_" + str(id_subarea)
        img_path = str(Path.joinpath(output_image_path, f"{dataset_name}_subarea_" +
                       str(id_subarea) + ".tif"))
        anno_path = str(Path.joinpath(output_anno_path, f"{dataset_name}_subarea_" +
                        str(id_subarea) + ".tif"))
        mmap_path = str(Path.joinpath(output_image_path, f"{dataset_name}_subarea_" +
                                      str(id_subarea) + ".dat"))
        mmap_anno_path = str(Path.joinpath(output_anno_path, f"{dataset_name}_subarea_" +
                                           str(id_subarea) + ".dat"))
        images[subarea] = {"image_path": img_path,
                           "annotation_path": anno_path,
                           "mmap_path": mmap_path,
                           "mmap_annotation_path": mmap_anno_path,
                           }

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
        #     img = src.read()
        assert profile["nodata"] != None, f"Image {img_i} does not have a nodata value"

        img_fn = img_i + ".tif"
        out_img_fn = output_dataset / "images" / img_fn
        # nodata = idict["dataset"].get("nodata", profile["nodata"])
        # profile.update({'nodata': nodata})
        # with rasterio.open(out_img_fn, "w", **profile) as dst:
        #     dst.write(img)
        
        shutil.copy(img_path, out_img_fn)
        out_images[img_i] = {"image_path": str(out_img_fn)}

    odict = initalize_odict(idict, output_dataset)
    odict["dataset"]["images"] = CN(init_dict=out_images)
    odict["dataset"]["n_bands"] = n_bands
    odict["dataset"]["nodata"] = profile["nodata"]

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
