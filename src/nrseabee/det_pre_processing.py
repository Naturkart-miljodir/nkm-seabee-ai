import os
import rasterio
import click
from pathlib import Path
import numpy as np
from yacs.config import CfgNode as CN
import geopandas
import pandas as pd
from shapely import wkb
import datetime
import re
from PIL import Image
import json
import copy
import cv2
from rasterio.windows import Window
from shapely.geometry import box

from nrseabee.det_defaults import get_cfg_defaults


def initalize_odict(idict, output_dataset):
    odict = CN(init_dict={"mode": idict.mode,
                          "task": idict.task,
                          "dataset": idict.dataset
                          })
    odict.dataset.root = str(output_dataset)
    if "model" in idict:
        odict.model = CN()
        odict.model = idict.model

    return odict


def pre_process(idict, cfg, log_file=None, verbose=True):
    dataset = idict.dataset

    output_dataset = Path(cfg.DPATH_WORK) / "dataset"
    Path.mkdir(output_dataset, parents=True, exist_ok=True)
    output_image_path = output_dataset / "images"
    Path.mkdir(output_image_path, parents=True, exist_ok=True)

    annotations_provided = 'csv' in dataset.annotations

    dataset_root = Path(dataset.root)
    if annotations_provided:
        column_main_class = dataset.annotations.column_main_class
        columns_subtasks = dataset.annotations.columns_subtasks
        crs_annotations = dataset.annotations.crs  # The crs used in the annotations

    pixel_size_target = cfg.DATASET.PIXEL_SIZE

    tile_size = 90 * 32  # [pixels] The size of the tiles before the overlap part is added
    tile_expand = 512  # [pixels] How much we should expand the tile on each side [cf. overlap] before we send it to the model [Note: Must be < tile_size]
    patch_size = tile_size + 2 * tile_expand  # Size of the jpg sub-images saved to file

    main_class_0_blankout_min_size = 5  # [m^2] The minimum size of a "0" entry that should be blanked out

    # Define a new print function to allow such calls to be logged
    def _logprint(s):
        if log_file:
            log_file.write(f'[{datetime.datetime.now().strftime("%Y%m%d-%H%M%S")}] ' + s + '\n')
        if verbose:
            print(s, flush=True)

    _logprint(f'Started: {datetime.datetime.now().strftime("%Y%m%d-%H%M%S")}\n')

    if annotations_provided:
        # Read and convert annotations csv to a geopandas object
        fn_annotations = Path(dataset_root) / dataset.annotations.csv
        gdf = geopandas.read_file(fn_annotations)
        gdf = gdf[~gdf['filename'].eq('')]  # Filter out empty rows
        gdf['geometry'] = gdf['geom'].apply(wkb.loads)
        gdf = geopandas.GeoDataFrame(gdf, geometry='geometry')
        gdf.set_crs(crs_annotations, inplace=True)

        # Filter out all entries where "trainable" is not TRUE
        gdf = gdf[gdf['trainable'].str.upper() == 'TRUE']

        # Extract the larger polygons having column_main_class == "0" [used later for ignoring whole image patches]
        # Note: "0" hardcoded for now
        mask = gdf[gdf[column_main_class] == "0"]  # Create a "mask" of polygons where column_main_class is "0"
        mask['area'] = mask.to_crs('EPSG:32631').geometry.area  # Calculate area in a UTM zone projection
        mask_ignore = mask[mask['area'] > main_class_0_blankout_min_size]  # Keep only the larger polygons

        # Find which main classes and sub-task classes occur in our dataset
        if getattr(idict.dataset, "classes", None):
            all_main_class_labels = idict.dataset.classes
        else:
            all_main_class_labels = sorted(list(set(gdf[column_main_class])))
        all_subtask_labels = {col: sorted(list(set(gdf[col]))) for col in columns_subtasks}

        # Create coco dict and populate categories and sub-task categories
        coco = {
            'images': [],
            'annotations': [],
            'categories': [
                {"supercategory": "objekt", "id": i + 1, "name": str(all_main_class_labels[i])} for i in range(len(all_main_class_labels))],
            "info": {"description": f"TODO", "date_created": str(datetime.datetime.now())}
        }
        for col in columns_subtasks:
            vals = all_subtask_labels[col]
            coco['categories_' + col] = [{"id": i, "name": str(vals[i])} for i in range(len(vals))]  # Note: Starting from 0

        # Create mappings from labels found in the columns to ids used in the coco dict
        main_class_label_str_to_coco_id = {v: i+1 for i, v in enumerate(all_main_class_labels)}
        sub_class_label_str_to_coco_id = {}  # Dict in dict: '<column-name>' -> dict
        for col in columns_subtasks:
            label_str_to_coco_id = {v: i for i, v in enumerate(all_subtask_labels[col])}
            sub_class_label_str_to_coco_id[col] = label_str_to_coco_id

        image_filenames = sorted(list(set([fn for fn in gdf['filename']])))
    else:
        # Create coco dict WITHOUT annotations or categories, and extract filenames from test_filenames
        coco = {
            'images': [],
            "info": {"description": f"TODO", "date_created": str(datetime.datetime.now())}
        }
        image_filenames = sorted(list(dataset.test_filenames))

    fn_patch_to_transform = {}  # The newly-created filenames -> geo-transform
    fn_patch_to_image_id = {}  # The newly-created filenames -> coco image_id
    fn_to_list_of_fn_patches = {}  # Original filename -> list of newly-created sub-image filenames
    fn_to_crs = {}

    # Loop through each of the .tif images; re-sample and store (overlapping) patches to file in RGB jpg format
    image_id = 1
    for fn in image_filenames:
        fn_full = dataset_root / fn

        if image_id > 1e6:  # [For debugging purposes]
            break

        if not os.path.exists(fn_full):
            _logprint(f'WARNING: Cannot find {fn_full}. SKIPPING FILE.')
            continue

        if not fn_full.suffix == '.tif':
            _logprint(f'WARNING: Not a .tif file: {fn_full}. SKIPPING FILE.')
            continue

        # Open the image file and extract content
        with rasterio.open(fn_full) as src:
            _logprint(f' file: {fn_full}')
            _logprint(f' spatial sample rate: {src.res[0] * 1000} mm x {src.res[1] * 1000} mm')

            fn_to_crs[fn] = src.crs  # Store the crs of the image

            # Find the scaling factor needed for the re-sampling
            scale_factor_x = src.res[0] / pixel_size_target[0]
            scale_factor_y = src.res[1] / pixel_size_target[1]

            # Scale the image's geo-transform to make it fit the new, targeted sample rate
            transform_resampled = src.transform * rasterio.Affine.scale(1 / scale_factor_x, 1 / scale_factor_y)

            patch_w_raw = int(patch_size / scale_factor_x)
            patch_h_raw = int(patch_size / scale_factor_y)
            tile_w_raw = int(tile_size / scale_factor_x)
            tile_h_raw = int(tile_size / scale_factor_y)
            tile_expand_raw_x = int(tile_expand / scale_factor_x)
            tile_expand_raw_y = int(tile_expand / scale_factor_y)

            channel_map = {src.descriptions[i]: i+1 for i in range(src.count)}
            if 'red' not in channel_map:
                channel_map['red'] = 1
                channel_map['green'] = 2
                channel_map['blue'] = 3
                _logprint(' WARNING: red, green, blue not specified in descriptions; using the three first channels as RGB.')

            n_r = int(np.ceil(src.height / tile_h_raw))
            n_c = int(np.ceil(src.width / tile_w_raw))

            def read_with_padding(src, bands, col_off, row_off, width, height, pad_value=0):
                # Calculate valid window parameters
                col_off_valid = max(col_off, 0)
                row_off_valid = max(row_off, 0)
                if col_off < 0:
                    width = width + col_off
                if row_off < 0:
                    height = height + row_off
                width_valid = min(width, src.width - col_off_valid)
                height_valid = min(height, src.height - row_off_valid)

                # If alpha channel is available, read it as well
                if src.count > 3:
                    bands = bands + (4,)

                # Read the valid window
                window = Window(col_off=col_off_valid, row_off=row_off_valid, width=width_valid, height=height_valid)
                data = src.read(bands, window=window)

                # Pad the array if necessary
                pad_width = ((0, 0), (max(-row_off, 0), max(row_off + height - src.height, 0)), (max(-col_off, 0), max(col_off + width - src.width, 0)))
                data_padded = np.pad(data, pad_width, 'constant', constant_values=pad_value)

                return data_padded, src.window_bounds(window)

            # Loop through every tile
            for i_r in range(0, n_r):
                print(f' Doing tile row {i_r}/{n_r-2}')
                for i_c in range(0, n_c):
                    # Read the red, green and blue channels, expand (and possibly pad) them creating spatial overlap
                    padded_data, patch_bounds = read_with_padding(src, bands=(channel_map['red'], channel_map['green'], channel_map['blue']), col_off=i_c*tile_w_raw-tile_expand_raw_x, row_off=i_r*tile_h_raw-tile_expand_raw_y, width=patch_w_raw, height=patch_h_raw)

                    if src.count > 3:
                        no_value_mask = padded_data[-1, ...] == 0
                        if np.all(no_value_mask):  # TODO: Consider filtering on _ratio_ of blank pixels instead
                            _logprint(f' Skipping blank sub-image {fn} | ({i_r}_{i_c})')
                            continue
                        padded_data[:3, no_value_mask] = 0  # Set RGB to 0 where alpha is 0 ...
                        padded_data = padded_data[:3, ...]  # ... and then remove the alpha channel

                    # Check if the current tile is intersecting with larger polygons having column_main_class == "0"
                    if annotations_provided:
                        mask_ignore_current_image = mask_ignore[mask_ignore['filename'] == fn]
                        mask_ignore_current_image.geometry = mask_ignore_current_image.geometry.to_crs(src.crs)
                        intersects = mask_ignore_current_image.geometry.intersects(box(*patch_bounds))
                        if intersects.any():
                            _logprint(f' Skipping sub-image intersecting an ignore mask {fn} | ({i_r}_{i_c})')
                            continue

                    # Re-sample data to target sampling rate
                    img_crop = cv2.resize(np.transpose(padded_data, (1, 2, 0)), (patch_size, patch_size), interpolation=cv2.INTER_LINEAR)

                    fn_patch = re.sub("[^0-9a-zA-Z]+", '_', fn) + f"_{i_r}_{i_c}.jpg"  # "Safe" filename to string

                    if fn in fn_to_list_of_fn_patches:
                        fn_to_list_of_fn_patches[fn].append(fn_patch)
                    else:
                        fn_to_list_of_fn_patches[fn] = [fn_patch]

                    transform_patch = transform_resampled * rasterio.Affine.translation(i_c * tile_w_raw * scale_factor_x - tile_expand, i_r * tile_h_raw * scale_factor_y - tile_expand)
                    fn_patch_to_transform[fn_patch] = transform_patch

                    # Save the image patch as a separate jpg file, and store the accompanying geo-transform as well
                    fn_out = output_image_path / fn_patch
                    fn_transform_out = str(fn_out).replace('.jpg', '.jgw')
                    _logprint(f' saving {fn_out} and the accompanying .jgw')
                    Image.fromarray(img_crop).save(fn_out)
                    with open(fn_transform_out, 'w') as jgw_file:
                        a, b, c, d, e, f = transform_patch[:6]
                        jgw_file.write(f"{a:.8f}\n{d:.8f}\n{b:.8f}\n{e:.8f}\n{c:.8f}\n{f:.8f}\n")  # Format the parameters in the order specified for a world file

                    coco['images'].append({"id": image_id, "width": patch_size, "height": patch_size, "file_name": fn_patch})
                    fn_patch_to_image_id[fn_patch] = image_id
                    image_id += 1

    if annotations_provided:
        # Loop through each row (annotation/bbox), find sub-images it is visible in, and create the coco annotation elements
        ann_id = 1
        for d in gdf.itertuples():
            fn = d.filename

            if fn not in fn_to_list_of_fn_patches:
                _logprint(f'WARNING: {fn} not in fn_to_list_of_fn_patches; likely not a file in suitable format or contains masked pixels.')
                continue

            target_crs = fn_to_crs[fn]  # The crs of the image patch
            geometry_image_crs = geopandas.GeoSeries([d.geometry], crs=crs_annotations).to_crs(target_crs).iloc[0]

            # Loop through each of the sub-images/patches and see if the current box is in it
            for fn_patch in fn_to_list_of_fn_patches[fn]:

                # Get bbox in pixel coordinates based on the cached geo-transform extracted from the .tif file
                pixel_coords = rasterio.transform.rowcol(fn_patch_to_transform[fn_patch], geometry_image_crs.bounds[0::2], geometry_image_crs.bounds[1::2])
                r0 = np.min(pixel_coords[0])
                r1 = np.max(pixel_coords[0])
                c0 = np.min(pixel_coords[1])
                c1 = np.max(pixel_coords[1])

                # Skip boxes that are less than 10% inside the image patch
                x_min = np.maximum(c0, 0)
                y_min = np.maximum(r0, 0)
                x_max = np.minimum(c1, patch_size)
                y_max = np.minimum(r1, patch_size)
                if (x_min >= x_max) | (y_min >= y_max):  # If no intersection at all
                    continue
                intersection_rate = (x_max - x_min) * (y_max - y_min) / ((c1 - c0) * (r1 - r0))
                if intersection_rate < 0.1:
                    continue

                # Put information into a coco annotation element
                if getattr(d, column_main_class) not in main_class_label_str_to_coco_id:
                    _logprint(f'WARNING: {getattr(d, column_main_class)} not in main_class_label_str_to_coco_id (likely config-specified list of classes); skipping annotation.')
                    continue
                ann = {'id': ann_id,
                       'bbox': [float(v) for v in [c0, r0, c1 - c0, r1 - r0]],
                       'category_id': main_class_label_str_to_coco_id[getattr(d, column_main_class)],
                       'image_id': fn_patch_to_image_id[fn_patch]}
                for col in columns_subtasks:
                    ann[f'category_{col}_id'] = sub_class_label_str_to_coco_id[col][getattr(d, col)]

                coco['annotations'].append(ann)
                ann_id += 1

    # Write coco to file [before possible train/val splitting]
    fn_coco = output_dataset / 'mscoco_MULTITASK.json'
    with open(fn_coco, "w") as outfile:
        outfile.write(json.dumps(coco, indent=4))
    _logprint(f' Wrote {fn_coco}')

    # Split into train and validation set if 'val_filenames' in dataset is specified

    if getattr(dataset, 'val_filenames', None):

        def create_coco_subset(coco, filenames):
            ret = copy.deepcopy(coco)
            images = [im for im in ret['images'] if im['file_name'] in filenames]
            old_imageid_to_new_imageid = {im['id']: i + 1 for i, im in enumerate(images)}
            for im in images:
                im['id'] = old_imageid_to_new_imageid[im['id']]
            anns = [ann for ann in ret['annotations'] if ann['image_id'] in old_imageid_to_new_imageid.keys()]
            for ann in anns:
                ann['image_id'] = old_imageid_to_new_imageid[ann['image_id']]
            ret['images'] = images
            ret['annotations'] = anns
            return ret

        val_filenames = list(np.concatenate([fn_to_list_of_fn_patches[fn] for fn in dataset.val_filenames]))
        all_filenames = [im['file_name'] for im in coco['images']]
        train_filenames = list(set(all_filenames)-set(val_filenames))
        coco_train = create_coco_subset(coco, train_filenames)
        coco_val = create_coco_subset(coco, val_filenames)

        # Write train and val cocos to file
        fn_coco_train = output_dataset / 'mscoco_MULTITASK_TRAIN.json'
        with open(fn_coco_train, "w") as outfile:
            outfile.write(json.dumps(coco_train, indent=4))
        _logprint(f' Wrote {fn_coco_train}')
        fn_coco_val = output_dataset / 'mscoco_MULTITASK_VAL.json'
        with open(fn_coco_val, "w") as outfile:
            outfile.write(json.dumps(coco_val, indent=4))
        _logprint(f' Wrote {fn_coco_val}')
    else:
        fn_coco_train = fn_coco
        fn_coco_val = None

    # Specify and populate output dict
    odict = initalize_odict(idict, output_dataset)
    odict.dataset.tile_expand = tile_expand
    odict.dataset.train = CN()
    odict.dataset.train.dpaths_img = [str(output_image_path)]
    odict.dataset.train.fpaths_coco = [str(fn_coco_train)]
    odict.dataset.val = CN()
    odict.dataset.val.dpaths_img = [str(output_image_path)]
    odict.dataset.val.fpaths_coco = [str(fn_coco_val)]

    if idict.mode == 'test' or idict.mode == 'production':
        odict.dataset.test = CN()
        odict.dataset.test.dpaths_img = [str(output_image_path)]
        odict.dataset.test.fpaths_coco = [str(fn_coco)]

    odict.score_threshold = 0.1 if "score_threshold" not in idict else idict.score_threshold  # Set score_threshold even if not in test mode

    if annotations_provided:
        odict.dataset.classes = all_main_class_labels
        odict.dataset.multitask_category_id_names = [f'category_{col}_id' for col in columns_subtasks]
        odict.dataset.classes_subtasks = [f'categories_{col}:{",".join(all_subtask_labels[col])}' for col in columns_subtasks]

        if 'ignore_label_for_each_sub_task' in idict.dataset.annotations:
            ignore_label_for_each_sub_task = idict.dataset.annotations.ignore_label_for_each_sub_task
            odict.dataset.ignore_id_for_each_sub_task = [sub_class_label_str_to_coco_id[col][str(ignore_label_for_each_sub_task[i])] for i, col in enumerate(columns_subtasks)]  # Convert to the coco ids

        if 'sub_tasks_main_class_dependent' in idict.dataset.annotations:
            odict.dataset.sub_tasks_main_class_dependent = idict.dataset.annotations.sub_tasks_main_class_dependent

    # Store a listing of patch filenames to original filenames [Cf. post-processing; however, will there be a need for this?]
    fn_patch_to_org_filename = []
    for fn in fn_to_list_of_fn_patches:
        fn_patch_to_org_filename.extend([f'{fn_patch}::::{fn}' for fn_patch in fn_to_list_of_fn_patches[fn]])
    odict.dataset.fn_patch_to_org_filename = fn_patch_to_org_filename

    # Store a listing of filenames to crs [Cf. post-processing]
    odict.dataset.fn_to_crs = [f'{fn}::::{fn_to_crs[fn]}' for fn in fn_to_crs.keys()]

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

    # Create a log file and start the preprocessing
    Path.mkdir(Path(cfg.DPATH_WORK) / "dataset", parents=True, exist_ok=True)
    log_filename = Path(cfg.DPATH_WORK) / "dataset" / "LOG_preprocess.txt"
    with open(log_filename, 'w') as log_file:
        print('Created log file: {}'.format(log_filename))
        odict = pre_process(idict, cfg, log_file)

    output_dir = os.path.dirname(output) if not os.path.dirname(output) == '' else '.'
    os.makedirs(output_dir, exist_ok=True)
    if output is not None:
        with open(output, "w") as fid:
            fid.write(odict.dump())
