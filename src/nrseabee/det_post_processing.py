import rasterio
from pathlib import Path
from nrseabee.det_defaults import get_cfg_defaults
from yacs.config import CfgNode as CN
import click
import json
import pandas as pd
import geopandas as gpd
from shapely.geometry import box
from datetime import datetime


def georeference_output(dpath_result, idict, cfg):

    fn_input = dpath_result / "mscoco_pred.json"  # Note: Fixed coco input filename
    # fn_input = dpath_result / "mscoco_pred_MULTITASK.json"  # Note: Fixed coco input filename

    images_pth = Path(idict.dataset.root) / "images"

    crs_annotations = idict.dataset.annotations.crs  # The crs used in the annotations

    column_main_class = idict.dataset.annotations.column_main_class
    columns_subtasks = idict.dataset.annotations.columns_subtasks

    # Get a mapping from the patch-filenames to the original (.tif) filenames
    fn_patch_to_org_filename = {a[0]: a[1] for a in [a.split('::::') for a in idict.dataset.fn_patch_to_org_filename]}

    # Get the crs of each image
    fn_to_crs = {a[0]: a[1] for a in [a.split('::::') for a in idict.dataset.fn_to_crs]}

    # Specify output filenames; for now, use fixed out.csv and out.gpkg
    fn_out_csv = dpath_result / "out.csv"
    fn_out_gpkg = dpath_result / "out.gpkg"

    # Load the JSON file
    with open(fn_input, 'r') as f:
        data = json.load(f)

    # Create 'id' to name mappings
    im_id_to_fn = {im['id']: im['file_name'] for im in data['images']}
    cat_id_to_name = {cat['id']: cat['name'] for cat in data['categories']}
    coco_ids_to_name = {}
    subtasks = [key for key in data if key.startswith("categories_")]
    for c in subtasks:
        coco_ids_to_name[c] = {cat['id']: cat['name'] for cat in data[c]}

    df = None  # Will contain the combined dataframe for all the image files

    # Create a dictionary to store annotations for each image, and populate it
    annotations_by_image_id = {}
    for ann in data['annotations']:
        image_id = ann['image_id']
        if image_id not in annotations_by_image_id:
            annotations_by_image_id[image_id] = []
        annotations_by_image_id[image_id].append(ann)

    # Loop through each of the images (jpg patches), and process them in turn
    for im in data['images']:
        # Read the geo-transform from the accompanying world file (.jgw)
        with open(images_pth / im['file_name'].replace('.jpg', '.jgw'), 'r') as jgw_file:
            jgw_lines = jgw_file.readlines()
        a, d, b, e, c, f = [float(line.strip()) for line in jgw_lines]
        geotransform = rasterio.transform.Affine(a, b, c, d, e, f)

        if im['id'] not in annotations_by_image_id:
            continue

        # Create a panda dataframe from the annotations matching the current image id
        df_tmp = pd.DataFrame(annotations_by_image_id[im['id']])

        # Create a polygon geometry for each annotation using the bounding box coordinates and the file's geo-transform
        def create_polygon(row):
            x1, y1, w, h = row['bbox']
            x2 = x1 + w
            y2 = y1 + h
            minx, miny = rasterio.transform.xy(geotransform, y1, x1)
            maxx, maxy = rasterio.transform.xy(geotransform, y2, x2)
            return box(minx, miny, maxx, maxy)

        df_tmp['geom'] = df_tmp.apply(create_polygon, axis=1)

        fn = fn_patch_to_org_filename[im['file_name']]
        src_crs = fn_to_crs[fn]  # Get the crs of the original image
        df_tmp['geom'] = gpd.GeoSeries(df_tmp['geom'], crs=src_crs).to_crs(crs_annotations)

        # Add additional columns to the dataframe
        df_tmp['fileid'] = -1  # NOTE: This is a TODO item; a placeholder for now
        df_tmp['individualid'] = df_tmp['id']
        df_tmp['datetimereg'] = str(datetime.now().strftime('%Y-%m-%d %H:%M:%S'))  # SQL-formatted timestamp
        df_tmp['visibleonimage'] = True
        df_tmp['comment'] = ""
        df_tmp['modelversion'] = 1  # NOTE: This is a TODO item; a placeholder for now
        df_tmp['manuallyverified'] = False

        if df is None:
            df = df_tmp
        else:
            df = pd.concat([df, df_tmp], axis=0)

    # Convert "plain" panda frame to geo-panda, and set crs to that used in the annotations
    gdf = gpd.GeoDataFrame(df, geometry='geom', crs=crs_annotations)

    # Store the category "name" (NINA-provided code), and remove the coco-category ids from the table
    gdf[column_main_class] = gdf['category_id'].apply(lambda x: cat_id_to_name[x])
    gdf = gdf.drop(f'category_id', axis=1)
    for c in columns_subtasks:
        gdf[c] = gdf[f'category_{c}_id'].apply(lambda x: coco_ids_to_name[f'categories_{c}'][x])
    for c in columns_subtasks:
        gdf = gdf.drop(f'category_{c}_id', axis=1)

    # Remove the '_id' from the score variable names
    for c in columns_subtasks:
        gdf = gdf.rename(columns={f'score_category_{c}_id': f'score_{c}'})

    # Rename the main 'score' -> 'e.g. score_species'
    gdf = gdf.rename(columns={f'score': f'score_{column_main_class}'})

    # Replace image_id with image_filename, and map from patch-filename to the original (.tif) filename
    gdf['TEMP_image_filename'] = gdf['image_id'].apply(lambda x: fn_patch_to_org_filename[im_id_to_fn[x]])
    gdf = gdf.drop('image_id', axis=1)

    # Drop the original (possibly resampled) bbox coordinates
    gdf = gdf.drop('bbox', axis=1)

    # Store the data-frame in both csv and geo-package format
    gdf.to_csv(fn_out_csv, index=False, sep=';')
    gdf.to_file(fn_out_gpkg, driver='GPKG')
    print(f'wrote   {fn_out_csv}\n .. and {fn_out_gpkg}')


@click.command()
@click.argument("input", nargs=-1)
@click.option("--output", "-o", default=None,
              help="Filename to write output config")
@click.option("--config", "-c", default=None, multiple=True,
              type=click.Path(dir_okay=False))
@click.option("--model-id", "-m", help="Unique name for output model")
def cli(input, output, config, model_id):
    cfg = get_cfg_defaults()

    for c in config:
        cfg.merge_from_file(c)

    with open(input[0]) as fid:
        idict = CN.load_cfg(fid)
    for ifile in input[1:]:
        idict.merge_from_file(ifile)

    if model_id is None:
        model_id = idict.get("model", CN()).get("id")
    assert model_id is not None, "'model_id' is required"

    georeference_output(Path(idict.dpath_results), idict, cfg)

    if output is not None:
        with open(output, "w") as fid:
            fid.write(idict.dump())

