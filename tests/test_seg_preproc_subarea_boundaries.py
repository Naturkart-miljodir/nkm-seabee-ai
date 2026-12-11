"""Ensure rectangular crops do not expose neighboring subareas."""

import geopandas
import numpy
import pytest
import rasterio
from rasterio.features import rasterize
from rasterio.transform import from_origin
from shapely.geometry import Polygon
from yacs.config import CfgNode

from nrseabee.seg_defaults import get_cfg_defaults
from nrseabee.seg_pre_processing import pre_process_annotation


@pytest.mark.parametrize('training_subarea_id', [0, 2])
def test_preprocessing_masks_images_and_labels_outside_subarea(tmp_path, training_subarea_id):
    coordinate_system = 'EPSG:32632'
    image_transform = from_origin(0, 4, 1, 1)
    image_path = tmp_path / 'image.tif'
    with rasterio.open(image_path, 'w', driver='GTiff', width=4, height=4,
                       count=3, dtype='uint8', crs=coordinate_system,
                       transform=image_transform, nodata=0) as raster:
        raster.write(numpy.full((3, 4, 4), 100, dtype=numpy.uint8))

    training_polygon = Polygon([(0, 0), (4, 0), (0, 4)])
    test_polygon = Polygon([(4, 4), (4, 0), (0, 4)])
    annotation_path = tmp_path / 'annotations.gpkg'
    subareas = geopandas.GeoDataFrame({'subarea_id': [training_subarea_id, 5]},
        geometry=[training_polygon, test_polygon], crs=coordinate_system)
    subareas.to_file(annotation_path, layer='survey_subareas', driver='GPKG')
    annotations = geopandas.GeoDataFrame({
        'lev1_name': ['ALGAE', 'ROCK'], 'lev1_code': [10, 18],
        'lev2_name': ['BROWN', 'BEDROCK'], 'lev2_code': [1010, 1810],
        'lev3_name': ['FUCVE', 'BEDROCK'], 'lev3_code': [101019, 181010],
    }, geometry=[training_polygon, test_polygon], crs=coordinate_system)
    annotations.to_file(annotation_path, layer='survey_annotation_v1-2', driver='GPKG')
    inputs = CfgNode({
        'mode': 'train', 'task': 'segmentation',
        'model': {'classifier_type': 'hierarchical'},
        'dataset': {
            'area_attr': 'subareas', 'annotation_version': 'v1-2',
            'datasets': {'survey': {
                'root': str(tmp_path), 'annotations': 'annotations.gpkg',
                'band_order': ['RED', 'GREEN', 'BLUE'],
                'test_areas': [5], 'val_areas': [],
                'images': {'image_1': {'image_path': 'image.tif'}},
            }},
        },
    })
    settings = get_cfg_defaults()
    settings.DPATH_WORK = str(tmp_path / 'work')
    settings.MODEL.BAND_ORDER = ['RED', 'GREEN', 'BLUE']
    output = pre_process_annotation(inputs, settings)

    for subarea_id, polygon, expected_code in [
        (training_subarea_id, training_polygon, 101019), (5, test_polygon, 181010),
    ]:
        area = output.dataset.images[f'survey_area_{subarea_id}']
        image = numpy.memmap(area.mmap_path, mode='r', dtype=numpy.float32, shape=(3, 4, 4))
        labels = numpy.memmap(area.mmap_annotation_path, mode='r', dtype=numpy.uint8, shape=(4, 4))
        inside = rasterize([(polygon, 1)], out_shape=(4, 4), transform=image_transform,
                           fill=0, dtype='uint8').astype(bool)
        assert inside.any() and (~inside).any()
        assert numpy.all(image[:, inside] == 100)
        assert numpy.all(image[:, ~inside] == 0)
        assert numpy.all(labels[~inside] == settings.DATASET.IGNORE_INDEX)
        observed_codes = {output.dataset.codes[int(class_index)] for class_index in numpy.unique(labels[inside])}
        assert observed_codes == {expected_code}
