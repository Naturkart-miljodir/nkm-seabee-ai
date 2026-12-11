import numpy as np
import pytest
from yacs.config import CfgNode


@pytest.fixture
def write_segmentation_area(tmp_path):
    """Write channel-first image data and labels in the pipeline's memmap format."""
    def write_area(name, image, labels):
        image_path = tmp_path / f"{name}.dat"
        label_directory = tmp_path / "labels"
        label_directory.mkdir(exist_ok=True)
        label_path = label_directory / f"{name}.dat"
        np.asarray(image, dtype=np.float32).tofile(image_path)
        np.asarray(labels, dtype=np.uint8).tofile(label_path)
        return CfgNode({
            "height": labels.shape[0], "width": labels.shape[1],
            "mmap_path": str(image_path), "mmap_annotation_path": str(label_path),
        })

    return write_area


@pytest.fixture
def hierarchical_inputs(write_segmentation_area):
    class_indices = np.indices((24, 24)).sum(axis=0) % 2
    image = np.stack([class_indices + 1, class_indices + 10])
    labels = (class_indices + 4).astype(np.uint8)
    labels[10, 10] = 255
    return CfgNode({
        "task": "segmentation", "mode": "train",
        "model": {"id": "synthetic", "network": "unet", "classifier_type": "hierarchical"},
        "dataset": {
            "n_bands": 2, "band_order": ["RED", "NIR"],
            "codes": [10, 20, 1001, 2001, 100101, 200101],
            "classes": ["first", "second", "first child", "second child", "first leaf", "second leaf"],
            "class_definition_file": None,
            "images": {
                name: write_segmentation_area(name, image, labels)
                for name in ("train", "validation", "test")
            },
            "val_areas": ["validation"], "test_areas": ["test"],
        },
    })
