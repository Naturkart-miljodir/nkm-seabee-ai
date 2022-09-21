# SeaBee

A config based semantic segmentation AI system for drone-based Norwegian coastal mapping
<!--1. copy pretrained models to a local directory where you want to keep them for reuse, for example /home/name/base_models/-->
<!--2. Edit ./model/backbone_resnet.py, and go to Line 23, change "model_paths" according to the directory where those resnet models are-->

## Setup

The "setuptools" library is used to create an installable package which may be installed in a virtual environment like this:

```
python3 -m venv env
source env/bin/activate
pip install -e .
```

For torch one should check which version to install according to the compatible cuda verison, and install separately.

## Docker

Use docker/docker_build.sh to build the software as a docker image.

TODO:
- complete doc in config\_defaults.py
- fix score errors when there are empty classes.
- expand backbones
