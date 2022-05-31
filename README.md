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

(For me, it's torch 1.9.1+cu111, but if torch 1.9.1+cu111 is not found by pip, it can be installed using: pip install torch==1.9.1+cu111 torchvision==0.10.1+cu111 -f https://download.pytorch.org/whl/cu111/torch_stable.html)

## Usage
0. Check out config.yaml and make changes according to your experiment.

1. All common images and GTs will be saved to cfg.DATASET.DPATH\_IMG and cfg.DATASET.DPATH\_GT as set in config.yaml. The images will be kept as tiff, but the GT will be saved as png (uint8).
	- Edit DPATH\_IMG and DPATH\_GT in seg\_01\_prepare.py to where the raw images and GTs are.
	- Run
	```
	python seg_01_prepare.py
	```

2. The computed EDA will be saved to cfg.DPATH\_SAVE/summary.csv. Change "cfg.DPATH\_SAVE"in config.yaml if needed
	```
	python seg_02_EDA.py -bands 1 2 3 -yaml config.yaml --show_random
	```

3. Create list\_test/train/val.txt from summary.csv.
	```
	python seg_03_makeLists.py -yaml config.yaml -test_ids 0 5 -val_ids 2
	```

4. Train: Currently support "deeplab", "unet", "ddcm", with backbone "resnet50", "resnet34", "resnet18", "resnet101"
	Each experiment will automatically create a subfolder under cfg.DPATH_SAVE, using the timestamp. The models and the results will all be saved in that directory. A yaml file for the configurations used in training will also be saved for reference.
	```
	python seg_04_train.py -yaml config.yaml
	```

5. Predict & evaluate
	Run the model on images found in list_test.txt. If --eval is used, then segmentation evaluation metrics will be calculated and stored as score_main.csv, score_classAcc.csv, score_classIU.csv in the same folder as the model. The configuration yaml will be found and used automatically given the path to the model.
	All predictions will be saved to a new folder "result" under where the model is.
	```
	python seg_05_test.py -model ./output/your_experiment_time/model_best.pth --eval --show
	```

## Docker

Use docker/docker_build.sh to build the software as a docker image.

TODO:
- complete doc in config\_defaults.py
- fix score errors when there are empty classes.
- expand backbones
