## Preparation
**1. Prerequisites**
python >= 3.8

Test environment:
   - torch 1.12.0+cu113
   - torchvision 0.13.0+cu113
   - cuda 11.7

**2. Setup**

a. Clone the repository and create an virtual environment in it.
   ```sh
   git clone https://github.com/NorskRegnesentral/SeaBee
   cd SeaBee/src/nrseabee
   python3 -m venv env
   source env/bin/activate
   pip install wheel
   ```
b. If you already have pytorch ready, skip this step. Otherwise, install Pytorch according to your cuda version. If unsure about which cuda version is installed, run:
   ```sh
   nvidia-smi
   ```
Find the version number then install the compatible torch. Check out [here](https://pytorch.org/get-started/previous-versions/).

c. Install the rest of the libraries.
   ```sh
   pip install -r requirements.txt
   ```

## <u>Pipeline: segmentation</u>
### Dataset
The dataset used for the current development (as per 09/2022) can be found at:
   ```
   U:\jodata9\pro\seabee\data\2020_niva_frisk_oslofjord\raster\resampled_5cm\training_data
   ```

The training parameters are set by a config file. The defaults are defined in `seg_defaults.py`. An example config file is available as config.yaml, which can be modified for your experiment.

### Preparation
Edit `DPATH_IMG` and `DPATH_GT` in `seg_01_prepare.py` to where the raw images and GTs are. Run
   ```
   python seg_01_prepare.py
   ```
This script will prepare the images and GTs to cfg.DATASET.DPATH\_IMG and cfg.DATASET.DPATH\_GT as set in config.yaml. The images will be kept as tiff, but the GT will be saved as png (uint8).

`seg_02_EDA.py` will perform explanatory data analysis, such as class distribution, and run some quality check of the data by visualization. The EDA report will be saved as `cfg.DPATH_SAVE/summary.csv`. 

   ```
   python seg_02_EDA.py --bands 1 2 3 --config config_seg.yaml --show_random
   ```

`seg_03_makeLists.py` creates `list_test/train/val.txt` which lists the files used for training, validation and test. You can make your own list and point to them in the training script. This script is only an example made for this `2020_niva_frisk_oslofjord` dataset.

   ```
   python seg_03_makeLists.py --config config.yaml --test_ids 0 5 --val_ids 2
   ```

### Train
Currently the pipeline supports "Deeplabv3+", "UNET", "DDCM", with backbone "resnet50", "resnet34", "resnet18", "resnet101".

Check out `./config_seg.yaml` and ensure that the paths to the images and annotations are correctly set. As an example, you can use this by:

   ```
   python seg_04_train.py --config config_seg.yaml
   ```

Each experiment will automatically create a subfolder under `cfg.DPATH_SAVE`, using the timestamp. The models and the results will all be saved in that directory. A yaml file for the configurations used in training will also be saved for reference.

### Inference & Evaluation
Run the model on images found in `list_test.txt`. If --eval is used, then segmentation evaluation metrics will be calculated and stored as `score_main.csv`, `score_classAcc.csv`, `score_classIU.csv` in the same folder as the model. The configuration yaml will be found and used automatically given the path to the model.  All predictions will be saved to a new folder "result" under where the model is.
   ```
   python seg_05_test.py --model ./output/your_experiment_time/model_best.pth --eval --show
   ```

## <u>Pipeline: detection</u>
### Dataset
The dataset used for the current development (as per 09/2022) can be found at:
	```
	U:\jodata9\pro\seabee\data\treningsdata-nina20201013
	```
The COCO annotation file for this dataset can be found at:
	```
	J:\pro\SeaBee\usr\yiliu\20201013_nina\COCO\coco_remapped.json
	```

N.B. 
- Make sure the category names and ids are consistent across all annotation files.
- The path arguments in using the scripts need to be absolute. Avoid using `~/`

### Train
As the segmentation pipeline, the training parameters are controlled by a yaml file. All parameters are defined in the `det_default.py`. 

As an example, the config yaml file for the current model can be found at: `J:\pro\SeaBee\usr\yiliu\20201013_nina\output`.

To start training, first check out `det_defaults.py` for explanation of each paramenter. Then make the changes necessary for your own experiment. You can either make a copy of the example yaml file or use it directly.o

Check out `./config_det.yaml` and ensure that the paths are correctly set. As an example, you can use this by:

   ```sh
   python det_train.py -yaml=config_det.yaml
   ```

Each experiment will automatically create a subfolder under `cfg.DPATH_SAVE`, using the timestamp. The models and the results will all be saved in that directory. A yaml file for the configurations used in training will also be saved for reference.

### Inference
**Option 1**:
If you have a ground truth dataset available and want to make predictions for all files in that dataset for evalution, use:

   ```
   python det_predict_testset.py -model=/output/date/model_best.pth -thrsh=0.5
   ```
This script read the yaml file in the model folder and locate the test set specified in `cfg.DATASET.TEST.DPATHS_IMG, cfg.DATASET.TEST.FPATHS_COCO` in that yaml file. The script currently only read the first item in that list, unlike the `TRAIN` and `VAL` which supports merging multiple datasets. The thrsh parameter is optional with a default value of 0.5.

For large images, the script makes inference on smaller crops and merge the result back to the original image size. The crop size is controlled by `cfg.TEST.SIZE` in the yaml file from the input model directory.

The output is, for example, `result_0.5.json` for a threshold value of 0.5 in the same fold as the input model.

**Option 2**:
If you want to do an early QC, or you don't have any ground truth, you can use this script for running prediction on a given image:
   ```
   python det_predict_1_image.py -model=/output/date/model_best.pth -thrsh=0.5
   ```
The output is, `*_0.5.json` for a threshold value of 0.5 in the same fold as the input model, where * is the name of the image.

### Evaluation
This utility script will calculate the precision and recall scores and save them to the same folder as cocoDT as `score_*.txt`, as well as print per-class scores to screen. Check out more options by using `-h` flag first. 
   ```
   python ./utils/util_COCOeval.py -cocoGT=/path/cocoGT.json -cocoDT=/path/cocoDT.json 
   ```
<!--E.g. ` python ./utils/util_COCOeval.py -cocoGT=/home/yil/Data/seabee/20201013_nina/COCO/coco_remapped.json -cocoDT=/home/yil/Data/seabee/20201013_nina/output/2022-07-22-1100/result_0.5.json`-->

