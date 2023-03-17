# %% LIB
'''
The default parameters for using the segmentation pipeline.
All parameters are defined here. Do not change or delete them unless you know what you are doing.
To usage, create/edit a separate .yaml file, which is a subset of the items listed in this file.
'''
from yacs.config import CfgNode as CN

_C = CN()

# This is deprecated. Use one of the other DPATH_*
_C.DPATH_SAVE = "/output"

# Temporary directory for files with livespan less than script
_C.DPATH_TMP = "/tmp"
# Directory for files with livespan equal to process chain
_C.DPATH_WORK = "/work"
# Directory for DL model parameters
_C.DPATH_MODELS = "/models"
# Directory for final results
_C.DPATH_RESULTS = "/results"
# Directory for pretrained models
_C.DPATH_PRETRAINED = "/nr/samba/jo/pro/SeaBee/pretrained_models/segmentation/"

_C.NUM_WORKERS = 2

# %% DATASET
_C.DATASET = CN()
_C.DATASET.BANDS = [1, 2, 3]
_C.DATASET.CLASSES = ["Other", "No data", "Brown algae", "Green algae", "Red algae", "Eelgrass", "Rock", "Sand", "Lichen", "Lichen2", "Vegetation", "Beach"]
_C.DATASET.COLORS = ["lightcyan", "black", "tan", "lawngreen", "red", "none", "lightgrey", "gold", "magenta", "none", "mediumseagreen", "orange"] # check out matplotlib for alternative colors
_C.DATASET.KEYS = [_ for _ in range(len(_C.DATASET.CLASSES))]
assert len(_C.DATASET.CLASSES) == len(_C.DATASET.COLORS), "Length of labels, keys and colors are not the same"
_C.DATASET.IGNORE_INDEX = 255
_C.DATASET.NAME = None

# %% MODEL
_C.MODEL = CN()
_C.MODEL.ID = None
_C.MODEL.NAME = "unet"  # "ddcm"#"deeplab", "unet"
_C.MODEL.BACKBONE = "resnet50"
_C.MODEL.PRETRAINED = True

# %% EDA
_C.EDA = CN()
_C.EDA.SHOW_RANDOM = False
_C.EDA.PLOT_HISTS = False


# %% TRAIN
_C.TRAIN = CN()
_C.TRAIN.DEVICE = "cuda:1"  # "cuda:0", if torch.cuda.is_available() else "cpu"
_C.TRAIN.SEEDS = 1
_C.TRAIN.PRE_NORM = True
_C.TRAIN.BANDS = [1, 2, 3, 4, 5]
_C.TRAIN.SIZE = [448, 448]
_C.TRAIN.MAX_EPOCH = 8  # max_iter = 8*(5000/6)
_C.TRAIN.N_SAMPLES = 5000
_C.TRAIN.BATCH_SIZE_PER_GPU = 6

_C.TRAIN.LR = 6.0104076e-5
_C.TRAIN.STEPS = 2
_C.TRAIN.GAMMA = 0.8  # lr = lr * (gamma ^ epoch//steps)
_C.TRAIN.LR_DECAY = 0.9
_C.TRAIN.WEIGHT_DECAY = 2e-5

_C.TRAIN.PRINT_FREQ = 400
_C.TRAIN.SAVE_FREQ = 0.3  # e.g. saves the model every 0.4*1000 (1000 iters per epoch) = 250 iterations
_C.TRAIN.CACHE = True

# %% VAL
_C.VAL = CN()
_C.VAL.PRE_NORM = True
_C.VAL.BANDS = [1, 2, 3, 4, 5]
_C.VAL.SIZE = [448, 448]
_C.VAL.STRIDE = 100
_C.VAL.N_SAMPLES = 1000
_C.VAL.BATCH_SIZE_PER_GPU = 6
_C.VAL.CACHE = True

# %% TEST
_C.TEST = CN()
_C.TEST.EVAL = False
_C.TEST.SHOW = False
_C.TEST.DEVICE = "cuda:1"
_C.TEST.PRE_NORM = True
_C.TEST.BANDS = [1, 2, 3, 4, 5]
_C.TEST.SIZE = [448, 448]
_C.TEST.STRIDE = 348
_C.TEST.N_SAMPLES = 1000
_C.TEST.BATCH_SIZE_PER_GPU = 10


def get_cfg_defaults():
    return _C.clone()
