# %% LIB 
# ref: 
# https://github.com/CSAILVision/semantic-segmentation-pytorch/blob/master/mit_semseg/config/defaults.py
# https://github.com/rbgirshick/yacs
from yacs.config import CfgNode as CN

# import numpy as np
# import matplotlib.colors as mcolors
# import seaborn as sns

_C = CN()

_C.DPATH_SAVE = "./output/"#main output folder. A subsolder will be created for each experiment using timestamp
_C.LIST_TRAIN = "list_train.txt"
_C.LIST_VAL ="list_val.txt"
_C.LIST_TEST ="list_test.txt"

_C.NUM_WORKERS = 2

# %% DATASET
_C.DATASET = CN()

_C.DATASET.DPATH_ORG_IMG = ""
_C.DATASET.DPATH_ORG_GT = ""
_C.DATASET.DPATH_IMG = "/home/yil/Data/seabee/oslofjord/images/"
_C.DATASET.DPATH_GT = "/home/yil/Data/seabee/oslofjord/gts/"

_C.DATASET.CLASSES = ["Other", "No data", "Brown algae", "Green algae", "Red algae", "Eelgrass", "Rock", "Sand", "Lichen", "Lichen2", "Vegetation", "Beach"]
_C.DATASET.COLORS = ["lightcyan", "black", "tan", "lawngreen", "red", "none", "lightgrey", "gold", "magenta", "none", "mediumseagreen", "orange"]
# _C.DATASET.CLASSES = ["No data", "Background", "Green algae", "Red algae", "Rock", "Sand", "Lichen", "Vegetation", "Beach"]
# _C.DATASET.COLORS = ["black", "tan", "lawngreen", "red", "lightgrey", "gold", "magenta", "mediumseagreen", "orange"]
_C.DATASET.KEYS = [_ for _ in range(len(_C.DATASET.CLASSES))]
# _C.DATASET.CMAP = mcolors.ListedColormap()
assert len(_C.DATASET.CLASSES) == len(_C.DATASET.COLORS), "Length of labels, keys and colors are not the same"
_C.DATASET.IGNORE_INDEX = None

# CMAP has to be created in plot function, Invalid type for CfgNode
# _C.DATASET.CMAP = mcolors.ListedColormap()
# dict_anno = {label: {"key": key, "color": color} for label, key, color in zip(_C.DATASET.CLASSES, _C.DATASET.KEYS, _C.DATASET.COLORS)}

# %% MODEL
_C.MODEL = CN()
_C.MODEL.NAME = "ddcm"#"deeplab", "unet"
_C.MODEL.BACKBONE = "resnet50"
_C.MODEL.PRETRAINED = True

# %% TRAIN
_C.TRAIN = CN()
_C.TRAIN.DEVICE = "cuda:1"# "cuda:0", if torch.cuda.is_available() else "cpu"
_C.TRAIN.SEEDS = 1
_C.TRAIN.PRE_NORM = True
_C.TRAIN.BANDS = [1,2,3,7]
_C.TRAIN.SIZE = [448, 448]
_C.TRAIN.N_SAMPLES = 5000
_C.TRAIN.BATCH_SIZE_PER_GPU = 6
_C.TRAIN.MAX_EPOCH = 8# max_iter = 8*(5000/6)

# _C.TRAIN.LR = 8.5e-5 / np.sqrt(2)
_C.TRAIN.LR = 6.0104076e-5
_C.TRAIN.STEPS = 2
_C.TRAIN.GAMMA = 0.8# lr = lr * (gamma ^ epoch//steps)
_C.TRAIN.LR_DECAY = 0.9
# _C.TRAIN.MAX_ITER = 1e8
_C.TRAIN.WEIGHT_DECAY = 2e-5
# _C.TRAIN.MOMENTUM = 0.9

_C.TRAIN.PRINT_FREQ = 400
_C.TRAIN.SAVE_FREQ = 0.3
# _C.TRAIN.SAVE_PRED = True

# %% VAL
_C.VAL = CN()
_C.VAL.PRE_NORM = True
_C.VAL.BANDS = [1,2,3,7]
_C.VAL.SIZE = [448, 448]
_C.VAL.STRIDE = 100
_C.VAL.N_SAMPLES = 1000
_C.VAL.BATCH_SIZE_PER_GPU = 6

# %% TEST
_C.TEST = CN()
_C.TEST.PRE_NORM = True
_C.TEST.BANDS = [1,2,3,7]
_C.TEST.SIZE = [448, 448]
_C.TEST.STRIDE = 100
_C.TEST.N_SAMPLES = 1000
_C.TEST.BATCH_SIZE_PER_GPU = 6

# %% TEST
# _C.TEST = CN()
# _C.TEST.PRE_NORM = False

def get_cfg_defaults():
    return _C.clone()


