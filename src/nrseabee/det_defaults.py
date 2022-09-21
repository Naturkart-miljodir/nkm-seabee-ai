# %% LIB 
'''
The default parameters for using the detection pipeline.
All parameters are defined here. Do not change or delete them unless you know what you are doing.
To usage, create/edit a separate .yaml file, which is a subset of the items listed in this file.
'''
from yacs.config import CfgNode as CN

_C = CN()

# %% DATASET
_C.DATASET = CN()
_C.DATASET.TRAIN = CN()
_C.DATASET.TRAIN.DPATHS_IMG = ["/home/yil/Data/seabee/20201013_nina/ORG/"]
_C.DATASET.TRAIN.FPATHS_COCO = ["/home/yil/Data/seabee/20201013_nina/COCO/coco_remapped.json"]
_C.DATASET.VAL = CN()
_C.DATASET.VAL.DPATHS_IMG = ["/home/yil/Data/seabee/20201013_nina/ORG/"]
_C.DATASET.VAL.FPATHS_COCO = ["/home/yil/Data/seabee/20201013_nina/COCO/coco_remapped.json"]
_C.DATASET.TEST = CN()
_C.DATASET.TEST.DPATHS_IMG = ["/home/yil/Data/seabee/20201013_nina/ORG/"]
_C.DATASET.TEST.FPATHS_COCO = ["/home/yil/Data/seabee/20201013_nina/COCO/coco_remapped.json"]

_C.DPATH_SAVE = "/home/yil/Data/seabee/20201013_nina/output/"#main output folder. A subsolder will be created for each experiment using timestamp under this path
_C.DATASET.CLASSES = ["place_holder"] # catId needs to start from 1

_C.NUM_WORKERS = 2
_C.PRINT_FREQ = 0.25 # e.g. print loss every (0.25*1000 (if 1000 iters per epoch)=250) iters

# %% MODEL
_C.MODEL = CN()
_C.MODEL.NAME = "FasterRCNN"
_C.MODEL.BACKBONE = "resnet50"
_C.MODEL.PRETRAINED = True # pretrained on ImageNet

# %% TRAIN
_C.TRAIN = CN()
_C.TRAIN.DEVICE = "cuda:0"# if torch.cuda.is_available() else "cpu"
_C.TRAIN.SEEDS = 1
_C.TRAIN.PRE_NORM = False# model does it internally
_C.TRAIN.AUG = True # False
_C.TRAIN.SIZE = [960, 960]# h, w
_C.TRAIN.N_SAMPLES = 1000# samples per epoch
_C.TRAIN.BS = 8 # batchsize
_C.TRAIN.MAX_EPOCH = 8
_C.TRAIN.OPT = "SGD"# ADAMW, SGD_nesterov
_C.TRAIN.MOMENTUM = 0.9 # optimizer
_C.TRAIN.WEIGHT_DECAY = 1e-4# optimizer
_C.TRAIN.LR = 0.002
_C.TRAIN.LR_MIN = 2e-6
_C.TRAIN.LR_SCHEDULER = "lambda"#"MultiplicativeLR"#"CyclicLR"#"lambda"#cosineannealinglr, StepLR
_C.TRAIN.SAVE_FREQ = 0.4 #e.g. saves the model every 0.4*1000 (1000 iters per epoch) = 400 iterations

# %% VAL
_C.VAL = CN()
_C.VAL.PRE_NORM = False
_C.VAL.AUG = True # False
_C.VAL.SIZE = [960, 960]
_C.VAL.STRIDE = 400
_C.VAL.N_SAMPLES = 100
_C.VAL.BS = 8
_C.VAL.THRSH = 0.2
_C.VAL.N_FREQ = 1 # use 1 if every epoch, >1 if large epochs

# %% TEST
_C.TEST = CN()
_C.TEST.PRE_NORM = False
_C.TEST.AUG = False
_C.TEST.SIZE = [960, 960]
_C.TEST.STRIDE = 400
_C.TEST.N_SAMPLES = 200
_C.TEST.BS = 8
_C.TEST.THRSH = 0.2


def get_cfg_defaults():
    return _C.clone()
