# %% LIB
'''
The default parameters for using the segmentation pipeline.
All parameters are defined here. Do not change or delete them unless you know what you are doing.
To usage, create/edit a separate .yaml file, which is a subset of the items listed in this file.
'''
from yacs.config import CfgNode as CN

from nrseabee.seg_constants import SEABEE_PRETRAINED_MSI_BAND_ORDER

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
_C.DPATH_PRETRAINED = "/nr/bamjo/projects/SeaBee/pretrained_models/"
_C.NAME_LEVELS = ["lev1_name", "lev2_name", "lev3_name"]
_C.CODE_LEVELS = ["lev1_code", "lev2_code", "lev3_code"]

_C.MINIO = CN()
_C.MINIO.USE = False
_C.MINIO.URL = "https://storage.seabee.sigma2.no"
_C.MINIO.BUCKET_MODELS = "models"
_C.MINIO.BUCKET_PRETRAINED = "models-pretrained"

_C.NUM_WORKERS = 2

# %% DATASET
_C.DATASET = CN()
_C.DATASET.IGNORE_INDEX = 255
_C.DATASET.WIN_SIZE = [5000, 5000]
_C.DATASET.PRODUCTION_TILE_STRIDE_FRACTION = 0.95  # stride as a fraction of tile size (1.0 = no overlap)
_C.DATASET.MAX_RES_DIFF = 2.0
# Normalization settings: "global_band_statistics" to use EDA-computed stats,
# or lists like [0,0,0] and [1,1,1] to use custom per-band mean/std
_C.DATASET.NORM_MEAN = "global_band_statistics"
_C.DATASET.NORM_STD = "global_band_statistics"

VALID_MODEL_NAMES = ("unet", "deeplab", "ddcm", "thor")

# %% MODEL
_C.MODEL = CN()
_C.MODEL.ID = None
_C.MODEL.NAME = "unet"  # one of VALID_MODEL_NAMES
_C.MODEL.BACKBONE = "resnet50"
_C.MODEL.LOAD_CHECKPOINT = "segmentation/MSI_UNET"
# Other supported values: "segmentation/RGB_UNET", "imagenet", "thor", "none".
# "thor" loads the native pretrained weights matching MODEL.THOR.BACKBONE.
_C.MODEL.BAND_ORDER = list(SEABEE_PRETRAINED_MSI_BAND_ORDER)
_C.MODEL.LOSS = "yolo_marginal_l1"  # "combo"
# Band layout the model consumes; preproc permutes every source raster to
# this order before writing memmaps.
_C.MODEL.USE_L1_REGION_LOSS = True
_C.MODEL.USE_MULTI_TARG = False

_C.MODEL.THOR = CN()
_C.MODEL.THOR.DECODER = "MLPDecoder"  # any name in TERRATORCH_DECODER_REGISTRY
_C.MODEL.THOR.BACKBONE = "thor_v1_tiny"
_C.MODEL.THOR.BANDS = ["NIR_BROAD", "RED_EDGE_1", "RED", "GREEN", "BLUE"]
_C.MODEL.THOR.GROUND_COVER = 2880
_C.MODEL.THOR.PATCH_SIZE = 4
_C.MODEL.THOR.MERGE_METHOD = "mean"
_C.MODEL.THOR.OUT_INDICES = [-1]
# Passed as the decoder's `channels` argument when non-empty. UNetDecoder
# requires one entry per pyramid level, e.g. [512, 256, 128, 64].
_C.MODEL.THOR.DECODER_CHANNELS = []
# Neck names from TERRATORCH_NECK_REGISTRY inserted between backbone and
# decoder. Pyramid decoders (UNetDecoder) need exactly 4 OUT_INDICES plus
# ["LearnedInterpolateToPyramidal"].
_C.MODEL.THOR.NECKS = []

# %% TRAIN
_C.TRAIN = CN()
_C.TRAIN.DEVICE = "cuda:0"  # "cuda:0", if torch.cuda.is_available() else "cpu"
_C.TRAIN.SEEDS = 1
_C.TRAIN.DETERMINISTIC = False
_C.TRAIN.SIZE = [448, 448]
_C.TRAIN.N_SAMPLES = 5000
_C.TRAIN.BATCH_SIZE_PER_GPU = 6
_C.TRAIN.MAX_EPOCH = 8  # max_iter = 8*(N_SAMPLES/BATCH_SIZE_PER_GPU) # Note: 

_C.TRAIN.LR = 6.0104076e-5
_C.TRAIN.LR_MIN = 0.0  # cosine annealing floor; use e.g. 1e-7 to avoid zero LR at the last iteration
_C.TRAIN.WEIGHT_DECAY = 2e-5

_C.TRAIN.PRINT_FREQ = 400
_C.TRAIN.SAVE_FREQ = 0.3  # e.g. saves the model every 0.4*1000 (1000 iters per epoch) = 250 iterations
_C.TRAIN.CACHE = True
_C.TRAIN.SAMPLE_SUBAREA_BY = "uniform"  # "uniform". # Note: only "uniform" has been tested.

# %% VAL
_C.VAL = CN()
_C.VAL.SIZE = [448, 448]
_C.VAL.STRIDE = 100
_C.VAL.N_SAMPLES = 1000
_C.VAL.BATCH_SIZE_PER_GPU = 6
_C.VAL.CACHE = True
_C.VAL.FULL_VALIDATION_SET = False  # if True, tile full validation images instead of random crops
_C.VAL.AUROC_N_THRESHOLDS = 256  # number of threshold bins used by torchmetrics AUROC

# %% TEST
_C.TEST = CN()
_C.TEST.DEVICE = "cuda:0"
_C.TEST.SIZE = [448, 448]
_C.TEST.STRIDE = 348
_C.TEST.N_SAMPLES = 1000
_C.TEST.TTA = True                # test-time augmentation: original + v-flip + h-flip
_C.TEST.BATCH_SIZE_PER_GPU = 6    # tiles per forward pass; GPU batch = ×3 when TTA=True
_C.TEST.SEEDS = 1
_C.TEST.DETERMINISTIC = False
_C.TEST.MODEL_SELECTION_METRIC = "acc"  # "acc", "iou", "auroc"

# %% PRODUCTION
_C.PRODUCTION = CN()
_C.PRODUCTION.EXPORT_SOFTMAX_SCORES_LEVEL1 = False


def get_cfg_defaults():
    return _C.clone()


# Maps hierarchy level name to code length (level_1 = 2 chars, level_2 = 4, level_3 = 6)
CLASS_CODE_LENGTHS_HIERARCHICAL = {"level_1": 2, "level_2": 4, "level_3": 6}

MODEL_SELECTION_METRICS = ("acc", "iou", "auroc")

# Canonical list of evaluation metrics produced by seg_05_test.py.
EVAL_METRICS = ("accuracy", "weighted_f1", "macro_f1", "pA", "mA", "mIoU", "fIU")
