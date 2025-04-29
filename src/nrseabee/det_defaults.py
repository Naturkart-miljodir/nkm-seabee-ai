# %% LIB 
'''
The default parameters for using the detection pipeline.
All parameters are defined here. Do not change or delete them unless you know what you are doing.
Usage: create/edit a separate .yaml file, which is a subset of the items listed in this file.
'''
from yacs.config import CfgNode as CN

_C = CN()

# Temporary directory for files with livespan less than script
_C.DPATH_TMP = "/tmp"
# Directory for files with livespan equal to process chain
_C.DPATH_WORK = "/work"
# Directory for DL model parameters
_C.DPATH_MODELS = "/models"
# Directory for final results
_C.DPATH_RESULTS = "/results"
# Directory for pretrained models
_C.DPATH_PRETRAINED = "/nr/samba/jo/pro/SeaBee/pretrained_models/detection/"

_C.MINIO = CN()
_C.MINIO.USE = False
_C.MINIO.URL = "https://storage.seabee.sigma2.no"
_C.MINIO.BUCKET_MODELS = "models"
_C.MINIO.BUCKET_PRETRAINED = "models_pretrained"

_C.NUM_WORKERS = 4

# %% DATASET
_C.DATASET = CN()
_C.DATASET.PIXEL_SIZE = [0.005, 0.005]  # [m]  The model will operate with images having this spatial resolution
_C.DATASET.TRAIN = CN()
_C.DATASET.TRAIN.DPATHS_IMG = ["/place/holder/"]
_C.DATASET.TRAIN.FPATHS_COCO = ["/place/holder/train.json"]
_C.DATASET.TRAIN.N_REPETITIONS = None  # If not none, one can put an integer repetition factor for each coco file
_C.DATASET.VAL = CN()
_C.DATASET.VAL.DPATHS_IMG = ["/place/holder/"]
_C.DATASET.VAL.FPATHS_COCO = ["/place/holder/val.json"]  # Set to None to skip validation altogether
_C.DATASET.VAL.PORTION_OF_TRAINSET = -1.0  # If > 0, ignore DPATHS_IMG and FPATHS_COCO and strip off this much of the training set
_C.DATASET.TEST = CN()
_C.DATASET.TEST.DPATHS_IMG = ["/place/holder/"]
_C.DATASET.TEST.FPATHS_COCO = ["/place/holder/test.json"]

# TODO/XXX: Move to other config?  Nah, keep for now.
_C.DATASET.CLASSES = ["place_holder"]
_C.DATASET.CLASSES_SUBTASKS = []  # A list of strings, one for each subtask, e.g. categories_age:0,1,2,3,5,6. The names and order must match exactly that of the input multitask coco file!
_C.DATASET.IGNORE_LABEL_FOR_EACH_SUB_TASK = None  # Put the class/category id for tasks that should not be added to the overall loss
_C.DATASET.SUB_TASKS_MAIN_CLASS_DEPENDENT = None  # A boolean per subtask signalling whether the subtask is dependent on the label of the main class
_C.DATASET.MULTITASK_CATEGORY_ID_NAMES = None  # A list of names specifying the additional tasks as specified in the multitask coco file, e.g. ['category_sub1_id', 'category_sub2_id, ..] | Note: Use same order as in CLASSES_SUBTASKS.

# # %% MODEL
_C.INITIAL_MODEL = 'None'  # A file containing the model one should use as a starting point

# %% EDA
# _C.EDA = CN()  # Currently not in use

# %% TRAIN
# Augumentation is specified in the train.py. It's recommended to check out https://albumentations.ai/docs/getting_started/transforms_and_targets/ for available choices.
_C.TRAIN = CN()
_C.TRAIN.DEVICE = [0]  # Using DataParallel, so this is a list of devices | NOTE: CURRENTLY ODD BEHAVIOUR WITH MULTIPLE GPUS!
_C.TRAIN.SEEDS = 1
_C.TRAIN.SIZE = [896, 896]  # [h,w]
_C.TRAIN.BATCH_SIZE = 3
_C.TRAIN.MAX_EPOCH = 100
_C.TRAIN.OPT = "SGD"  # ADAMW or SGD
_C.TRAIN.MOMENTUM = 0.9  # optimizer
_C.TRAIN.WEIGHT_DECAY = 1e-4  # optimizer
_C.TRAIN.LR = 0.0025  # Remember to adjust for batch size, as it is not done so automatically
_C.TRAIN.LR_MIN = 1e-7  # LR will be kept above this level
_C.TRAIN.GAMMA = 0.1  # For use in StepLR scheduler; the scaling of lr that happens every STEPS step
_C.TRAIN.STEPS = 40  # [epochs] For use in StepLR scheduler
_C.TRAIN.SKIP_EMPTY = False  # Skip images without annotation
_C.TRAIN.LR_SCHEDULER = "StepLR"  # "cyclic", "lambda", "multi","steplr", "cosine"
_C.TRAIN.SAVE_FREQ = 10  # [epoch] Save every n-th epoch
_C.TRAIN.LOSS_SCALINGS_DICT = None  # E.g. ['loss_objectness::::10'] will scale the loss_objectness by a factor of 10
_C.TRAIN.GRAD_CLIP = None  # Gradient clipping (cf. clip_grad_norm_), set to None to disable
_C.TRAIN.ARCHITECTURE = 'fasterrcnn_resnet50_fpn_v2_multitask'  # 'fasterrcnn_resnet50_fpn_v2_multitask' or 'fasterrcnn_resnet101_fpn_multitask'
_C.TRAIN.CLASS_FREQUENCY_WEIGHTED_FOCAL_LOSS = False  # Whether to use class frequency weighted focal loss [actually 5% "dampened" weights]
_C.TRAIN.SAMPLING_CLASS_WEIGHT_ALPHA = 0.5  # 0: Approx class-wise uniform sampling, 1: Approx class-frequency weighted sampling
_C.TRAIN.SAMPLING_FIXED_BACKGROUND_P = -1.0  # If > 0, use a fixed background (empty sub-images) probability [0,1) during sampling

# %% VAL
_C.VAL = CN()
_C.VAL.SIZE = [-1, -1]  # Currently not in use; simply uses that specified under TRAIN
_C.VAL.BATCH_SIZE = 3  # NOTE: Single-GPU inference because of issue with the DataParallel wrapper!
_C.VAL.N_FREQ = 1  # Controls evaluation per N epoch, if 0, no evaluation is done; 1 for every epoch
_C.VAL.N_REP_EPOCHS = 10  # Do repeat the val set this number of times before reporting aggregated metrics [cf. cropping during validation]
_C.VAL.SKIP_EMPTY = False  # Whether to skip images without annotation

# %% TEST
_C.TEST = CN()
_C.TEST.DEVICE = "cuda:1"
# _C.TEST.SIZE = [-1, -1]  # NOT IN USE: Uses full sub-images during inference
# _C.TEST.BATCH_SIZE = 1  # NOT IN USE: Handled interiorly by inference algorithm
# _C.TEST.THRSH = 0.25  # NOT IN USE: Set using user-input config
_C.TEST.IGNORE_CLASSES = []  # 1-based class indices that will be ignored during testing (first non-background = 1)

def get_cfg_defaults():
    return _C.clone()
