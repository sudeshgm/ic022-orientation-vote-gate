"""Fixed values from PREREG.md (sections 2-10) and PREP_STEPS.md."""

PARQUET_NAME = "3dsrbench_v1-00000-of-00001.parquet"
DATASET_REPO = "ccvl/3DSRBench"
DATASET_REVISION = "5c90e422b68d0484d50a3ff06b3096ea7d288026"
PARQUET_SHA256 = "e304521774dacfa9ed61a07af859f9997cff9265409c9a8d03da5f89bb0a217c"
PARQUET_SIZE = 134906
SPLIT_SHA256 = "5bb39c574b93474c614e42161e6f44c2dd3236d28ead627c3dcbbb5394a54ac5"
PROMPTS_SHA256 = "0934d437f561a85851b4c5c506e075579f7e7b824e214aa0ce3fe5c9179c6fd6"
PREREG_SHA256 = "bac9045902fefbfb39ca2948d29996337042cce7d73bb3106f0803e1826e55cd"
PREREG_COMMIT = "93b8a598f3f7af6bb66bcc820ad5786701fbe2fe"

FRONT = "orientation_in_front_of"
LEFT = "orientation_on_the_left"
VIEW = "orientation_viewpoint"
CATEGORIES = (FRONT, LEFT, VIEW)  # sorted order

OPTIONS = {
    FRONT: ("in front of", "behind"),
    LEFT: ("on the left", "on the right"),
    VIEW: ("front", "left", "back", "right"),
}
# binary swap of section 4 (left/right for viewpoint)
SWAP = {
    FRONT: {"in front of": "behind", "behind": "in front of"},
    LEFT: {"on the left": "on the right", "on the right": "on the left"},
    VIEW: {"left": "right", "right": "left", "front": "front", "back": "back"},
}

N_TOTAL, N_DEV, N_TEST = 525, 125, 400
PER_CATEGORY = {FRONT: 175, LEFT: 175, VIEW: 175}
DEV_PER_CATEGORY = {FRONT: 42, LEFT: 42, VIEW: 41}
TEST_PER_CATEGORY = {FRONT: 133, LEFT: 133, VIEW: 134}

K_HYP = 8
CROPS = ((1.0, False), (1.2, False), (0.9, False), (1.0, True))  # (scale, mirrored)
DEPTH_SCALES = (0.92, 1.08)

TAU_GRID = (-1.0, 0.0, 0.125, 0.25, 0.375, 0.5, 0.625, 0.75)
S_GRID = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6)
CALL_RATE_CAP = 40.0  # percent

BINDING_ARMS = ("B1", "B2a", "B2b", "B3", "B4", "B5a", "B5b", "B6")
ALL_ARMS = ("B0",) + BINDING_ARMS + ("UGA",)

B6_CLASSES = ("toward", "away", "left", "right")

BOOT_DRAWS = 10000
BOOT_SEED = 0

GO_MARGIN = 5.0  # points

# validity thresholds (section 9)
V1_MAX_MISSING_IMAGES = 5
V4_MIN_EXPERT_OK = 0.60
V5_MIN_SPLIT = 0.10
V6_MIN_SAME = 9
V6_N = 10
V7_MIN_PARSEABLE = 0.50
V8_MAX_T4_HOURS = 4.0
V8_MAX_SESSIONS = 3
