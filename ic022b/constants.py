"""Fixed values of ic022b/PREREG_DRAFT.md. Hashes of split and prompts are filled in by make_split.py / tests."""
from .questions import CATEGORIES, FACING, PARALLEL, SAME, VTOWARD  # noqa: F401

DATASET_REPO = "ccvl/3DSRBench"
DATASET_REVISION = "5c90e422b68d0484d50a3ff06b3096ea7d288026"
PARQUET_NAME = "3dsrbench_v1-00000-of-00001.parquet"
PARQUET_SHA256 = "e304521774dacfa9ed61a07af859f9997cff9265409c9a8d03da5f89bb0a217c"

SPLIT_SEED = 0
DEV_PER_CATEGORY = 35
N_BASE_PER_CATEGORY = 175

OPTIONS = {
    FACING: None,  # the two object names of the item (options A, B)
    VTOWARD: ("front", "left", "back", "right"),
    PARALLEL: ("parallel", "perpendicular"),
    SAME: ("same or similar directions", "very different directions"),
}
SWAP = {
    VTOWARD: {"front": "front", "back": "back", "left": "right", "right": "left"},
}
# Answer swaps (sign calibration) exist only for facing and viewpoint_towards_object. For parallel and
# same_direction the rule depends only on the angle between two front vectors in the same frame, which a frame sign
# error leaves unchanged, so a swap could only fit the dev label balance: no swap, by construction.
SWAP_CATEGORIES = (FACING, VTOWARD)
# Which objects carry an orientation hypothesis set and which carry a position (section 5).
ORIENTED = {FACING: ("ref",), VTOWARD: ("ref",), PARALLEL: ("ref", "t1"), SAME: ("ref", "t1")}
POSITIONED = {FACING: ("ref", "t1", "t2"), VTOWARD: ("ref", "t1"), PARALLEL: (), SAME: ()}
NEEDS_DEPTH = {FACING: True, VTOWARD: True, PARALLEL: False, SAME: False}

CROPS = ((1.0, False), (1.2, False), (0.9, False), (1.0, True))
DEPTH_SCALES = (0.92, 1.08)
K_HYP = {FACING: 8, VTOWARD: 8, PARALLEL: 16, SAME: 16}

VIEW_FRONT_DEG = 45.0    # angle(f, c) < 45 deg: front; > 135 deg: back (as IC022)
PARALLEL_DEG = 45.0      # line angle < 45 deg or > 135 deg: parallel
SAME_DIR_DEG = 45.0      # directed angle < 45 deg: same or similar directions
SAME_DIR_DEG_SENSITIVITY = 90.0  # reported only (section 11)

TAU_GRID = (-1.0, 0.0, 0.125, 0.25, 0.375, 0.5, 0.625, 0.75)
S_GRID = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6)
CALL_RATE_CAP = 40.0
SYMPL_CATEGORY = FACING  # B2a/B2b use SymPL on this category only; B1 elsewhere
BINDING_ARMS = ("B1", "B2a", "B2b", "B3", "B4", "B5a", "B5b", "B6")
B5A_TO_VLM = (PARALLEL, SAME)  # orientation-only comparisons go to B1; facing and viewpoint-toward-object to B4

BOOT_DRAWS = 10000
BOOT_SEED = 0

# Decision rule (section 10; derivation in section 8 and power.py)
DELTA = 5.0          # minimum meaningful gain, points
ALPHA_TWO_SIDED = 0.05
POWER = 0.80
Z_POWER = 0.842      # z_{0.80}; GO needs M >= DELTA - Z_POWER * SE_hat
# Assumed discordance rates (share of test items where exactly one of UGA and arm* is correct), used only for the
# sensitivity table of the operating characteristics; the rule itself uses SE_hat from the bootstrap.
PD_ASSUMED = (0.06, 0.09, 0.12, 0.15, 0.18)

SMOKE_PER_CATEGORY = 6
SMOKE_SYMPL_N = 20
SMOKE_SYMPL_MIN = 10   # gate G0: at least 10 of 20 parseable
V1_MAX_MISSING_IMAGES = 7
V4_MIN_EXPERT_OK = 0.60
V5_MIN_NONUNANIMOUS = 0.10
V6_N, V6_MIN_SAME = 10, 9
V7_MIN_PARSEABLE = 0.50
V8_MAX_T4_HOURS = 4.0
BUDGET_T4_HOURS = 1.6
