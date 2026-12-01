"""Fixed values of the IC022c pre-registration (ic022c/PREREG.md)."""
from ic022b.constants import CROPS, DEPTH_SCALES, PARALLEL_DEG, SAME_DIR_DEG, SAME_DIR_DEG_SENSITIVITY  # noqa: F401
from ic022b.constants import VIEW_FRONT_DEG, BOOT_DRAWS, BOOT_SEED, Z_POWER, CALL_RATE_CAP  # noqa: F401
from ic022b.constants import ALPHA_TWO_SIDED, PD_ASSUMED  # noqa: F401

# Sources
SRC_S = "S"  # 3DSRBench synthetic (HSSD renders)
SRC_V = "V"  # ViewSpatial-Bench, Person perspective - Relative Direction
S_REPO = "wufeim/3DSRBench_synthetic"
S_REVISION = "d5f836714c0040dc6ff69b30ae7a9ab6008e632f"
S_PARQUET = "data/test-00000-of-00001.parquet"
S_PARQUET_SHA256 = "1a388e6146f631616d8c49d8f6713e51a27c61020e151b53b15d6a71d973e243"
S_TSV = "3dsrbench_synthetic_vlmevalkit.tsv"
S_TSV_SHA256 = "162a1e9a5098d6101594ee4039e7d4bee4998bc8ed9e01a290434cd10f448d5b"
S_TSV_SIZE = 330827074
V_REPO = "lidingm/ViewSpatial-Bench"
V_REVISION = "95d9ea3a94da7190bd19d2539ff661f93dba21dd"
V_JSON = "ViewSpatial-Bench.json"
V_JSON_SHA256 = "c0c5eb689864496bf8ef350969d9ba9e97e0663c5c3c84005d52a06601a01e8c"
V_ZIP = "val2017.zip"
V_ZIP_SHA256 = "578154ec8dc298c124b571e30f50608a6b23a4cea67d83d37abdca09c17d158a"
V_ZIP_SIZE = 563406002
V_TASK = "Person perspective - Relative Direction"
REAL_PARQUET_SHA256 = "e304521774dacfa9ed61a07af859f9997cff9265409c9a8d03da5f89bb0a217c"  # 3DSRBench real (overlap)

# Categories
FACING = "multi_object_facing"
PARALLEL = "multi_object_parallel"
SAME = "multi_object_same_direction"
FRONT = "orientation_in_front_of"
LEFT = "orientation_on_the_left"
VIEW = "orientation_viewpoint"
PRD = "person_relative_direction"
S_CATEGORIES = (FACING, PARALLEL, SAME, FRONT, LEFT, VIEW)
CATEGORIES = (FACING, PARALLEL, SAME, FRONT, LEFT, VIEW, PRD)

DIRECTIONS8 = ("front", "front-left", "left", "back-left", "back", "back-right", "right", "front-right")
DIR_DEG = {"front": 0.0, "front-left": 45.0, "left": 90.0, "back-left": 135.0, "back": 180.0,
           "back-right": -135.0, "right": -90.0, "front-right": -45.0}
OPTIONS = {
    FACING: None,  # the item's two object names
    PARALLEL: ("parallel", "perpendicular"),
    SAME: ("same or similar directions", "very different directions"),
    FRONT: ("in front of", "behind"),
    LEFT: ("on the left", "on the right"),
    VIEW: ("front", "left", "back", "right"),
    PRD: None,  # the item's four options out of DIRECTIONS8
}
ORIENTED = {FACING: ("ref",), PARALLEL: ("ref", "t1"), SAME: ("ref", "t1"), FRONT: ("ref",), LEFT: ("ref",),
            VIEW: ("ref",), PRD: ("ref",)}
POSITIONED = {FACING: ("ref", "t1", "t2"), PARALLEL: (), SAME: (), FRONT: ("ref", "t1"), LEFT: ("ref", "t1"),
              VIEW: ("ref",), PRD: ("ref", "t1")}
NEEDS_DEPTH = {c: bool(POSITIONED[c]) for c in CATEGORIES}
K_HYP = {FACING: 8, PARALLEL: 16, SAME: 16, FRONT: 8, LEFT: 8, VIEW: 8, PRD: 8}
SYMPL_MAPPED = (FACING, FRONT, LEFT)  # released SymPL categories facing, front_behind, left_right
PRD_DISTINCT_IOU = 0.5  # PRD: Y's box is the best box with IoU < 0.5 to X's box (if any)

# Fixed choices (no dev split; section 7)
FIXED_CHOICES = {"tau": -1.0, "s_star": 0.0, "swap": {c: False for c in CATEGORIES},
                 "b6_swap": {c: False for c in CATEGORIES}}
BINDING_ARMS = ("B1", "B2a", "B2b", "B3", "B4", "B5a", "B5b", "B6")
B5A_TO_VLM = (PARALLEL, SAME, VIEW)  # orientation-only questions go to B1; the others to B4

# Decision rule (section 10)
DELTA = 3.0

# Smoke and validity (section 9)
SMOKE_PER_CATEGORY = 4
SMOKE_SYMPL_N, SMOKE_SYMPL_MIN = 20, 10   # G0a: SymPL parseable on >= 10 of the first 20 mapped S items
SMOKE_V_N, SMOKE_V_MIN = 20, 14           # G0b: expert-ok on >= 14 of the first 20 V items
V1_MAX_MISSING_FRAC = 0.01
V4_MIN_EXPERT_OK, V4_MIN_PER_SOURCE = 0.60, 0.50
V5_MIN_NONUNANIMOUS = 0.10
V6_N, V6_MIN_SAME = 10, 9
V7_MIN_PARSEABLE = 0.50
V8_MAX_T4_HOURS = 4.0
