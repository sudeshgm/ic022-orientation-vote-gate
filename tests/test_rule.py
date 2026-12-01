import numpy as np
import pytest

from ic022 import constants as C
from ic022.geometry import angle_deg, rule, sympl_s_to_t

REF = (0.0, 0.0, -5.0)


def test_sympl_s_to_t():
    assert np.allclose(sympl_s_to_t([1, 2, 3]), [1, -2, -3])


def test_front_expert_vector_facing_camera_maps_to_plus_z():
    # SymPL: azimuth 0, polar 0 gives (-sin 0, sin 0 cos 0, -cos 0 cos 0) = (0, 0, -1) in its source frame
    f_s = np.array([0.0, 0.0, -1.0])
    assert np.allclose(sympl_s_to_t(f_s), [0, 0, 1])
    assert rule(C.VIEW, sympl_s_to_t(f_s), REF) == "front"


@pytest.mark.parametrize("f,tgt,ans", [
    ((0, 0, -1), (0, 0, -8), "in front of"),   # facing into the scene, target further away
    ((0, 0, -1), (0, 0, -3), "behind"),
    ((0, 0, 1), (0, 0, -3), "in front of"),    # facing the camera, target nearer the camera
    ((1, 0, 0), (2, 0, -5), "in front of"),
    ((1, 0, 0), (-2, 0, -5), "behind"),
    ((0, 0, -1), (0, 0, -5), "behind"),        # d . f == 0 -> not > 0
])
def test_in_front_of(f, tgt, ans):
    assert rule(C.FRONT, f, REF, tgt) == ans


@pytest.mark.parametrize("f,tgt,ans", [
    ((0, 0, -1), (-2, 0, -5), "on the left"),  # facing into the scene: left is image left
    ((0, 0, -1), (2, 0, -5), "on the right"),
    ((0, 0, 1), (2, 0, -5), "on the left"),    # facing the camera: left is image right
    ((1, 0, 0), (0, 0, -8), "on the left"),    # facing image right: left is away from the viewer
    ((1, 0, 0), (0, 0, -2), "on the right"),
])
def test_on_the_left(f, tgt, ans):
    assert rule(C.LEFT, f, REF, tgt) == ans


@pytest.mark.parametrize("f,ans", [
    ((0, 0, 1), "front"), ((0, 0, -1), "back"),
    ((1, 0, 0), "right"), ((-1, 0, 0), "left"),
    ((0.5, 0, 1), "front"),           # 26.6 deg
    ((1, 0, 1), "right"),             # exactly 45 deg -> not < 45 -> side
    ((1, 0, -1), "right"),            # exactly 135 deg -> not > 135 -> side
    ((0.3, 0, -1), "back"),
])
def test_viewpoint(f, ans):
    assert rule(C.VIEW, f, REF) == ans


def test_viewpoint_uses_direction_to_camera_not_axis():
    # object off to the image right: c = -P_ref points left-and-toward the viewer
    p = (5.0, 0.0, -5.0)
    assert rule(C.VIEW, (-1, 0, 1), p) == "front"   # facing straight at the camera centre


def test_y_component_ignored():
    assert rule(C.FRONT, (0, 5, -1), REF, (0, 9, -8)) == rule(C.FRONT, (0, 0, -1), REF, (0, 0, -8))


def test_swap():
    assert rule(C.FRONT, (0, 0, -1), REF, (0, 0, -8), swap=True) == "behind"
    assert rule(C.LEFT, (0, 0, -1), REF, (-2, 0, -5), swap=True) == "on the right"
    assert rule(C.VIEW, (1, 0, 0), REF, swap=True) == "left"
    assert rule(C.VIEW, (0, 0, 1), REF, swap=True) == "front"  # viewpoint swap is left/right only
    assert rule(C.VIEW, (0, 0, -1), REF, swap=True) == "back"


def test_zero_vector_angle():
    assert angle_deg(np.zeros(3), np.array([0, 0, 1.0])) == 90.0
    assert rule(C.VIEW, (0, 1, 0), REF) in ("left", "right")
