"""Unit tests for 20-DOF 3D hand angle extraction and bilateral rig chirality invariants."""
from __future__ import annotations

import math
import unittest
import numpy as np

from reachkit.hands import (
    FINGER_ORDER,
    FINGER_RGB,
    HAND_GESTURES,
    bilateral_finger_rig_rotations,
    extract_hand_angles_3d,
)
from reachkit.synthetic import build_chibi_humanoid_rig


def _make_anatomical_flat_hand(is_right: bool) -> np.ndarray:
    """Create an anatomically valid right-handed 21x3 flat open hand with palm facing +X, radial thumb +Z.

    - Left hand (`is_right=False`): fingers extend +Y, thumb/index toward +Z -> `cross(+Y, +Z) = +X` (palmar).
    - Right hand (`is_right=True`): fingers extend -Y, thumb/index toward +Z -> `cross(+Z, -Y) = +X` (palmar).
    """
    sgn = -1.0 if is_right else 1.0  # Left fingers +Y, Right fingers -Y
    wl = np.zeros((21, 3), dtype=np.float64)
    # Radial thumb splayed along +Z and sgn*Y
    wl[1] = [0.005, sgn * 0.020, 0.022]
    wl[2] = [0.008, sgn * 0.040, 0.044]
    wl[3] = [0.010, sgn * 0.058, 0.064]
    wl[4] = [0.012, sgn * 0.074, 0.082]
    for fi, z_off in enumerate([0.03, 0.01, -0.01, -0.03]):
        base = 5 + fi * 4
        wl[base] = [0.0, sgn * 0.08, z_off]
        wl[base + 1] = [0.0, sgn * 0.12, z_off]
        wl[base + 2] = [0.0, sgn * 0.15, z_off]
        wl[base + 3] = [0.0, sgn * 0.17, z_off]
    return wl


class TestHandsAndChirality(unittest.TestCase):
    def test_bilateral_thumb_fold_is_even_while_curl_and_splay_are_odd(self) -> None:
        """On a +X-facing T-pose rig (palms +X, thumbs +Z, fingers +Y/-Y), Y_RIG thumb fold MUST be EVEN."""
        l_ops = bilateral_finger_rig_rotations(HAND_GESTURES["fist"], "Left")
        r_ops = bilateral_finger_rig_rotations(HAND_GESTURES["fist"], "Right")

        l_y_axis, l_y_ang = next((ax, a) for ax, a in l_ops["mixamorig:LeftHandThumb1"] if ax == (0.0, 1.0, 0.0))
        r_y_axis, r_y_ang = next((ax, a) for ax, a in r_ops["mixamorig:RightHandThumb1"] if ax == (0.0, 1.0, 0.0))
        self.assertEqual(l_y_axis, (0.0, 1.0, 0.0))
        self.assertEqual(r_y_axis, (0.0, 1.0, 0.0))
        self.assertGreater(l_y_ang, 0.5)
        self.assertAlmostEqual(l_y_ang, r_y_ang, places=6)
        # Y_RIG fold MUST be the outermost (last) op on Thumb1 so Z_RIG doesn't sweep thumb back toward wrist
        self.assertEqual(l_ops["mixamorig:LeftHandThumb1"][-1][0], (0.0, 1.0, 0.0))
        self.assertEqual(r_ops["mixamorig:RightHandThumb1"][-1][0], (0.0, 1.0, 0.0))

        l_curl = l_ops["mixamorig:LeftHandIndex1"][0][1]
        r_curl = r_ops["mixamorig:RightHandIndex1"][0][1]
        self.assertAlmostEqual(l_curl, -r_curl, places=6)

        l_splay = l_ops["mixamorig:LeftHandIndex1"][1][1]
        r_splay = r_ops["mixamorig:RightHandIndex1"][1][1]
        self.assertAlmostEqual(l_splay, -r_splay, places=6)

    def test_extract_hand_angles_palmar_vs_dorsal_on_valid_right_handed_hands(self) -> None:
        """Signed MCP curl yields positive flexion for palmar (+X) curl and 0.0 for dorsal (-X) hyperextension."""
        for is_right in (False, True):
            sgn = -1.0 if is_right else 1.0
            wl_open = _make_anatomical_flat_hand(is_right)
            ang_open = extract_hand_angles_3d(wl_open, is_right=is_right)
            self.assertLess(float(ang_open[1:, :3].max()), 0.15)

            # Curl 75 deg palmward (+X)
            wl_curl = wl_open.copy()
            c75, s75 = math.cos(math.radians(75.0)), math.sin(math.radians(75.0))
            for fi, z_off in enumerate([0.03, 0.01, -0.01, -0.03]):
                base = 5 + fi * 4
                p0 = wl_open[base]
                wl_curl[base + 1] = p0 + [0.04 * s75, sgn * 0.04 * c75, 0.0]
                wl_curl[base + 2] = wl_curl[base + 1] + [0.03 * 0.85, -sgn * 0.03 * 0.52, 0.0]
                wl_curl[base + 3] = wl_curl[base + 2] + [0.01, -sgn * 0.02, 0.0]
            ang_curl = extract_hand_angles_3d(wl_curl, is_right=is_right)
            self.assertGreater(float(ang_curl[1:, 0].mean()), 1.1, msg=f"is_right={is_right}")
            self.assertGreater(float(ang_curl[1:, 1].mean()), 0.8, msg=f"is_right={is_right}")

            # Bend 57 deg dorsally (-X): must clamp MCP curl to 0.0
            wl_dorsal = wl_open.copy()
            c57, s57 = math.cos(math.radians(57.0)), math.sin(math.radians(57.0))
            for fi in range(4):
                base = 5 + fi * 4
                p0 = wl_open[base]
                wl_dorsal[base + 1] = p0 + [-0.04 * s57, sgn * 0.04 * c57, 0.0]
                wl_dorsal[base + 2] = wl_dorsal[base + 1] + [-0.03 * s57, sgn * 0.03 * c57, 0.0]
                wl_dorsal[base + 3] = wl_dorsal[base + 2] + [-0.02 * s57, sgn * 0.02 * c57, 0.0]
            ang_dorsal = extract_hand_angles_3d(wl_dorsal, is_right=is_right)
            self.assertAlmostEqual(float(ang_dorsal[1:, 0].max()), 0.0, places=6, msg=f"is_right={is_right}")

    def test_chibi_rig_rest_hands_palmar_curl_parity(self) -> None:
        """Directly verify extract_hand_angles_3d against build_chibi_humanoid_rig() hand geometry (+X palms)."""
        names, _, rest = build_chibi_humanoid_rig()
        for side, is_right in (("Left", False), ("Right", True)):
            wl = np.zeros((21, 3), dtype=np.float64)
            wl[0] = rest[names.index(f"mixamorig:{side}Hand"), :3, 3]
            for fi, fn in enumerate(FINGER_ORDER):
                p1 = rest[names.index(f"mixamorig:{side}Hand{fn}1"), :3, 3]
                p2 = rest[names.index(f"mixamorig:{side}Hand{fn}2"), :3, 3]
                p3 = rest[names.index(f"mixamorig:{side}Hand{fn}3"), :3, 3]
                tip = p3 + 0.8 * (p3 - p2)
                base = 1 + fi * 4
                wl[base], wl[base + 1], wl[base + 2], wl[base + 3] = p1, p2, p3, tip
            # Curl all 4 fingers +70 deg palmward (+X)
            wl_c = wl.copy()
            for fi in range(1, 5):
                base = 1 + fi * 4
                seg = float(np.linalg.norm(wl[base + 1] - wl[base]))
                fdir = (wl[base + 1] - wl[base]) / max(seg, 1e-6)
                wl_c[base + 1] = wl[base] + seg * (math.cos(math.radians(70.0)) * fdir + math.sin(math.radians(70.0)) * np.array([1.0, 0.0, 0.0]))
            ang = extract_hand_angles_3d(wl_c, is_right=is_right)
            self.assertGreater(float(ang[1:, 0].min()), 1.0, msg=f"Chibi rig {side} palmar curl failed")

    def test_thumb_fold_sign_parity_extract_to_rig_roundtrip(self) -> None:
        """Extracted thumb col-3 `fold_twist_Y` maps directly into `bilateral_finger_rig_rotations` without sign flip."""
        for side, is_right in (("Left", False), ("Right", True)):
            sgn = -1.0 if is_right else 1.0
            # Splayed thumb radially outward (+Z) -> negative fold_twist_Y
            wl_splay = _make_anatomical_flat_hand(is_right)
            wl_splay[4] = [0.0, sgn * 0.05, 0.11]
            ang_splay = extract_hand_angles_3d(wl_splay, is_right=is_right)
            self.assertLess(float(ang_splay[0, 3]), 0.0)

            # Folded thumb tucked across palm (-Z + palmar +X) -> strong positive fold_twist_Y
            wl_fold = _make_anatomical_flat_hand(is_right)
            wl_fold[2] = [0.020, sgn * 0.045, 0.008]
            wl_fold[3] = [0.035, sgn * 0.065, -0.012]
            wl_fold[4] = [0.042, sgn * 0.080, -0.028]
            ang_fold = extract_hand_angles_3d(wl_fold, is_right=is_right)
            self.assertGreater(float(ang_fold[0, 3]), 0.55)

            ops_fold = bilateral_finger_rig_rotations(ang_fold, side)
            ops_splay = bilateral_finger_rig_rotations(ang_splay, side)
            fold_y = next(a for ax, a in ops_fold[f"mixamorig:{side}HandThumb1"] if ax == (0.0, 1.0, 0.0))
            splay_y = next(a for ax, a in ops_splay[f"mixamorig:{side}HandThumb1"] if ax == (0.0, 1.0, 0.0))
            self.assertGreater(fold_y, 0.55)
            self.assertLess(splay_y, 0.0)

    def test_thumb_opposition_wraps_forward_toward_index_not_wrist(self) -> None:
        """Composing `bilateral_finger_rig_rotations` ops in order wraps both thumbs onto Index (never back toward wrist)."""
        from scipy.spatial.transform import Rotation

        names, _, rest = build_chibi_humanoid_rig()
        for side, sgn in (("Left", 1.0), ("Right", -1.0)):
            ops = bilateral_finger_rig_rotations(HAND_GESTURES["pinch"], side)
            p_w = rest[names.index(f"mixamorig:{side}Hand"), :3, 3]

            def eval_chain(fn: str) -> np.ndarray:
                p1 = rest[names.index(f"mixamorig:{side}Hand{fn}1"), :3, 3]
                p2 = rest[names.index(f"mixamorig:{side}Hand{fn}2"), :3, 3]
                p3 = rest[names.index(f"mixamorig:{side}Hand{fn}3"), :3, 3]
                segs = [p2 - p1, p3 - p2, 0.75 * (p3 - p2)]
                r_cum = np.eye(3, dtype=np.float64)
                pos = p1.copy()
                for seg_i, s_vec in enumerate(segs, start=1):
                    r_loc = np.eye(3, dtype=np.float64)
                    for ax, ang in ops[f"mixamorig:{side}Hand{fn}{seg_i}"]:
                        r_loc = Rotation.from_rotvec(np.asarray(ax, dtype=np.float64) * ang).as_matrix() @ r_loc
                    r_cum = r_cum @ r_loc
                    pos = pos + r_cum @ s_vec
                return pos

            p_t_rest = rest[names.index(f"mixamorig:{side}HandThumb3"), :3, 3]
            p_i_rest = rest[names.index(f"mixamorig:{side}HandIndex3"), :3, 3]
            p_t_pinch = eval_chain("Thumb")
            p_i_pinch = eval_chain("Index")
            # Thumb tip must stay distal to wrist along fingers (+sgn*Y) and advance palmar (+X), closing pinch gap
            self.assertGreater((p_t_pinch[1] - p_w[1]) * sgn, 0.030, msg=f"{side} thumb bent back toward wrist!")
            self.assertGreater(p_t_pinch[0] - p_t_rest[0], 0.020, msg=f"{side} thumb did not swing palmar (+X)!")
            rest_gap = float(np.linalg.norm(p_t_rest - p_i_rest))
            pinch_gap = float(np.linalg.norm(p_t_pinch - p_i_pinch))
            self.assertLess(pinch_gap, 0.45 * rest_gap, msg=f"{side} pinch gap did not close: {pinch_gap:.4f} vs {rest_gap:.4f}")

    def test_gesture_prototypes_and_palette_complete(self) -> None:
        self.assertEqual(len(FINGER_ORDER), 5)
        for fn in FINGER_ORDER:
            self.assertIn(fn, FINGER_RGB)
        for name, mat in HAND_GESTURES.items():
            self.assertEqual(mat.shape, (5, 4), msg=name)

    def test_unflipped_camera_space_mediapipe_right_hand_palmar_curl(self) -> None:
        """Unflipped camera-space Right hand (+x right, +y down, -z toward camera palm) curls positively with is_right=True."""
        wl = np.zeros((21, 3), dtype=np.float64)
        # Anatomical Right hand facing camera: wrist at origin, fingers UP (-y), index viewer-right (+x), pinky viewer-left (-x)
        wl[1], wl[2], wl[3], wl[4] = [0.02, -0.02, 0.0], [0.04, -0.04, 0.0], [0.05, -0.06, 0.0], [0.06, -0.08, 0.0]
        c70, s70 = math.cos(math.radians(70.0)), math.sin(math.radians(70.0))
        for fi, x_off in enumerate([0.03, 0.01, -0.01, -0.03]):
            base = 5 + fi * 4
            wl[base] = [x_off, -0.08, 0.0]
            # Curl 70 deg palmward (-z toward camera)
            wl[base + 1] = wl[base] + [0.0, -0.04 * c70, -0.04 * s70]
            wl[base + 2] = wl[base + 1] + [0.0, -0.03 * 0.2, -0.03 * 0.98]
            wl[base + 3] = wl[base + 2] + [0.0, 0.01, -0.02]
        ang_true = extract_hand_angles_3d(wl, is_right=True)
        self.assertGreater(float(ang_true[1:, 0].mean()), 1.0)
        # Inverted handedness (what MediaPipe selfie label wrongly emitted) would zero out MCP curls
        ang_wrong = extract_hand_angles_3d(wl, is_right=False)
        self.assertAlmostEqual(float(ang_wrong[1:, 0].max()), 0.0, places=6)


if __name__ == "__main__":
    unittest.main()
