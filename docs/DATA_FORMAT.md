# Data Formats

REACH uses NumPy `.npz` archives and JSON manifests so upstream mocap models (FlowHMR, KinRef, MediaPipe) and Blender DCC adapters exchange data cleanly with zero hidden state.

---

## 1. FlowHMR Input Clip (`flowhmr_latest.npz`)

Produced upstream by FlowHMR (`integrations/flowhmr_modal.py` or `integrations/flowhmr_runner.py`) and consumed by `reach retarget`:

| Key | Shape | Dtype | Meaning |
|---|---|---|---|
| `poses` | `(T, 52, 3)` (or `(T, 22, 3)` / `(T, 156)`) | `float32` / `float64` | Per-frame SMPL-H axis-angle local rotations (joint `0` = pelvis, `1..21` = body, `22..51` = MANO L/R fingers). |
| `trans` | `(T, 3)` | `float32` / `float64` | Per-frame global pelvis translation in SMPL-H world meters (`+X` Left, `+Y` Up, `+Z` Forward). |
| `local_joints_positions` | `(T, 52, 3)` (optional) | `float32` / `float64` | 3D SMPL-H joint positions used to estimate the source subject's rotation-invariant leg length (`smpl_leg_len`). |
| `foot_contacts` | `(T, 4)` (optional) | `float32` | FlowHMR heel/toe contact probabilities passed through to retargeted outputs. |
| `mocap_framerate` | scalar (optional) | `float32` | Source clip FPS (defaults to `30.0` if omitted). |

---

## 2. Canonical Motion / Rest Rig Archive (`.npz`)

Exported by `blender/export_canonical_npz.py` and read/written by `reach retarget`, `reach contact`, `reach intent`, `reach kinref-pack`, `reach kinref-unpack`, and `blender/bake_motion.py`:

| Key | Shape | Dtype | Meaning |
|---|---|---|---|
| `world` | `(T, J, 4, 4)` | `float32` / `float64` | Per-frame pure `SE(3)` world-space 4x4 bone matrices (unit-det `SO(3)` rotation, `+Z` up, meters). In `--rest-only` exports, `T = 1` equals `rest[None]`. |
| `names` | `(J,)` | `str` | Joint names in any standard convention (Mixamo `mixamorig:*`, plain `Hips`/`LeftArm`, Blender `.L/.R`, VRM `J_Bip_*`, UE5, or custom via `--bone-map`). |
| `parents` | `(J,)` | `int32` | Parent bone index (`-1` for root). Exporters emit topological order (`parents[i] < i`), and `reachkit.kinematics` topologically sorts arbitrary parent arrays safely. |
| `rest` | `(J, 4, 4)` | `float32` / `float64` | Bind/rest pure `SE(3)` world-space 4x4 matrices (`-Y`-facing, `+X`-facing, T-pose, and A-pose are all auto-detected). |
| `rest_tails` | `(J, 3)` (optional) | `float32` | World-space bone tail positions in meters (helps align leaf finger/wrist shafts accurately). |
| `fps` | scalar (optional) | `float32` | Playback frame rate (default `24.0`). |
| `hand_L`, `hand_R` | `(T, 5, 4)` (optional) | `float32` | 20-DOF anatomical finger angles (`[Thumb, Index, Middle, Ring, Pinky] x [mcp, pip, dip, splay/fold]`; Thumb col 3 `> 0` folds inward across palm, `< 0` splays wide). |
| `foot_contacts` | `(T, 4)` (optional) | `float32` | Resampled FlowHMR contact probabilities when present. |
| `verts`, `faces`, `weights` | `(V, 3)`, `(F, 3)`, `(V, J)` (optional, `--include-mesh`) | `float32` / `int32` | World bind-pose triangulated skinned mesh arrays consumed by `reach kinref-pack`. |

---

## 3. Custom Bone Map (`bone_map.json`, optional)

Pass via `--bone-map bone_map.json` when a rig uses non-standard names not covered by `reachkit/skeleton.py`'s automatic alias table:

```json
{
  "Hips": "root_pelvis",
  "Spine": "spine_01",
  "Spine1": "spine_02",
  "Spine2": "spine_03",
  "Neck": "neck_01",
  "Head": "head_01",
  "LeftUpLeg": "thigh_L",
  "LeftLeg": "shin_L",
  "LeftFoot": "foot_L",
  "LeftArm": "upper_arm_L",
  "LeftForeArm": "forearm_L",
  "LeftHand": "hand_L"
}
```
Canonical role names match `reachkit.skeleton.SMPLH_CANONICAL_NAMES` (`Hips`, `Spine`, `Spine1`, `Spine2`, `Neck`, `Head`, `Left/RightShoulder`, `Left/RightArm`, `Left/RightForeArm`, `Left/RightHand`, `Left/RightUpLeg`, `Left/RightLeg`, `Left/RightFoot`, `Left/RightToeBase`, and `Left/RightHand{Thumb,Index,Middle,Ring,Pinky}{1,2,3}`).

---

## 4. Cropped-ROI Tracked Hands (`.npz`, optional)

Produced by `integrations/track_hands_cropped.py` and consumed by `reach retarget --hands` or `reach intent --hands`:

| Key | Shape | Dtype | Meaning |
|---|---|---|---|
| `angles_L`, `angles_R` | `(T_src, 5, 4)` | `float32` | Per-frame 20-DOF anatomical angles (radians). |
| `conf_L`, `conf_R` | `(T_src,)` | `float32` | Detection confidence in `[0, 1]` used for relaxed-pose fallback weighting. |
| `fps` | scalar | `float32` | Source video FPS (resampled cleanly to clip FPS inside `reach retarget` / `reach intent`). |

---

## 5. KinRef `C_GEO` Bundle & Output (`.npz`, optional)

Created by `reach kinref-pack`, processed by `integrations/kinref_modal.py`, and converted back by `reach kinref-unpack`:

| Key | Shape | Dtype | Meaning |
|---|---|---|---|
| `names`, `parents` | `(J_body,)` | `str`, `int32` | Core body hierarchy in topological order (`-1` root), plus synthetic `LeftHand_End`/`RightHand_End`. |
| `normalized_rest`, `normalized_global` | `(J_body, 4, 4)`, `(T, J_body, 4, 4)` | `float32` | T-pose calibrated transforms in fairmotion `+Y`-up / `+Z`-forward centimeters. |
| `vp`, `vn`, `weights`, `part` | `(V_s, 3)`, `(V_s, 3)`, `(V_s, J_body)`, `(V_s,)` | `float32` / `int32` | Stratified 8-part bind proxy mesh vertices, normals, collapsed body weights, and part IDs. |
| `axis`, `origin`, `calib`, `original_indices` | `(3, 3)`, `(3,)`, `(J, 4, 4)`, `(J_body,)` | `float64` / `int32` | Exact inverse-mapping metadata used by `reach kinref-unpack` (`< 1e-5 m` round-trip error). |
| `fps` | scalar | `float32` | Clip FPS. |

`integrations/kinref_modal.py` outputs `geo_fk`, `geo_r`, `geo_qR`, `kin_fk`, `kin_r`, `kin_qR`, `source_fk`, `frames`, and `fps`. `reach kinref-unpack` supports both `(geo_fk, geo_r)` and `q_hat` `(T, J_body, 3, 3)`.

---

## 6. World-Contact Report (`world_contacts.json`) & Intent Manifest (`intent.json`)

- **`world_contacts.json`** (from `reach contact`): Co-registered 3D prop geometry (`rungs`, `holds`, `floor_z`), per-limb stance/hold windows, contact error metrics, and `grip_L`/`grip_R` (`0..1`) envelopes for driving finger grip in `blender/bake_motion.py`.
- **`intent.json`** (for optional `reach intent`): Beat-level target-character anatomical anchors (`frame: "head" | "chest" | "hips"`, `offset_flz: [forward, left, up]`, optional `gesture`, `palm_facing`, `head_coop`, `pulse`). See `examples/synthetic/intent_dance.json`.
