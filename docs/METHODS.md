# Methods and Architecture Notes

REACH packages the retargeting, coordinate calibration, contact solving, hand-tracking, and Blender rigging/baking layers built around upstream monocular mocap (**FlowHMR**) and optional geometry refinement (**KinRef `C_GEO`**). Upstream neural models are credited in [REFERENCES.md](REFERENCES.md) and are not claimed as original research of this repository.

---

## 1. Upstream Video Mocap (`integrations/flowhmr_modal.py`, `flowhmr_runner.py`)

- **FlowHMR** recovers global 52-joint SMPL-H motion (`poses`, `trans`, `local_joints_positions`, `foot_contacts`) from monocular video using flow matching, GRPO post-training, SAM 3D Body, and VGGT camera estimation (`run_v2m_demo_generation.py --postprocess --vggt_interval 5`).
- Typical Modal L40S runtime is ~3-5 minutes (~$0.23-$0.29) per 6-8s clip downscaled to <= 720 px on the long edge.
- **Hand articulation behavior:** FlowHMR outputs full 52-joint arrays, but at normal full-body camera framing hands occupy only ~30-60 pixels, so finger joints (`22..51`) stay nearly static (`~0.005 rad` temporal std vs `~0.16 rad` on body joints `1..21`). Keep them relaxed for standard locomotion, or add optional Cropped-ROI MediaPipe hand tracking for expressive close-up gestures.

---

## 2. Universal SMPL-H -> Character Rig Retargeting (`reachkit/skeleton.py`, `reachkit/retarget.py`)

Directly copying SMPL-H local Euler/axis-angle rotations onto arbitrary character rigs breaks across characters because rigs differ in naming, bind facing (`-Y` vs `+X`), bind arm pose (T-pose vs 30-45 deg A-pose), palm orientation (palm-down vs palm-forward), and limb lengths.

`retarget_smplh_to_rig` handles these differences automatically:

1. **Universal bone resolution (`resolve_humanoid_bones`):** Normalizes namespaces (`mixamorig:`, `mixamorig1:`, `J_Bip_*`, `DEF-`, `Bip001`) and matches Mixamo, plain (`Hips`/`LeftArm`), Blender `.L/.R`, VRM/Unity, and UE5 naming conventions, with explicit `--bone-map` overrides.
2. **Bind-pose coordinate basis detection (`detect_rest_basis`):** Derives `(tgt_fwd, tgt_left, tgt_up)` directly from target bind joint positions (`Head - Hips` and `LeftUpLeg - RightUpLeg`), then builds the exact `det = +1` change-of-basis `C_SMPL_TO_TGT = [tgt_left | tgt_up | tgt_fwd]` mapping SMPL-H (`+X` Left, `+Y` Up, `+Z` Forward) into target world space.
3. **3D shaft & hand-triad calibration (`O_align`):**
   - For arms and legs, `O_align[b] = minimal_arc_rot(u_tgt, u_smpl)` removes any T-pose vs A-pose offset in 3D before transferring SMPL-H world rotations (`W_tgt = R_smpl_tgt @ O_align[b] @ R_rest[b]`).
   - For hands and 30 finger bones, right-handed anatomical triads align the distal palm/finger shaft AND the palmar normal (derived from `Index1 - Pinky1`, falling back to `Thumb1 - Hand`) so palm-down and palm-forward rigs both flex cleanly along their true anatomical hinge axis.
4. **Hemisphere-aligned Savitzky-Golay smoothing:** Applies a 5-tap cubic Savitzky-Golay filter on sign-aligned quaternions to damp monocular jitter without smearing sharp transitions.
5. **Rotation-invariant leg-ratio scaling & sole grounding:** Estimates the source actor's leg length from `local_joints_positions` (falling back to canonical SMPL-H rest joints), scales global root travel by `s_leg = target_leg_len / smpl_leg_len`, and seats feet cleanly on `floor_z` using true ankle/toe rest clearances while preserving vertical jump lift.

---

## 3. Optional KinRef `C_GEO` Bridge (`reachkit/kinref_bridge.py`, `integrations/kinref_modal.py`)

When limbs clip into the character's own torso or hips on dense choreography, optional KinRef `C_GEO` refines poses against the target character's own bind mesh:

- **`pack_kinref_bundle`:** Calibrates A-pose arms into T-pose, transforms target world coordinates into fairmotion `+Y`-up / `+Z`-forward centimeters, stratifies 1,600 farthest-point proxy vertices across 8 semantic body parts, collapses finger weights into the core body hierarchy (+ synthetic `LeftHand_End`/`RightHand_End`), and asserts `< 1e-5 m` round-trip accuracy.
- **Critical upstream KinRef invariants preserved in `integrations/kinref_modal.py`:**
  1. Call `skel.root_joint.set_xform_global_recursive(rest[0].copy())` before `motion_2_states(motion)`, otherwise non-zero rest root offsets drift from the mesh bind pose.
  2. Never wrap `model(source, target, ...)` inside `torch.no_grad()`: `use_jacobian=True` differentiates posed proxy vertices with respect to the latent.
- **`unpack_kinref_output`:** Unrolls `(geo_fk, geo_r)` (or `q_hat`) back into REACH target world meters and replays all unmapped child chains (30 finger bones, secondary bones) cleanly on top of the refined wrists/parents.

---

## 4. Optional Cropped-ROI Hand Tracking & Bilateral Chirality (`reachkit/hands.py`, `integrations/track_hands_cropped.py`)

- **Two-stage 2x cropped ROI:** Uses coarse PoseLandmarker wrist boxes to extract aspect-preserving square crops around each wrist, upscales 2x, and runs MediaPipe 21-point 3D HandLandmarker directly on the zoomed crop, recovering `~0.25-0.33 rad` finger articulation.
- **Unified 5x4 angle convention:** `[Thumb, Index, Middle, Ring, Pinky] x [mcp/opp, pip/ip1, dip/ip2, splay/fold]`. Signed palmar projection separates palmward flexion (`> 0`) from dorsal hyperextension (`0`).
- **Auto-calibrated bilateral chirality (`blender/_rig_io.py`, `reachkit/hands.py`):**
  - Given each hand's rest-pose orthonormal frame `(x_rig = palm_nrm, y_rig = sgn * finger_dir, z_rig = radial_thumb)` (auto-detected per rig so `-Y`-facing palm-down rigs, `+X`-facing palm-forward rigs, and A-pose rigs all agree):
    - Finger curl around `z_rig`: **ODD** (`-sgn * curl`)
    - Finger splay around `x_rig`: **ODD** (`+sgn * splay`)
    - Thumb opposition around `y_rig`: **EVEN** (`+fold` on **BOTH** Left and Right hands, composed outermost after `z_rig`/`x_rig`)
  - Projecting rig-space axes through `bone.matrix_local.to_3x3().inverted()` ensures arbitrary bone rest rolls never skew finger curls sideways.

---

## 5. Optional Hand Skinning QA (`blender/upgrade_hand_rig.py`, `blender/hand_microscope.py`)

When a character's default auto-rigged hands exhibit cross-finger bleed or knuckle detachment:
- `upgrade_hand_rig.py` builds continuous geodesic `Palm <-> Finger1` smoothstep ramps, runs 8 passes of bidirectional Laplacian diffusion (routing foreign-finger neighbor weights strictly to `Palm` for `0.0%` cross-finger bleed), clamps to `<= 4` influences/vertex for lossless glTF 2.0 export, and enables Dual Quaternion volume preservation.
- `hand_microscope.py` renders a 6-pose (`Rest`, `Splay`, `Fist`, `Peace`, `Pinch`, `Peekaboo`) x 2-view (`Palm`, `3/4 Side`) 5-color diagnostic sheet so skinning and thumb chirality bugs are caught immediately.

---

## 6. Optional World-Contact IK (`reachkit/contacts.py`) & Stylized Intent IK (`reachkit/intent.py`)

- **Ground locomotion (`solve_ground_locomotion`):** Computes continuous softmax stance scores from foot height and hip-relative rearward velocity, dead-reckons world XY travel directly from planted stance feet (removing treadmill slide while keeping hops airborne), and locks stance soles to `floor_z` via analytical 2-bone Leg IK using separate ankle and toe sole clearances (`zero` heel burial).
- **4-limb climbing (`solve_world_climb_contacts`):** Uses true ankle-to-sole height (`rest[Foot, 2, 3]`, never toe height), co-registers ladder rungs or rock ledges into `world_contacts.json`, deconflicts `LF`/`RF` swing windows (`double_airborne_frames == 0`), and uses scale-adaptive non-singular knee poles + outward swing arcs.
- **Stylized intent anchors (`solve_intent_retargeting`):** Optional beat-level IK in live target-character `head`/`chest`/`hips` frames with cooperative clavicle shrug/protraction, C1-smooth skull clearance, and bilateral palm-center separation (`Pass 2b`) for short-armed stylized rigs.
