# Validation & Honest Limits

## 1. Automated CPU Test Suite

Run from the repository root with zero GPU, Blender, or external character downloads:

```bash
python -m pip install -e ".[preview]"
python -m unittest discover -s tests -v
reach demo --output runs/demo
```

Verified invariants covered in `tests/`:
- **Universal bone resolution & retargeting (`tests/test_retarget.py`):**
  - Resolves Mixamo (`mixamorig:*`), plain (`Hips`/`LeftArm`), Blender (`.L`/`.R`), VRM (`J_Bip_*`), UE5 (`pelvis`/`thigh_l`), and custom `--bone-map` overrides.
  - Verifies `retarget_smplh_to_rig` across diverse characters: `1.80 m` `-Y`-facing T-pose adult, `1.65 m` `-Y`-facing 45-degree A-pose anime teen (plain bone names), `1.15 m` `+X`-facing chibi, `22`-bone body-only rig, and `Root -> Hips` hierarchies.
  - Asserts A-pose arm alignment matches SMPL-H pose within `< 5 deg`, global XY travel scales accurately by `s_leg`, feet ground cleanly on `floor_z = 0.0` without heel burial, jumps lift cleanly above ground, SLERP resampling preserves duration, and `--hands` integrates cropped hand angles.
- **KinRef `C_GEO` pack/unpack round-trip (`tests/test_kinref_bridge.py`):**
  - Verifies `pack_kinref_bundle` -> `unpack_kinref_output` recovers exact world SE(3) transforms (`< 1e-4 m`) on both `-Y`-facing A-pose and `+X`-facing rigs, for both `(geo_fk, geo_r)` and `q_hat` output schemas, while preserving all 30 unmapped finger chains cleanly.
- **Bilateral hand chirality (`tests/test_hands.py`):**
  - Verifies `Y_RIG` thumb opposition is EVEN (`Left == Right > 0`) while `Z_RIG` curl and `X_RIG` splay are ODD (`Left == -Right`), and checks 20-DOF landmark extraction across curled, straight, and hyperextended digits.
- **Analytical 2-bone IK & world contacts (`tests/test_contacts.py`):**
  - Asserts `< 0.1 mm` 2-bone IK reach, exact bone-length preservation, zero-skate walk dead-reckoning (`< 12 mm` locked skate, `> 0.8 m` world travel), `double_airborne_frames == 0` on ladder & rock climbs across clip lengths `T=8..144` and both chibi & adult scales, and non-Mixamo bone support.
- **Cross-proportion intent retargeting (`tests/test_intent.py`):**
  - Asserts `< 2.5 cm` beat anchor accuracy on short arms, skull clearance enforcement, cooperative clavicle shrug, bilateral palm separation, and smooth transitions.
- **CLI round-trip (`tests/test_cli.py`):**
  - Verifies `reach demo`, `reach retarget`, `reach kinref-pack`, `reach kinref-unpack`, `reach intent`, and `reach contact` end-to-end, including overwrite protection and clear non-zero exit codes on invalid inputs.

## 2. Blender 5.2 End-to-End Verification

Every release is additionally verified empirically in headless **Blender 5.2** on real FlowHMR SMPL-H captures and multi-format rigs (`.blend`, `.glb`, `.fbx`), checking:
- `export_canonical_npz.py --rest-only --include-mesh` -> `reach retarget` -> `reach kinref-pack` / `unpack` -> `bake_motion.py` -> `verify_glb.py` round-trip.
- Exact `< 0.1 mm` world-transform fidelity across `0.01`-scaled Mixamo FBX imports and `1.0`-scaled `.glb` rigs, including `-Y`-facing A-pose hand gesture chirality.
- Unified single-clip `.glb` export verified by fresh-scene Blender re-import (`blender/verify_glb.py`).

## 3. Known Limitations (Honest WIP Notes)

- **Work-in-progress status:** REACH is built for active personal production workflows and is not yet a turnkey one-click studio app. Expect to inspect `retarget_report.json` and preview baked `.glb` clips in Blender.
- **FlowHMR upstream dependencies:** Running Stage 1 from raw video requires installing upstream FlowHMR, Meta SAM 3D Body (HuggingFace access), VGGT, and SMPL-H (MPI registration) on either a local CUDA GPU or a Modal volume. REACH intentionally does not redistribute those weights.
- **Monocular FlowHMR hands are mostly relaxed:** At full-body framing, FlowHMR finger motion stays around `~0.005 rad` std. Close-up expressive finger animations require running the optional `integrations/track_hands_cropped.py` pass (which can still struggle under heavy hand-on-hand occlusion).
- **Non-humanoid / exotic rigs:** Quadrupeds, multi-arm creatures, and rigs with custom twist-bone chains outside standard humanoid topologies are not yet handled automatically (use `--bone-map` for custom humanoid bone names).
- **Out of scope:** Secondary cloth/skirt simulation, hair physics, facial blendshapes, and lookdev shaders belong in your downstream DCC/engine stage rather than REACH.
