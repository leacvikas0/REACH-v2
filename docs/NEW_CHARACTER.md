# Onboarding a New Character

REACH is designed to work across diverse humanoid characters (realistic adults, anime teens, stylized chibis, T-pose or A-pose, `-Y`-facing or `+X`-facing, `.glb`, `.fbx`, or `.blend`) with minimal per-character setup.

## 1. Export the Rest Skeleton (Required)

Run `blender/export_canonical_npz.py --rest-only` directly on your character's `.glb`, `.gltf`, `.fbx`, or `.blend`:

```bash
blender --background --factory-startup --python-exit-code 1 --python blender/export_canonical_npz.py -- \
  --input characters/my_character.glb \
  --rest-only \
  --include-mesh \
  --output runs/char_rest.npz
```

- Pass `--armature <ObjectName>` only if the file contains multiple armatures.
- Omit `--include-mesh` if you do not plan to run KinRef `C_GEO`.

## 2. Check Bone Resolution & Bind Orientation

Run a test retarget with any `flowhmr_latest.npz` and inspect `*_report.json`:

```bash
reach retarget \
  --flowhmr runs/flowhmr_latest.npz \
  --rig-npz runs/char_rest.npz \
  --fps 24 \
  --output runs/char_retargeted.npz
```

Verify three fields in `runs/char_retargeted_report.json`:
1. **`mapped_body_joints`:** Should be `20-22` (or `18+` on rigs lacking toes or clavicles). If lower, inspect `names` inside `char_rest.npz`, create a small `bone_map.json` (see [DATA_FORMAT.md](DATA_FORMAT.md)), and pass `--bone-map bone_map.json`.
2. **`detected_rest_fwd` and `detected_rest_left`:** Confirms REACH automatically detected your rig's bind facing (e.g. `[0, -1, 0]` for standard Mixamo/Blender `-Y`-facing rigs or `[1, 0, 0]` for `+X`-facing rigs). No manual root pre-rotation is needed.
3. **`leg_scale_ratio`:** Check that `target_leg_len_m` looks physically right for your character (`~0.80-0.95 m` adult, `~0.65-0.78 m` anime teen, `~0.35-0.45 m` chibi). If it looks 100x too big or small, check your character's unit scale in Blender before exporting.

## 3. Optional: Check Hand Skinning Before Close-Up Hand Clips

Default auto-rigged hands often suffer from cross-finger bleed or knuckle tearing under deep fist/pinch bends. If your character has articulated fingers and will be viewed up close:

1. Upgrade hand vertex weights (glTF-safe `<= 4` influences/vertex, Dual Quaternion volume preservation, `0%` cross-finger bleed):
   ```bash
   blender --background --factory-startup --python-exit-code 1 --python blender/upgrade_hand_rig.py -- \
     --input characters/my_character.glb \
     --output characters/my_character_v5_hands.blend \
     --left-mesh BodyMesh --right-mesh BodyMesh
   ```
   *(Works on both separate hand meshes and combined single-mesh characters without disturbing forearm/body weights.)*
2. Inspect all 6 stress poses (`Rest`, `Splay`, `Fist`, `Peace`, `Pinch`, `Peekaboo`) on both Left and Right hands:
   ```bash
   blender --background --factory-startup --python-exit-code 1 --python blender/hand_microscope.py -- \
     --input characters/my_character_v5_hands.blend \
     --hand-mesh BodyMesh --side Left \
     --output runs/hand_microscope_L.png
   ```

## 4. Optional: Measure `rig.json` Only If Using `reach intent`

Only needed when a short-armed stylized character requires `reach intent` beat anchors (see `examples/synthetic/rig.json`):
- `arm_length_m`: `|ForeArm - Arm| + |Hand - ForeArm|`
- `ankle_sole_height_m`: `rest[LeftFoot, 2, 3]` from outsole bottom `Z = 0` to ankle joint
- `skull_clearance_m`: head radius from `Head` origin to front of face/hair

## 5. Bake & Verify Unified Single-Clip `.glb`

```bash
blender --background --factory-startup --python-exit-code 1 --python blender/bake_motion.py -- \
  --rig characters/my_character.glb \
  --npz runs/char_retargeted.npz \
  --output-glb runs/my_character_animated.glb

blender --background --factory-startup --python-exit-code 1 --python blender/verify_glb.py -- \
  --glbs runs/my_character_animated.glb
```

Open `my_character_animated.glb` (or render key frames in Blender) to visually verify foot grounding, arm pose, and hand orientation.
