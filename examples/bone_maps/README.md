# Rig Bone Maps & Intent Presets

`reach retarget`, `reach contact`, `reach intent`, `reach kinref-pack`, and `blender/bake_motion.py` auto-resolve standard humanoid skeletons (**Mixamo**, **plain** `Hips`/`LeftArm`, **Blender `.L/.R`**, **Rigify `DEF-`**, **VRM 0.x/1.0**, and **UE5**) automatically with zero configuration.

Use `--bone-map examples/bone_maps/custom_template.json` (edit the right-hand bone names to match your armature) only when your character uses unusual/custom bone names and `retarget_report.json` shows fewer than `18` mapped body joints.
