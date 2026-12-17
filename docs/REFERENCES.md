# Research Credits and Upstream Projects

REACH is independent experimental software. It does not claim the upstream mocap, retargeting, or hand-tracking models listed below as original research, nor does it imply endorsement by their authors. Obtain upstream repositories, weights, and datasets directly from their original sources.

## Monocular Video-to-3D Motion Capture

- **FlowHMR:** *"FlowHMR: Physically Plausible Motion Capture from Video"* (arXiv:2610.03691). [Official repository](https://github.com/flowhmr/flowhmr) · [Project page](https://flowhmr.github.io/).
  - Provides global 52-joint SMPL-H motion recovery from monocular video via flow matching, GRPO post-training, SAM 3D Body, and VGGT camera estimation. REACH provides thin invocation helpers (`integrations/flowhmr_modal.py`, `integrations/flowhmr_runner.py`).
- **SAM 3D Body:** Meta AI (required upstream by FlowHMR via HuggingFace).
- **VGGT:** Visual Geometry Grounded Transformer camera/depth frontend used upstream inside FlowHMR.

## Geometry-Aware Skinned Motion Retargeting

- **KinRef (Kinematic Refinement):** Seokhyeon Hong et al., *"Skinned Motion Retargeting via Artifact-driven Kinematic Prior Refinement"*, SIGGRAPH Asia / ACM Transactions on Graphics. [Official repository](https://github.com/seokhyeonhong/kinematic-refinement).
  - Provides optional target-side geometric artifact refinement (`C_GEO`, `use_static=True, use_jacobian=True`). REACH provides the generic pack/unpack bridge (`reachkit/kinref_bridge.py`) and Modal CPU runner (`integrations/kinref_modal.py`).
- **fairmotion:** Meta / Facebook AI Research. [Official repository](https://github.com/facebookresearch/fairmotion).
  - Provides the underlying `Skeleton`, `Joint`, and `Motion` state representations inside KinRef.

## 3D Hand Tracking & Parametric Body Models

- **MediaPipe HandLandmarker & PoseLandmarker:** Google AI Edge. [Official repository](https://github.com/google-ai-edge/mediapipe).
  - Used strictly for optional 2x cropped-ROI close-up finger recovery (`integrations/track_hands_cropped.py`). Never used for full-body mocap in REACH.
- **SMPL-H & MANO:** Max Planck Institute for Intelligent Systems. [Project page](https://mano.is.tue.mpg.de/).
  - Parametric 52-joint articulated body and hand representation used upstream by FlowHMR.

## DCC & Compute Tooling

- **Blender 5.2+:** [blender.org](https://www.blender.org/) (headless `bpy` rest-pose export, motion baking, hand skinning QA, and glTF 2.0 `.glb` verification).
- **Modal:** [modal.com](https://modal.com/) (ephemeral cloud L40S GPU and CPU workers for optional remote FlowHMR and KinRef runs).

## Citing REACH

Use `CITATION.cff` for this software release, and cite the relevant upstream research papers (FlowHMR, KinRef, SMPL-H/MANO, MediaPipe) alongside it.
