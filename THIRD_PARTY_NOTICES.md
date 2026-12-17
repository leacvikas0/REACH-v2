# Third-Party Research and Dependencies

REACH is an independent work-in-progress mocap and retargeting toolkit. Its name and repository do not imply author endorsement or official reproduction of any cited paper or upstream project.

This repository does not vendor FlowHMR source or weights, SAM 3D Body checkpoints, VGGT weights, KinRef source or checkpoints, fairmotion, MediaPipe model weights, SMPL-H/MANO meshes or parameters, third-party character assets, or published paper PDFs. Obtain all upstream models and code directly from their authors and follow each project's own license and terms of use:

- **FlowHMR** (`flowhmr/flowhmr`, arXiv:2610.03691): monocular video-to-SMPL-H 3D motion capture.
- **SAM 3D Body** (Meta AI / HuggingFace): body perception model required upstream by FlowHMR.
- **KinRef / Kinematic Refinement** (`seokhyeonhong/kinematic-refinement`, SIGGRAPH Asia / ACM TOG): optional geometry-aware skinned motion retargeting refinement (`C_GEO`).
- **fairmotion** (`facebookresearch/fairmotion`, Meta Platforms, Inc.): skeleton and motion state graph library used inside KinRef.
- **MediaPipe HandLandmarker** (`google-ai-edge/mediapipe`, Apache-2.0): 21-point 3D hand landmark model downloaded on demand by the optional cropped-ROI hand tracker.
- **SMPL-H / MANO** (Max Planck Institute for Intelligent Systems): parametric articulated body and hand representation used upstream by FlowHMR.
- **Blender 5.2+** (GPL-3.0-or-later): optional external 3D runtime for the standalone scripts in `blender/`.
- **NumPy** and **SciPy** (BSD), optional **Pillow**, **OpenCV**, **Modal**, and **ffmpeg** remain under their own licenses and are installed separately.

The Python toolkit (`reachkit/`), Blender adapters (`blender/`), integration scripts (`integrations/`), synthetic fixtures (`examples/synthetic/`), technical diagrams (`docs/diagrams/`), and tests (`tests/`) are covered by REACH's MIT `LICENSE`.
