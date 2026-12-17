# Native 3D Hand Capture & MANO-to-SMPL-H Integration Research Report

**Scope:** Deep source-code inspection and equation-level design for replacing MediaPipe 20-DOF heuristic hand tracking (`integrations/track_hands_cropped.py`) with native 3D hand rotation capture feeding FlowHMR SMPL-H (`poses (T, 52, 3)`) and REACH (`reachkit/retarget.py`).

---

## 1. Executive Verdict: Clear Winner & Quantitative Comparison

### Winner: **`rolpotamias/WiLoR` (CVPR 2025)** for native 3D SMPL-H hand capture

**Why WiLoR wins decisively on accuracy, cleanliness, and zero-loss SMPL-H alignment:**
1. **Exact native MANO parameterization (`1:1` with SMPL-H):** WiLoR directly regresses `global_orient (B, 1, 3, 3)` and `hand_pose (B, 15, 3, 3)` in **`flat_hand_mean=True` local SO(3) matrices** matching `SMPL-H` joints `22..36` (Left) and `37..51` (Right) in exact `[Index, Middle, Pinky, Ring, Thumb]` order. Zero IK, zero optimization fitting, zero `hands_mean` offset subtraction, zero loss of thumb CMC opposition/roll or MCP splay.
2. **Higher hand accuracy & robustness than both SAM-3D-Body and MediaPipe:** On FreiHAND, Meta's own SAM 3D Body paper (`arXiv:2602.15989`, Table 4) confirms WiLoR outperforms `3DB-DINOv3` by **1.1 mm PA-MPVPE** (5.1 mm vs 6.2 mm) and **+8.8 pts F@5** (0.825 vs 0.737). On in-the-wild hand detection (`arXiv:2409.12259`, Table 1), WiLoR's dedicated YOLO detector (`detector.pt`, 138 FPS) achieves **62.48 AP@0.5** on COCO-Whole vs **15.43** for MediaPipe (**4.05×** higher), and **96.06 AP@0.5** on WHIM vs **53.09** for MediaPipe.
3. **Why FlowHMR's existing SAM-3D-Body tokens do not solve hands:** We inspected local FlowHMR outputs directly:
   - `12_tiktok_magnetic/flowhmr_latest.npz` (`T=240`, 30 fps): Left/Right finger temporal std = **`0.0050 / 0.0054 rad` (~0.3°)**, max total range across 8 seconds = **`0.052 rad` (3.0°)** — completely frozen mean hands despite FlowHMR ingesting `sam3d_feat.pt (240, 3072)` (`[body_1024, lhand_1024, rhand_1024]`).
   - `mina_muslin/flowhmr_latest.npz` (`T=240`, 30 fps): Left/Right finger temporal std = **`0.048 / 0.057 rad` (~3°)** — heavily damped near mean pose.
4. **Why extracting SAM-3D-Body's `decoder_hand` directly is structurally inferior for SMPL-H:**
   - `decoder_hand` outputs **MHR** (Momentum Human Rig) parameters (`54`-dim continuous → `27` anatomically constrained Euler DOFs across **16** hand joints per hand with non-zero `joint_prerotations`, 1-DOF hinge axes, and a 4-joint thumb/metacarpal chain inside a 127-joint rig), **not** MANO.
   - There is **no closed-form algebraic bijection** from MHR's 16-joint prerotated skeleton to SMPL-H's 15-joint 3-DOF MANO skeleton. Meta's own `facebookresearch/MHR` conversion tool (`tools/mhr_smpl_conversion/conversion.py`) must run **iterative barycentric mesh-fitting optimization** (160 Adam + 300 Adam, or 160 Adam + 3 Levenberg-Marquardt steps: **65–78 ms/frame on A100**, **240–590 ms/frame on 16-core CPU**, introducing **3.1°–9.4° joint-angle fitting error** and **0.89–0.99 cm** surface error).
   - Furthermore, SAM-3D-Body's hand pipeline has hard failure modes on full-body video: its crop detector uses 2 body-decoder tokens rather than a dedicated hand detector, `sam3d_body.py:1317` hard-rejects hand crops with `bbox_scale <= 64 px` (which rejects normal hands in `540×720` full-body dance clips like `muslin.mp4` where hands are ~40–55 px wide!), `sam3d_body.py:1548-1556` applies binary `torch.where` snaps instead of smooth blending, and upstream `sam3d_body.py:1363-1368` even contains a bug dividing `right_kps_dist` by `batch_lhand["bbox_scale"]` and `left_kps_dist` by `batch_rhand["bbox_scale"]`.
5. **Licensing caveat (important for commercial downstream products like games):**
   - **WiLoR (`rolpotamias/WiLoR`)** model weights are **CC-BY-NC-ND 4.0** (`license.txt`), plus **MANO** (MPI non-commercial research license) and **Ultralytics** (AGPL-3.0). Perfect for internal R&D, REACH benchmarks, and non-commercial research; **cannot** be bundled commercially without licensing clearance.
   - **SAM 3D Body (`facebookresearch/sam-3d-body`)** is under Meta's **SAM License** (permits commercial use & derivative works subject to SAM License terms; MHR itself is **Apache-2.0**), while FlowHMR's SMPL-H body model itself is already MPI research-licensed. If a commercial-clean fallback is ever needed later, MHR→rig direct retargeting (bypassing SMPL-H/MANO completely) is the path, not MHR→MANO.

### Side-by-Side Technical Comparison

| Criterion | **WiLoR (CVPR 2025)** | **SAM-3D-Body (`decoder_hand` / MHR)** | **Cropped-ROI MediaPipe (`track_hands_cropped.py`)** |
|---|---|---|---|
| **3D Hand Representation** | **Native MANO**: `global_orient (1,3,3)` + `hand_pose (15,3,3)` (`45` local DOFs, `flat_hand_mean=True`) | **MHR**: `54`-dim cont → `27` Euler DOFs across **16** hand joints + prerotations in 127-joint rig | **21×3 world landmarks** → heuristic 20-DOF `5×4` curl/splay/thumb-fold angles (`reachkit/hands.py`) |
| **Mapping to SMPL-H `22..51`** | **Exact 1-to-1 algebraic copy** (`R_L = M R M`, `R_R = R`), 0.00 mm error | **No algebraic bijection**; requires mesh-fitting optimization (`conversion.py`: 65–78 ms/frame A100, 3–9° error) or lossy IK | Bypasses SMPL-H `22..51` entirely via `bake_motion.py` finger override (`finger_override_names`) |
| **FreiHAND Accuracy** (`arXiv:2602.15989` Tbl 4 / `2409.12259` Tbl 3) | **PA-MPVPE 5.1 mm**, **PA-MPJPE 5.5 mm**, **F@5 0.825**, F@15 **0.993** | PA-MPVPE 6.2 mm, PA-MPJPE 5.5 mm, F@5 0.737, F@15 0.988 | Not evaluated on MANO mesh; noisy depth/twist under foreshortening & side views |
| **HO3D Occlusion / Temporal Jitter** (`2409.12259` Tbl 4 & 6) | **PA-MPJPE 7.5 mm**, **Jitter 5.92** (3.45× smoother than HaMeR 20.43), RTE 0.07 | Trained w/ heavy hand-object + multi-view data; single-frame binary gating causes hard snaps on threshold crossings | Frequent dropouts on motion blur & self-occlusion; no wrist orientation output |
| **Hand Detector** | Dedicated YOLOv8m `detector.pt` (51 MiB, **138 FPS**): COCO-Whole **62.48 AP@0.5**, WHIM **96.06 AP@0.5** | Body-decoder 2-token box head (`_get_hand_box`), rejects boxes $\le 64$ px (`sam3d_body.py:1317`) | PoseLandmarker wrist heuristic + HandLandmarker: COCO-Whole **15.43 AP@0.5**, WHIM **53.09 AP@0.5** |
| **Wrist Orientation** | Native 3D `global_orient (3,3)` in camera frame (supports full wrist + forearm twist fusion) | Native MHR wrist global rot (`joint_global_rots[:, 78/42]`), fused via hard `thresh_wrist_angle=1.4 rad` | **None** (leaves wrists entirely to FlowHMR) |
| **Runtime (240 frames, 2 hands = 480 crops on Modal L40S)** | **~6–10 s total** (FP16 + `skip_blocks=True`, batch 32, no `pyrender`, no `torch.compile`) | Tokens already computed by FlowHMR (`sam3d_feat.pt`), **but** decoding + MHR→SMPL-H optimization adds ~16–30 s GPU + complex deps | ~15–25 s CPU |
| **License** | Code+weights: **CC-BY-NC-ND 4.0**; Ultralytics AGPL-3.0; MANO MPI NC | **SAM License** (Meta) + **Apache-2.0** (MHR); gated HF approval required | **Apache-2.0** |

---

## 2. Deep Source Audit of `rolpotamias/WiLoR` & `facebookresearch/sam-3d-body`

### 2.1 `rolpotamias/WiLoR` Architecture & Exact Tensors
Inspected directly from `github.com/rolpotamias/WiLoR`:
- **Detector (`demo.py:35,53-60`)**: `ultralytics.YOLO('./pretrained_models/detector.pt')`, `conf=0.3`. Class index `det.boxes.cls`: **`0.0` = Left hand (`is_right=0`), `1.0` = Right hand (`is_right=1`)**.
- **Crop Preprocessing (`wilor/datasets/vitdet_dataset.py:40-99`, `wilor/datasets/utils.py:317-360`)**:
  - `center = (xyxy[2:4] + xyxy[0:2]) / 2.0`, `scale = rescale_factor * (xyxy[2:4] - xyxy[0:2]) / 200.0` (`rescale_factor = 2.0` in `demo.py:22`; `2.5` default in `ViTDetDataset:23`).
  - `bbox_size = expand_to_aspect_ratio(scale * 200, [192, 256]).max()`.
  - Anti-aliasing Gaussian blur when `downsampling_factor = (bbox_size / 256) / 2.0 > 1.1` (`sigma = (downsampling_factor - 1)/2`).
  - **Left-hand horizontal flip (`vitdet_dataset.py:62`, `utils.py:341-343`)**: when `right == 0`, flips full image horizontally (`img[:, ::-1, :]`) and reflects box center `c_x = img_width - c_x - 1`, then warps to `256×256` RGB tensor normalized with ImageNet mean/std `[0.485, 0.456, 0.406] / [0.229, 0.224, 0.225]`.
  - **Pitfall in `warmshao/WiLoR-mini`:** `wilor_mini/models/wilor.py:37` does `x = x.flip(dims=[-1])` (expecting BGR), whereas its own `README.md` passes RGB (`cv2.COLOR_BGR2RGB`), swapping R/B channels! Furthermore `WiLoR-mini` lacks `--fast` depth pruning (`skip_blocks`). **Use official `rolpotamias/WiLoR` model modules directly (with `init_renderer=False` to drop `pyrender`/EGL).**
- **Backbone + RefineNet Forward Pass (`wilor/models/wilor.py:97-160`, `vit.py:227-400`, `refinement_net.py:148-203`)**:
  1. Crops horizontal sides to `256×192` (`x[:, :, :, 32:-32]`), feeds 192 patch tokens (`16×12`, `embed_dim=1280`) concatenated with 18 learnable init tokens (`16` pose tokens in 6D + `1` shape token `10`-d + `1` cam token `3`-d, initialized from `mano_data/mano_mean_params.npz`) into 32-layer ViT-Huge (`num_heads=16`).
  2. Coarse MANO pass (`wilor.py:120-126`): runs `self.mano(**temp_mano_params, pose2rot=False)` to generate coarse `temp_vertices (B, 778, 3)`. **Note:** this means `MANO_RIGHT.pkl` is **strictly required during forward inference**, not just for rendering.
  3. Multi-scale `RefineNet` (`refinement_net.py:164-202`): 3-scale DeConv pyramid (`1280 → 640 → 320 → 160`, concatenated dim `1120`), projects `temp_vertices` onto all 3 feature maps via `perspective_projection`, max-pools vertex-aligned features, predicts residual `delta_pose (B, 96)`, `delta_betas (B, 10)`, `delta_cam (B, 3)`, adds to coarse 6D pose feats, converts via `rot6d_to_rotmat` (`wilor/utils/geometry.py:47-62`) into `SO(3)` rotation matrices:
     - `out['pred_mano_params']['global_orient']`: `(B, 1, 3, 3)` — right-hand canonical wrist rotation in **OpenCV camera frame** (`+X` right, `+Y` down, `+Z` into scene).
     - `out['pred_mano_params']['hand_pose']`: `(B, 15, 3, 3)` — 15 local finger joint rotations in **exact MANO / SMPL-H order**.
     - `out['pred_mano_params']['betas']`: `(B, 10)` — MANO hand shape PCA.
     - `out['pred_cam']`: `(B, 3)` = `[s, t_x, t_y]` weak-perspective crop camera (`pred_cam[:, 1]` must be multiplied by `2*is_right - 1` before `cam_crop_to_full`).
     - `out['pred_keypoints_3d']`: `(B, 21, 3)` (reordered into OpenPose/MediaPipe 21-joint layout ONLY inside `mano_wrapper.py:20,35` via `mano_to_openpose`; `hand_pose` itself is **NOT** reordered!).
     - `out['pred_vertices']`: `(B, 778, 3)`.
- **`--fast` Acceleration (`demo.py:29-33`, `vit.py:227-228,364-365`)**:
  - Sets `model = model.half()`, `model.backbone.skip_blocks = True` (drops 5 of 32 ViT blocks: `blocks_to_skip[:5] = [25, 27, 26, 23, 24]`), and `torch.compile(model.backbone)` → **1.6× faster** with only **~0.05 mm Δ-MPJPE** (`README.md:30`).
  - **Modal single-clip engineering note:** On short single-use Modal GPU containers (240 frames = 480 crops = ~15 batches of 32), `torch.compile` adds ~15–25 s cold compilation overhead that exceeds eager FP16 inference (~3–5 s)! Use **`model.half()` + `model.backbone.skip_blocks = True` WITHOUT `torch.compile`** for single-clip runs; enable `torch.compile` only on persistent warm workers.
- **Critical `flat_hand_mean` Verification (No Double-Mean Bug!):**
  - `wilor/models/mano_wrapper.py:11` subclasses `smplx.MANOLayer`.
  - In `vchoutas/smplx/smplx/body_models.py:1730-1763`, `MANOLayer.forward(..., pose2rot=False)` passes `torch.cat([global_orient, hand_pose], dim=1)` **directly** to `lbs(..., pose2rot=False)` and **never adds `self.pose_mean` / `self.hand_mean`**! (Confirmed also by `mano_mean_params.npz`: `pose[6:12]` for Index1 is already a ~24° curved rotation, not identity).
  - In `flowhmr/core/bodymodels/smpl_skeleton.py:328-357`, `SMPLSkeleton.forward()` passes `poses (T, 52, 3)` directly to `batch_rodrigues` → `batch_rigid_transform` without adding `left_hand_mean`/`right_hand_mean`.
  - In `REACH/reachkit/retarget.py:353-361`, `retarget_smplh_to_rig()` applies `Rotation.from_rotvec(poses_raw)` directly to flat T-pose rest joints.
  - **Result:** Both WiLoR and FlowHMR/REACH operate in **`flat_hand_mean=True` (zero = flat open T-pose)**. Do **NOT** add or subtract `hands_mean`.

### 2.2 `facebookresearch/sam-3d-body` (`decoder_hand` / MHR) Inside FlowHMR
Inspected directly from `facebookresearch/sam-3d-body`, `facebookresearch/MHR`, and pinned `flowhmr/flowhmr` (`534f5a1f`):
- **What FlowHMR currently runs (`flowhmr/utils/lite_sam_infer.py:57-143`):**
  1. Runs `model.forward_step(body_batch, decoder_type="body")` to get `body_token (1024)` + predicted `left_boxes, right_boxes = model._get_hand_box(body, geometry)`.
  2. Horizontally flips left-hand crops (`image[:, ::-1]`), runs `model.forward_step(hand_batch, decoder_type="hand")`, and raises `_HandTokensReady` in a forward hook on `model.decoder_hand` to capture `lhand_token (1024)` and `rhand_token (1024)` — **discarding** `pose_output_hand` before `sam3d_body.py`'s wrist IK and fusion.
  3. Note: `PromptableDecoder.forward()` (`promptable_decoder.py:165-175`) actually already calls `self.head_pose_hand(pose_token, init_pose)` on the final layer before the hook fires — and you can even feed cached `*_sam3d_feat.pt[:, 1024:2048]` / `[:, 2048:3072]` straight into `head_pose_hand` in ~5 ms!
- **Why MHR hand outputs still do not map cleanly to SMPL-H:**
  1. `MHRHead` (`mhr_head.py:52,88-95,136-161`) predicts `54` continuous hand parameters per hand → `compact_cont_to_model_params_hand` (`mhr_utils.py:165-204`) unpacks them into **`27` Euler DOFs across `16` MHR joints per hand** with DOF pattern `[3, 1, 1,  3, 1, 1,  3, 1, 1,  3, 1, 1,  2, 3, 1, 1]` (4 fingers × `{3-DOF MCP, 1-DOF PIP, 1-DOF DIP}` + 4-segment thumb/metacarpal chain `{2, 3, 1, 1}`).
  2. MHR's skeleton (`mhr/_torch_rig.py:133-143`) composes each joint's local rotation as $q_{\text{local},j} = q_{\text{prerot},j} \otimes q_{\text{XYZ}}(\theta_j)$ with **non-identity `joint_prerotations`** and distinct rest bone orientations (`127` joints total; forearms/wrist-twists/wrists are MHR indices `[76, 77, 78]` left and `[40, 41, 42]` right, with `mhr_head.py:102` storing a special `local_to_world_wrist` matrix for the hand-only head).
  3. In `sam3d_body.py:1265-1272`, left-hand unflipping copies MHR joint `42` → `78` and negates rows `[1, 2]` of `joint_global_rots[:, 78]` (`joint_global_rots[:, 78, [1, 2], :] *= -1` — specific to MHR's local wrist frame!) and copies the 54-dim hand vector directly into the left slot (relying on MHR's built-in symmetric left/right `joint_prerotations`).
  4. Converting MHR → SMPL-H/SMPL-X requires `facebookresearch/MHR/tools/mhr_smpl_conversion/conversion.py` (vertex correspondence + iterative Adam/LM fitting), NOT an analytic joint copy — slow, lossy, and adds another optimization stage with 3°–9° joint-angle drift.

---

## 3. Exact MANO-to-SMPL-H Joint Index Mapping & Left-Hand Reflection Math

### 3.1 Exact 1-to-1 Joint Index Table (Verified Against `MANO_RIGHT.pkl` & REACH `reachkit/skeleton.py`)

Inspected `MANO_RIGHT.pkl` (`J_regressor @ v_template` and `kintree_table`) and `REACH/reachkit/skeleton.py:16-46` (`SMPLH_CANONICAL_NAMES`, `SMPLH_PARENTS`, `canonical_smplh_rest_joints`):
- **Rest Coordinate Frame Match (verified numerically to sub-cm template equivalence):**
  - Both `MANO_RIGHT.pkl` and SMPL-H Right Hand (`j[21], j[37..51]`) have **identical canonical T-pose axes**:
    - Fingers extend along **`-X`** (`idx1 = [-0.088, -0.005, +0.021]`, `mid1 = [-0.095, -0.002, -0.003]`, `pnk1 = [-0.069, -0.010, -0.043]`)
    - Dorsal back-of-hand = **`+Y`**, Palmar normal = **`-Y`**
    - Radial / Thumb direction = **`+Z`** (`thm1 = [-0.024, -0.016, +0.026]`, `thm3 = [-0.066, -0.020, +0.064]`)
  - SMPL-H Left Hand (`j[20], j[22..36]`) is the **exact YZ-plane reflection** $M = \mathrm{diag}(-1, 1, 1)$ of the Right Hand:
    - Fingers extend along **`+X`**, Dorsal = **`+Y`**, Palm = **`-Y`**, Radial / Thumb = **`+Z`**.

| WiLoR `pred_mano_params` Slot | Anatomical Finger Joint | SMPL-H **Left** Index (`is_right=0`) | SMPL-H **Right** Index (`is_right=1`) | REACH Canonical Role |
|---|---|---|---|---|
| `global_orient[:, 0]` | Wrist (camera-space root) | `20` *(via wrist fusion §4)* | `21` *(via wrist fusion §4)* | `{Left,Right}Hand` |
| `hand_pose[:, 0..2]` | **Index** MCP, PIP, DIP | `22, 23, 24` | `37, 38, 39` | `{Side}HandIndex{1,2,3}` |
| `hand_pose[:, 3..5]` | **Middle** MCP, PIP, DIP | `25, 26, 27` | `40, 41, 42` | `{Side}HandMiddle{1,2,3}` |
| `hand_pose[:, 6..8]` | **Pinky** MCP, PIP, DIP | `28, 29, 30` | `43, 44, 45` | `{Side}HandPinky{1,2,3}` |
| `hand_pose[:, 9..11]` | **Ring** MCP, PIP, DIP | `31, 32, 33` | `46, 47, 48` | `{Side}HandRing{1,2,3}` |
| `hand_pose[:, 12..14]` | **Thumb** CMC, MCP, IP | `34, 35, 36` | `49, 50, 51` | `{Side}HandThumb{1,2,3}` |

> **Warning:** Note the classic MANO / SMPL-H ordering trap: **Pinky comes BEFORE Ring** (`Index, Middle, Pinky, Ring, Thumb`), whereas `reachkit/hands.py` uses `[Thumb, Index, Middle, Ring, Pinky]`. Because WiLoR's `hand_pose[:, 0:15]` is already in native MANO order, it maps **contiguously** (`hand_pose[0:15] → SMPL-H [22:37]` for Left, `[37:52]` for Right) with **zero index permutation**!

### 3.2 Exact Left-Hand Reflection Formula (Proven Algebraically & Numerically to $10^{-16}$)

When WiLoR processes a **left hand (`is_right == 0`)**, `ViTDetDataset` horizontally mirrors the image crop (`x → W - 1 - x`), corresponding to 3D reflection across the camera YZ plane:
$$S_x = \mathrm{diag}(-1, 1, 1), \qquad S_x = S_x^T = S_x^{-1}, \qquad \det(S_x) = -1.$$

WiLoR predicts right-hand MANO matrices $R_0 = \texttt{global\_orient}$ and $\{R_k\}_{k=1}^{15} = \texttt{hand\_pose}$ in this mirrored space, where forward kinematics places each joint at:
$$\mathbf{p}_{\text{flip}}(k) = \mathbf{p}_{\text{flip}}(p(k)) + \left(R_0 R_{j_1} \cdots R_{p(k)}\right) \mathbf{d}_k^{R}.$$

Unflipping 3D points back into the original unflipped camera space (`demo.py:100-101`: `verts[:,0] *= -1`, `joints[:,0] *= -1`) applies $S_x$ on the left. Inserting $S_x S_x = I$ between every kinematic link:
$$\mathbf{p}_{\text{orig}}(k) = S_x \mathbf{p}_{\text{flip}}(k) = \mathbf{p}_{\text{orig}}(p(k)) + \underbrace{(S_x R_0 S_x)}_{R_0^L} \underbrace{(S_x R_{j_1} S_x)}_{R_{j_1}^L} \cdots \underbrace{(S_x R_{p(k)} S_x)}_{R_{p(k)}^L} \underbrace{(S_x \mathbf{d}_k^R)}_{\mathbf{d}_k^L}.$$

Since $S_x \mathbf{d}_k^R = \mathbf{d}_k^L$ matches SMPL-H's canonical Left Hand rest offsets, the exact proper $SO(3)$ rotation ($\det = +1$) for **both** `global_orient` and all 15 `hand_pose` joints is:

**Rotation-matrix form** (for `rolpotamias/WiLoR` `(..., 3, 3)` tensors):
$$M = \mathrm{diag}(-1, 1, 1) \quad \text{(equivalently } M' = \mathrm{diag}(1, -1, -1) = -M \text{, since } (-M)R(-M) = MRM\text{)}$$
$$R_{\text{left}} = M \, R_{\text{wilor}} \, M = \begin{bmatrix} +r_{00} & -r_{01} & -r_{02} \\ -r_{10} & +r_{11} & +r_{12} \\ -r_{20} & +r_{21} & +r_{22} \end{bmatrix}$$

**Axis-angle form** (for `poses (T, 52, 3)` / `scipy.spatial.transform.Rotation.as_rotvec()`, matching `wilor/datasets/utils.py:394-397` & `wilor_mini/...pipeline.py:141-146`):
$$M [\boldsymbol{\omega}]_\times M = \big[\,\mathrm{diag}(1, -1, -1)\,\boldsymbol{\omega}\,\big]_\times \quad\Longrightarrow\quad \boldsymbol{\omega}_{\text{left}} = \begin{bmatrix} +\omega_x \\ -\omega_y \\ -\omega_z \end{bmatrix}.$$

**Physical sanity check (verified numerically in Python with `0.0` error across `SMPL-H` FK and `reachkit.retarget.retarget_smplh_to_rig`):**
- **Finger curl** (palmward `-Y`): Right `-X` curls palmward via $+R_z(+\theta)$; mirrored Left $+X$ gets $-R_z(+\theta) = R_z(-\theta)$, rotating $[+1, 0, 0] \mapsto [0, -1, 0]$ (**palmward**).
- **Radial finger splay** (toward `+Z` thumb): Right `-X` splays toward `+Z` via $+R_y(+\theta)$; mirrored Left $+X$ gets $R_y(-\theta)$, rotating $[+1, 0, 0] \mapsto [\cos\theta, 0, +\sin\theta]$ (**toward thumb**).
- **Thumb opposition/fold** (palmward from `+Z` toward `-Y`): Both Right and Left fold palmward via **same-sign** $+R_x(+\theta)$, rotating $[0, 0, +1] \mapsto [0, -\sin\theta, \cos\theta]$ (**palmward across palm** — thumbs NEVER mirror backward!).

### 3.3 Seamless REACH Integration Seam (No `bake_motion.py` Rewrite Needed!)
Inspecting `reachkit/retarget.py:295-380` and `blender/bake_motion.py:234-318`:
- `retarget_smplh_to_rig` **already** retargets all 30 SMPL-H finger joints (`22..51`) and wrists (`20, 21`) in full 3-DOF SO(3) onto any humanoid rig (T-pose, A-pose, `-Y`-facing Mixamo, `+X`-facing, VRM, UE5) using anatomical hand/finger world-triads (`o_align[bi_h]`, `o_align[bi_f]`).
- MediaPipe `--hands` (`cropped_hands.npz`) only worked by setting `hand_L/hand_R`, which told `bake_motion.py:263` to **discard** SMPL-H finger rotations and overwrite them with 20-DOF scalar curl curves.
- **Therefore:** Write a pre-retarget fusion step (`fuse_wilor_into_flowhmr(flowhmr_npz, camera_npz, wilor_npz) -> fused_flowhmr.npz`) that writes fused `poses[:, 18:52]` (50/50 forearm twist + fused wrists + 30 WiLoR finger rotvecs) directly into a standard 52-joint SMPL-H `flowhmr_fused.npz`, then run existing `reach retarget --flowhmr flowhmr_fused.npz` **without** `--hands`. Verified numerically: `retarget_smplh_to_rig` maps mirrored L/R MANO curls & thumb opposition onto Mixamo rigs with exact L/R symmetry (`L_idx3 = [+0.7994, 0.0500, 1.3255]` vs `R_idx3 = [-0.7994, 0.0500, 1.3255]`).

---

## 4. Exact Wrist-Fusion Strategy (Camera-Space WiLoR + VGGT/Pi4 + FlowHMR)

### 4.1 Exact Coordinate Chain: WiLoR OpenCV Camera $\to$ FlowHMR Saved SMPL-H World

Traced directly from `flowhmr/utils/runtime_vggt_camera.py:34,131-136,321-356`, `runtime_camera_backends.py:168-171`, `datasets/v2m_generation/base_dataset.py:22-48`, and `pipeline/v2m_inference.py:154-162,245-282,1171-1174` (and verified on `runs/mina_muslin`):

1. **VGGT / Pi4 saved camera extrinsics (`*_vggt_camera.npz` / `*_pi4_camera.npz`):**
   - `camera_RT[t]` = $T_{\text{w2c}}(t) \in SE(3)$ in **raw OpenCV world-to-camera** convention (`+X` right, `+Y` down, `+Z` into scene).
   - Its rotation block is $R_{\text{w2c}}(t) = \texttt{camera\_RT}[t, :3, :3]$, with camera-to-world $R_{\text{c2w}}(t) = R_{\text{w2c}}(t)^T$.
   - Camera-to-frame-0 rotation:
     $$R_{\text{cam}(0) \leftarrow \text{cam}(t)} = R_{\text{w2c}}(0)\, R_{\text{w2c}}(t)^T = R_{\text{w2c}}(0)\, R_{\text{c2w}}(t).$$
2. **FlowHMR `wv` world $\to$ `flowhmr_latest.npz` saved SMPL-H world:**
   - During inference (`v2m_inference.py:160`), FlowHMR feeds relative camera rotations `camera_R = R_w2c(t) @ R_w2c(0)^T` and generates motion in a gravity-leveled `wv` frame where `+Y` is gravity-up and `+Z` points into the camera (`-X` is image-right).
   - Immediately before writing `flowhmr_latest.npz`, `save_fbx` (`v2m_inference.py:281`) applies `_rotate_smplh_params_y180`, rotating the entire world by $R_y(180^\circ) = \mathrm{diag}(-1, 1, -1)$!
   - Thus in `flowhmr_latest.npz` (`saved_world`): `+X` = image-right (facing dancer's Left), `+Y` = gravity-up, `+Z` = toward camera (facing dancer's Front). Verified on `mina_muslin` frame 0: dancer facing camera has `R_root0 ≈ I`, `L_wrist = [+0.357, 1.150, -0.025]`, `R_wrist = [-0.330, 1.150, -0.013]`.
   - The nominal rotation from OpenCV `cam(t)` into `saved_world` is therefore:
     $$R_{\text{world} \leftarrow \text{cam}(t)}^{\text{nom}} = R_x(180^\circ)\, R_{\text{w2c}}(0)\, R_{\text{c2w}}(t), \qquad R_x(180^\circ) = \mathrm{diag}(1, -1, -1).$$
3. **Crop Off-Center Perspective Ray Correction ($R_{\text{ray}}$):**
   - WiLoR regresses `global_orient` assuming a virtual camera aimed directly at the crop center $(c_x, c_y)$. At the edges of a `540×720` or `720×682` frame ($f \approx 990$ px), the true viewing ray is angled by $8^\circ\text{–}15^\circ$.
   - Using `K[t]` from `*_vggt_camera.npz` (or default diagonal focal prior if absent):
     $$\mathbf{r}(t) = \frac{K(t)^{-1} [c_x, c_y, 1]^T}{\|K(t)^{-1} [c_x, c_y, 1]^T\|}, \qquad R_{\text{ray}}(t) = \mathrm{MinimalArcRot}(\mathbf{e}_z \to \mathbf{r}(t)) \in SO(3).$$
   - Full-camera-frame wrist orientation (with left-hand reflection applied when $s = L$):
     $$R_{w,s}^{\text{cam,full}}(t) = R_{\text{ray}}(t) \, R_{w,s}^{\text{cam}}(t), \qquad R_{w,L}^{\text{cam}} = M R_{\text{global\_orient}}^{\text{wilor}} M, \quad R_{w,R}^{\text{cam}} = R_{\text{global\_orient}}^{\text{wilor}}.$$
4. **Clip-Level Camera-0 Gravity Pitch/Roll Calibration ($R_{\text{cal}}$):**
   - FlowHMR infers gravity pitch/roll at frame 0 (so tilted phone cameras still stand upright on `Y=0`), whereas raw VGGT `cam(0)` is tilted with the camera housing.
   - Estimate **one** constant clip-wide calibration matrix $R_{\text{cal}} \in SO(3)$ via IRLS/Huber-weighted Wahba SVD over all confident wrist detections ($c_{\text{det}} > 0.6$, both hands, all frames $t$):
     $$H = \sum_{t, s \in \{L,R\}} w_{t,s} \, R_{\text{FH}, w, s}^{\text{world}}(t) \Big(R_{\text{world} \leftarrow \text{cam}(t)}^{\text{nom}} R_{w,s}^{\text{cam,full}}(t)\Big)^T = U \Sigma V^T, \qquad R_{\text{cal}} = U\,\mathrm{diag}\big(1, 1, \det(UV^T)\big)\,V^T.$$
   - Safety clamp: cap geodesic angle $\angle(R_{\text{cal}}) \le 35^\circ$ (if a clip has $< 15$ confident detections, fall back to $R_{\text{cal}} = I$).
   - Final WiLoR world wrist orientation and local wrist rotation relative to FlowHMR's forearm (`LeftForeArm=18`, `RightForeArm=19`):
     $$R_{\text{wilor}, s}^{\text{world}}(t) = R_{\text{cal}} \, R_{\text{world} \leftarrow \text{cam}(t)}^{\text{nom}} \, R_{w,s}^{\text{cam,full}}(t)$$
     $$R_{\text{wilor,loc}, s}(t) = \big(R_{\text{FH,fa}, s}^{\text{world}}(t)\big)^T \, R_{\text{wilor}, s}^{\text{world}}(t).$$

### 4.2 Confidence-Weighted Swing-Twist Blending & 50/50 Forearm Twist Split (Zero Snap, Zero Candy-Wrapper)

1. **Smooth 4-Factor Confidence Score (no binary `torch.where` cliffs):**
   For side $s \in \{L, R\}$ at frame $t$:
   - **Detection score:** $c_{\text{det}} = \mathrm{clip}\!\left(\frac{\text{conf}_{\text{yolo}} - 0.25}{0.55},\, 0,\, 1\right)$ ($0$ if undetected/fallback crop).
   - **Resolution adequacy:** $c_{\text{size}} = \mathrm{clip}\!\left(\frac{\max(w_{\text{box}}, h_{\text{box}}) - 28}{44},\, 0,\, 1\right)$ (smooth ramp 28 px $\to$ 72 px; never drops 45 px full-body dance hands).
   - **Anti-palm-flip geodesic gate** against FlowHMR's local wrist $R_{\text{FH,loc}, s}(t)$:
     $$\delta_{t,s} = \arccos\!\left(\mathrm{clip}\!\left(\frac{\mathrm{tr}\big(R_{\text{FH,loc}, s}(t)^T R_{\text{wilor,loc}, s}(t)\big) - 1}{2},\, -1,\, 1\right)\right), \qquad c_{\text{agree}} = \exp\!\left(-\frac{\max(0,\, \delta_{t,s} - 35^\circ)^2}{2 \cdot (30^\circ)^2}\right).$$
     *(A 180° dorsal/palmar blur flip yields $\delta \approx 160^\circ \implies c_{\text{agree}} < 10^{-3}$, rejecting snaps automatically.)*
   - **Temporal velocity glitch gate:** $c_{\text{vel}} = \exp\!\left(-\max(0, \Delta\theta_{t\text{-}1 \to t} - 45^\circ)^2 / (2 \cdot 25^\circ{}^2)\right)$.
   - **Temporally smoothed weight:** $\tilde{c}_{t,s} = \mathrm{Gaussian1D}_{\sigma=1.5}\!\big(c_{\text{det}} \cdot c_{\text{size}} \cdot c_{\text{agree}} \cdot c_{\text{vel}}\big) \in [0, 1]$.

2. **Exact Quaternion Swing-Twist Decomposition Around the Forearm Shaft Axis:**
   Let $\mathbf{u}_s = \frac{\mathbf{j}_{20+s} - \mathbf{j}_{18+s}}{\|\mathbf{j}_{20+s} - \mathbf{j}_{18+s}\|}$ ($\approx (+1, 0, 0)^T$ for Left, $(-1, 0, 0)^T$ for Right). For any local wrist rotation $R \leftrightarrow q = (w, \mathbf{v})$:
   $$q_{\text{twist}} = \frac{(w,\, (\mathbf{v}\cdot\mathbf{u}_s)\mathbf{u}_s)}{\|(w,\, (\mathbf{v}\cdot\mathbf{u}_s)\mathbf{u}_s)\|}, \qquad q_{\text{swing}} = q \, q_{\text{twist}}^{-1}, \qquad q = q_{\text{swing}} \, q_{\text{twist}}.$$
   Apply separate confidence-weighted SLERPs to Swing and Twist:
   - **Swing (2-DOF radiocarpal flexion/extension + ulnar/radial deviation):**
     $$q_{\text{swing}}^{\text{fused}}(t) = \mathrm{SLERP}\!\big(q_{\text{swing}}^{\text{FH}}(t),\; q_{\text{swing}}^{\text{wilor}}(t),\; 0.85\,\tilde{c}_{t,s}\big), \quad \text{clamped to cone } \angle(q_{\text{swing}}^{\text{fused}}) \le 85^\circ.$$
   - **Twist (1-DOF forearm pronation/supination):**
     $$q_{\text{twist}}^{\text{fused}}(t) = \mathrm{SLERP}\!\big(q_{\text{twist}}^{\text{FH}}(t),\; q_{\text{twist}}^{\text{wilor}}(t),\; 0.65\,\tilde{c}_{t,s}\big), \quad \text{delta } q_{\Delta\text{tw}} = (q_{\text{twist}}^{\text{FH}})^{-1} q_{\text{twist}}^{\text{fused}}.$$
   - **50/50 Forearm-Wrist Twist Split (zero wrist position drift, eliminates candy-wrapper mesh pinch!):**
     Let $\Delta\phi = \mathrm{rotvec}(q_{\Delta\text{tw}})$ (parallel to $\mathbf{u}_s$) and $R_{\text{tw}/2} = \exp([\tfrac{1}{2}\Delta\phi]_\times)$:
     $$R_{\text{fa,loc}, s}^{\text{new}}(t) = R_{\text{fa,loc}, s}^{\text{FH}}(t) \, R_{\text{tw}/2}, \qquad R_{\text{w,loc}, s}^{\text{new}}(t) = R_{\text{tw}/2}^T \, R_{\text{swing}}^{\text{fused}}(t) \, R_{\text{twist}}^{\text{fused}}(t).$$
     *Verified numerically:* wrist 3D position drift $= 4.16 \times 10^{-17}\text{ m}$ (exact zero because $R_{\text{tw}/2}\mathbf{u}_s = \mathbf{u}_s$), total world wrist orientation error $= 3.89 \times 10^{-16}$, and residual twist on the wrist joint is halved!

3. **Two-Hand Association & Occlusion Bridging for Fingers (`poses[:, 22:52]`):**
   - **Person & L/R disambiguation:** Filter YOLO hand boxes to lie inside the $1.25\times$ expanded FlowHMR person bbox (`*_bbox.npz`). Match detections to `(Left, Right)` using projected 2D FlowHMR wrist coordinates $\mathbf{u}_{L/R}(t)$ (or temporal box IoU/centroid tracking + YOLO class `cls` tie-breaker). Always feed the assigned anatomical side's `is_right` into WiLoR's flip/unflip logic so a single-frame YOLO class flip never mirrors the hand backward.
   - **Short/long occlusion handling:** For frames with $\tilde{c}_{t,s} < 0.15$: SLERP-interpolate WiLoR's 15 local finger quaternions across short gaps ($\le 15$ frames / 0.5 s); for longer occlusions, blend smoothly toward FlowHMR's base hand pose (or neutral relaxed MANO prior) with weight $w_{\text{fin}} = \mathrm{clip}(\tilde{c}_{t,s} / 0.35, 0, 1)$, then apply hemisphere-aligned 5-tap cubic Savitzky-Golay smoothing matching `reachkit/retarget.py:54-63,382-390`.

---

## 5. Modal GPU Runtime Recipe & Verified Checkpoint URLs

### 5.1 Target Test Clips (Inspected Locally)
- **`muslin.mp4`**: `runs/mina_muslin/muslin.mp4` (`768×1024`, 24 fps, 192 f) / FlowHMR 30 fps working video `runs/mina_muslin/flowhmr/mina_muslin/mina_muslin_30fps.mp4` (`540×720`, 30 fps, **240 frames**, 8.0 s, static camera `max_rot = 0.63°`).
- **`12_tiktok_magnetic.mp4`**: `elf-2d-motion-lab/mocap/12_tiktok_magnetic/12_tiktok_magnetic/12_tiktok_magnetic_30fps.mp4` (`720×682`, 30 fps, **240 frames**, 8.0 s, static camera `max_rot = 0.09°`).
- **Rule:** Always run WiLoR on the **exact 30 fps FlowHMR working video** (`*_30fps.mp4`, same `T = 240` frames & `image_size_hw` as `*_vggt_camera.npz` and `flowhmr_latest.npz`) so frame indices and camera intrinsics `K` match 1-to-1!

### 5.2 Verified Checkpoint URLs, Exact Sizes & SHA256 Hashes

Queried directly from HuggingFace Hub API (`2026-12-16`):

| Asset | Official / Mirror Direct URL | Bytes | SHA256 (`lfs.oid`) | Notes |
|---|---|---:|---|---|
| **WiLoR Weights** (`wilor_final.ckpt`) | `https://huggingface.co/spaces/rolpotamias/WiLoR/resolve/main/pretrained_models/wilor_final.ckpt` *(identical mirror: `warmshao/WiLoR-mini`)* | `2,564,989,533` (~2.39 GiB) | `3e97aafc7dd08d883a4cc5a027df61fdb6fda6136dbd1319405413862ada6bb2` | CC-BY-NC-ND 4.0 |
| **YOLO Hand Detector** (`detector.pt`) | `https://huggingface.co/spaces/rolpotamias/WiLoR/resolve/main/pretrained_models/detector.pt` *(identical mirror: `warmshao/WiLoR-mini`)* | `53,582,271` (~51.1 MiB) | `5ef3df44e42d2db52d4ffe91f83a22ce9925e2acc9abebf453f2c5d22e380033` | YOLOv8m; `cls 0=Left, 1=Right` |
| **Model Config** (`model_config.yaml`) | `https://huggingface.co/spaces/rolpotamias/WiLoR/resolve/main/pretrained_models/model_config.yaml` | `2,233` | — | YACS config (`IMAGE_SIZE=256`, `FOCAL_LENGTH=5000`) |
| **MANO Mean Params** (`mano_mean_params.npz`) | `https://raw.githubusercontent.com/rolpotamias/WiLoR/main/mano_data/mano_mean_params.npz` | `1,178` | `efc0ec58e4a5cef78f3abfb4e8f91623b8950be9eff8b8e0dbb0d036ebc63988` | 96-d 6D pose + 10-d shape + 3-d cam init |
| **MANO Right Model** (`MANO_RIGHT.pkl`) | Official registered: `https://mano.is.tue.mpg.de` *(public mirror used by `warmshao/WiLoR-mini`: `https://huggingface.co/warmshao/WiLoR-mini/resolve/main/pretrained_models/MANO_RIGHT.pkl` — MPI MANO license terms still apply)* | `3,821,356` (~3.64 MiB) | `45d60aa3b27ef9107a7afd4e00808f307fd91111e1cfa35afd5c4a62de264767` | Required by `RefineNet`; contains Chumpy arrays (sanitize once to pure NumPy!) |

### 5.3 Clean Modal GPU Deployment Recipe (~6–10 s / clip on L40S, ~$0.005/clip)

Two clean integration options fitting REACH's existing `cloud/modal_e2e.py` & `flowhmr-data` volume:

**Option A (Recommended — Standalone cached Modal image or co-located on `/work/models/wilor`):**
1. **Persist weights once** onto existing Modal volume `flowhmr-data` under `/work/models/wilor/` (zero re-downloads across runs):
   - `/work/models/wilor/wilor_final.ckpt`
   - `/work/models/wilor/detector.pt`
   - `/work/models/wilor/model_config.yaml`
   - `/work/models/wilor/mano_data/mano_mean_params.npz`
   - `/work/models/wilor/mano_data/MANO_RIGHT.pkl` (strip Chumpy objects once into plain NumPy arrays via a 10-line custom `pickle.Unpickler` stub so `smplx==0.1.28` loads cleanly on any Python/NumPy without compiling `chumpy`!).
2. **Lean Modal GPU image (no `pyrender`, no `gradio`, no `chumpy`, no `xtcocotools`):**
   ```python
   wilor_image = (
       modal.Image.from_registry("nvidia/cuda:12.1.1-cudnn8-runtime-ubuntu22.04", add_python="3.10")
       .apt_install("git", "ffmpeg", "libgl1", "libglib2.0-0")
       .pip_install(
           "torch==2.5.1", "torchvision==0.20.1",
           extra_index_url="https://download.pytorch.org/whl/cu121",
       )
       .pip_install(
           "numpy<2", "scipy>=1.11,<2", "opencv-python-headless", "scikit-image",
           "smplx==0.1.28", "yacs", "timm", "einops", "pytorch-lightning>=2.0",
           "ultralytics==8.1.34", "huggingface_hub>=0.25",
       )
       .run_commands(
           "git clone --depth 1 https://github.com/rolpotamias/WiLoR.git /opt/WiLoR"
       )
   )
   ```
   *(Or, if running inside the existing FlowHMR L40S container right after Stage 1A so there is ZERO second GPU spin-up: install `smplx==0.1.28 yacs scikit-image pytorch-lightning` into `/opt/flowhmr-env` — which already has Python 3.10, `torch==2.5.1+cu118`, `numpy<2`, `timm`, `einops`, `ultralytics`, `cv2`! Note: patch `wilor/models/wilor.py` import of `SkeletonRenderer, MeshRenderer` or pass `init_renderer=False` and stub `pyrender` if headless without EGL.)*
3. **Fast Inference Pattern inside `@app.function(gpu="L40S", volumes={"/work": flowhmr_vol}, scaledown_window=2, single_use_containers=True)`:**
   - Load `WiLoR(cfg, init_renderer=False)` + `torch.load(ckpt, map_location="cpu", weights_only=False)["state_dict"]` with `strict=False`.
   - Enable fast path **without** `torch.compile`:
     ```python
     torch.set_float32_matmul_precision("high")
     model = model.to("cuda").half().eval()
     model.backbone.skip_blocks = True  # skips ViT blocks [25, 27, 26, 23, 24]
     ```
   - Step 1: Run `detector(frames_bgr, conf=0.25, half=True, batch=32, verbose=False)` across all 240 frames in ~1.0 s.
   - Step 2: Associate detections per frame to `(Left, Right)` using FlowHMR's person bbox + projected wrist priors; build all crops into one flat list (≤ 480 crops), run `WiLoR` in FP16 batches of `32` (~3–5 s on L40S; ~10–14 s on T4/L4).
   - Step 3: Mirror Left-hand predictions (`R_left = M @ R @ M` for both `global_orient` and `hand_pose`), save compact `wilor_hands.npz` (`global_orient_L/R (T, 3, 3)`, `hand_pose_L/R (T, 15, 3, 3)`, `bbox_L/R (T, 4)`, `conf_L/R (T,)`, `fps`).
   - Step 4 (CPU, <0.2 s): Run wrist fusion (§4) + finger occlusion SLERP into `flowhmr_fused.npz`, then feed directly into `reachkit.retarget.retarget_smplh_to_rig(...)` (no `--hands` flag!).

---

## 6. Exact Sources & Files Inspected

- **WiLoR (`rolpotamias/WiLoR`, CVPR 2025):**
  - `https://github.com/rolpotamias/WiLoR/blob/main/demo.py`
  - `https://github.com/rolpotamias/WiLoR/blob/main/wilor/models/wilor.py`
  - `https://github.com/rolpotamias/WiLoR/blob/main/wilor/models/backbones/vit.py`
  - `https://github.com/rolpotamias/WiLoR/blob/main/wilor/models/heads/refinement_net.py`
  - `https://github.com/rolpotamias/WiLoR/blob/main/wilor/models/mano_wrapper.py`
  - `https://github.com/rolpotamias/WiLoR/blob/main/wilor/datasets/vitdet_dataset.py`
  - `https://github.com/rolpotamias/WiLoR/blob/main/wilor/datasets/utils.py`
  - `https://github.com/rolpotamias/WiLoR/blob/main/pretrained_models/model_config.yaml`
  - `https://github.com/rolpotamias/WiLoR/blob/main/license.txt`
  - Paper: `https://arxiv.org/html/2409.12259` (Tables 1, 3, 4, 6)
  - HF Space checkpoints: `https://huggingface.co/api/spaces/rolpotamias/WiLoR/tree/main/pretrained_models`
  - `warmshao/WiLoR-mini`: `wilor_mini/pipelines/wilor_hand_pose3d_estimation_pipeline.py`, `wilor_mini/models/wilor.py`, `wilor_mini/models/vit.py`, `https://huggingface.co/api/models/warmshao/WiLoR-mini/tree/main/pretrained_models`
- **SAM 3D Body & MHR (`facebookresearch/sam-3d-body`, `facebookresearch/MHR`):**
  - `https://github.com/facebookresearch/sam-3d-body/blob/main/sam_3d_body/models/meta_arch/sam3d_body.py`
  - `https://github.com/facebookresearch/sam-3d-body/blob/main/sam_3d_body/models/heads/mhr_head.py`
  - `https://github.com/facebookresearch/sam-3d-body/blob/main/sam_3d_body/models/modules/mhr_utils.py`
  - `https://github.com/facebookresearch/sam-3d-body/blob/main/sam_3d_body/models/decoders/promptable_decoder.py`
  - `https://github.com/facebookresearch/sam-3d-body/blob/main/sam_3d_body/sam_3d_body_estimator.py`
  - `https://github.com/facebookresearch/sam-3d-body/blob/main/LICENSE`
  - Paper: `https://arxiv.org/html/2602.15989` (Table 4)
  - `https://github.com/facebookresearch/MHR/blob/main/mhr/_torch_rig.py`
  - `https://github.com/facebookresearch/MHR/blob/main/tools/mhr_smpl_conversion/README.md` & `conversion.py`
- **SMPL-X / MANO (`vchoutas/smplx`):**
  - `https://github.com/vchoutas/smplx/blob/main/smplx/body_models.py` (`MANO`, `MANOLayer` lines 1580–1780)
- **FlowHMR (`flowhmr/flowhmr`, pinned `534f5a1f3041f728517657ebe1f88380811a0075`):**
  - `flowhmr/utils/lite_sam_infer.py`, `flowhmr/utils/runtime_sam_features.py`
  - `flowhmr/utils/runtime_vggt_camera.py`, `flowhmr/utils/runtime_camera_backends.py`
  - `flowhmr/pipeline/v2m_inference.py`, `flowhmr/datasets/v2m_generation/base_dataset.py`
  - `flowhmr/core/bodymodels/smpl_skeleton.py`
- **Local REACH & Test Clips:**
  - `reachkit\retarget.py`
  - `reachkit\hands.py`
  - `reachkit\skeleton.py`
  - `integrations\track_hands_cropped.py`
  - `blender\bake_motion.py`
  - `cloud\modal_e2e.py`, `cloud/bootstrap_flowhmr.sh`, `cloud/modal_setup.py`
  - `runs\mina_muslin\flowhmr\mina_muslin\{flowhmr_latest.npz,mina_muslin_vggt_camera.npz,mina_muslin_sam3d_feat.pt,mina_muslin_30fps.mp4}`
  - `<workspace>/projects/elf-2d-motion-lab\mocap\12_tiktok_magnetic\12_tiktok_magnetic\{flowhmr_latest.npz,12_tiktok_magnetic_vggt_camera.npz,12_tiktok_magnetic_30fps.mp4}`
