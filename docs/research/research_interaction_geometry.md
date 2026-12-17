# Interaction Mesh & Geometry-Aware Motion Retargeting: Primary-Source Research & Zero-Training Engineering Spec for REACH

**Prepared for:** REACH Retargeting Architecture  
**Date:** 2026-12-16  
**Scope:** Primary-source technical dissection of **OmniRetarget** (`arXiv:2509.26633v3` + `amazon-far/holosoma`), **MeshRet** (`arXiv:2410.20986v2` + `abcyzj/MeshRet`), **KinRef** (`arXiv:2609.06517v1` + `seokhyeonhong/kinematic-refinement`), and **SAIG** (KAIST SIGGRAPH 2026, `arXiv:2605.19355v1`), paired with a local audit of REACH (`blender/export_canonical_npz.py`, `reachkit/intent.py`, `reachkit/retarget.py`, `reachkit/kinref_bridge.py`, `reachkit/cli.py`), culminating in an equation-level, zero-training solver specification for cross-proportion retargeting (e.g., 1.8 m SMPL-H human $\to$ 1.0 m stylized anime chibi).

---

## 1. Audit of Existing REACH Mesh & Kinematics Exports

### 1.1 Exact Arrays Exported by `blender/export_canonical_npz.py`
Inspection of `blender\export_canonical_npz.py` (lines 66–203) reveals an important **naming & layout discrepancy** compared to typical glTF/neural-retargeting conventions (`mesh_verts`, `mesh_faces`, `skin_indices`, `skin_weights`):

| Key in `.npz` | Shape & Dtype | Exact Meaning (from `export_canonical_npz.py`) |
|---|---|---|
| `names` | `(J,)` `str` | Strictly topologically ordered bone names (`parents[i] < i`, lines 36–52, 159–162). |
| `parents` | `(J,)` `int32` | Parent index in `names`, `-1` for root(s). |
| `rest` | `(J, 4, 4)` `float32` | Pure $SE(3)$ bind-pose world matrices in meters (`_rigid_world_mat4`, lines 55–63, 163), unit-determinant $SO(3)$ rotation even on `Armature.scale = 0.01` Mixamo FBX rigs. |
| `rest_tails` | `(J, 3)` `float32` | World-space bone tail positions (`arm.matrix_world @ b.tail_local`, lines 164–167) in meters. **Directly usable to define leaf bone segments (`Head`, `LeftHand`, `RightHand`, `LeftToeBase`, `RightToeBase`).** |
| `world` | `(T, J, 4, 4)` `float32` | Per-frame pure $SE(3)$ world transforms (`T=1` equals `rest[None]` when `--rest-only`). |
| `fps` | scalar `float32` | Scene FPS (`scene.render.fps / scene.render.fps_base`). |
| **`verts`** *(with `--include-mesh`)* | `(V, 3)` `float32` | Concatenated world-space bind-pose vertices across all `MESH` objects skinned to or parented to `arm`, forced into `arm.data.pose_position = "REST"` (lines 69–97, 197). **Not named `mesh_verts`.** |
| **`faces`** *(with `--include-mesh`)* | `(F, 3)` `int32` | Triangulated triangle indices via `bmesh.ops.triangulate` (lines 105–110, 198). **Not named `mesh_faces`.** |
| **`weights`** *(with `--include-mesh`)* | `(V, J)` `float32` | **Dense**, row-normalized skinning weight matrix matching `names` columns (lines 92, 98–124, 199). **Not sparse `skin_indices` + `skin_weights`.** |

#### Subtle Data Gotchas Found in REACH Code
1. **Orphan zero-weight fallback to bone `0`** (`export_canonical_npz.py:120–124`): Inside any mesh that has at least one skinned vertex (`w_sum.max() >= 1e-6`), any unweighted vertices (`w_sum < 1e-6`, e.g., stray eyelashes, floating badge, unskinned zipper) are silently assigned `w_arr[zero_mask, 0] = 1.0`. If bone `0` is `Root` or `Hips`, naive min/max bounding over bone `0`'s vertices will explode the hips/root collision volume! Our auto-fitter **must** apply area-weighted quantile trimming + spatial outlier rejection on bone `0`.
2. **Rigidly bone-parented accessories are preserved** (`export_canonical_npz.py:114–116`): Unweighted meshes with `ob.parent == arm and ob.parent_bone in bone_idx_map` (e.g., rigid hats, glasses, rigid hairpieces, shoulder pauldrons) automatically get `w_arr[:, bone_idx_map[ob.parent_bone]] = 1.0`. Our auto-fitter gets these volumes for free.
3. **`cmd_retarget` does not propagate mesh arrays** (`reachkit/cli.py:200–250`): `reach retarget` reads `names`, `parents`, `rest`, `rest_tails` from `--rig-npz`, and saves only `world`, `names`, `parents`, `rest`, `fps` (plus optional `foot_contacts`, `hand_L`, `hand_R`). A new geometry-aware solver stage should accept `--rig-npz` (or forward `verts`/`faces`/`weights`/`rest_tails` into the output NPZ) cleanly.
4. **Hardcoded adult/outfit clearance boxes in `reachkit/intent.py`**:
   - Lines 146–225 (`enforce_skull_and_chest_clearance`): Hardcoded skull center `orig + 0.012*fwd + 0.025*up`, `min_face_clear_m = 0.162`, semi-axes `(rf, rf+0.030, rf+0.014)`, front-face box `f_front = rf + 0.032`, opt-in anime side-hair boxes (`abs(l3) in [0.11, 0.23]`, `f3 < 0.165`), upper-torso collar/pouch/belt boxes (`cf < 0.162 / 0.195 / 0.165`), and flared skirt cone (`r_min = 0.185 + 0.125 * t_hem`).
   - Lines 577–608 (`Pass 2b` bilateral palm guard): Hardcoded `d_palm < 0.118 m` and `d_wrist < 0.115 m` — which **forces intentional claps or prayer poses 12 cm apart** and breaks scale invariance on chibis vs giants.
   - `solve_intent_retargeting` requires manual per-clip `intent.json` beats rather than automatically extracting source-motion self-interactions from SMPL-H.
5. **Existing `reachkit/kinref_bridge.py` utilities**: Already implements `_sparse_skin` (LBS), 8-part vertex classification (`_part_class_for_role`, lines 42–58), stratified farthest-point sampling, and hierarchical weight collapse of fingers/secondary bones onto canonical ancestors (lines 222–231).

---

## 2. Primary-Source Deep Technical Dissections

### 2.1 OmniRetarget (ICRA 2026 Best Conference Paper & Best Manipulation/Locomotion Paper)
- **Primary Sources Inspected:**
  - Paper HTML: `https://arxiv.org/html/2509.26633` (v3, 15 Jun 2026, Yang, Huang, Wu, Kanazawa, Abbeel, Sferrazza, Liu, Duan, Shi — Amazon FAR / MIT / UC Berkeley / Stanford / CMU).
  - Project Site: `https://omniretarget.github.io/`.
  - Official Implementation (`amazon-far/holosoma`):
    - `src/holosoma_retargeting/holosoma_retargeting/src/interaction_mesh_retargeter.py`
    - `src/holosoma_retargeting/holosoma_retargeting/src/utils.py`
    - `src/holosoma_retargeting/holosoma_retargeting/config_types/data_type.py`
    - `src/holosoma_retargeting/holosoma_retargeting/config_types/retargeter.py`
    - `src/holosoma_retargeting/holosoma_retargeting/config_types/robot.py`
    - `src/holosoma_retargeting/holosoma_retargeting/examples/robot_retarget.py`

#### Exact Technical Formulation & Code Mechanics
1. **Interaction Mesh Vertex Selection (`config_types/data_type.py:177–297`, `examples/robot_retarget.py:313–363`):**
   - **Body vertices ($V_r = 15$):** Maps **15** human joints to robot body frames (e.g., for `("smplh", "g1")`: `Pelvis`, `L/R_Hip`, `L/R_Knee`, `L/R_Ankle`, `L/R_Toe`, `L/R_Shoulder`, `L/R_Elbow`, `L/R_Wrist`; for `("mocap", "g1")` uses `Spine1` and `Left/RightHandMiddle3`). **Critical gap for character animation:** `Head` and `Spine2/Chest` are *not* included in OmniRetarget's G1/T1 vertex set because Unitree G1 lacks an articulated neck/head and focuses on box-carrying/climbing.
   - **Scene/Object vertices ($V_o \approx 50\text{--}100$):** Sampled via `trimesh.sample.sample_surface_even(..., sample_count=100)` or normal-weighted face sampling (`utils.py:47–207`, `create_top_surface_weight_function` gives $20\times$ weight to top horizontal surfaces above 0.9 m), or a uniform ground meshgrid (`create_ground_points`, `robot_retarget.py:160–175`).
   - **Object-local coordinate frame (`Sec. VI-C2`, `interaction_mesh_retargeter.py:441–446, 1340–1343`):** Source joints and robot link positions/Jacobians are transformed into the object's local frame ($\mathbf{p}_{OC} = \mathbf{R}_O^\top(\mathbf{p}_W - \mathbf{t}_O)$, $\mathbf{J}_{OC} = \mathbf{R}_O^\top \mathbf{J}_W$) so Laplacian coordinates remain strictly invariant under global rigid rotations/translations of the object.
2. **Delaunay Tetrahedralization & Adjacency (`utils.py:396–429`):**
   - Rebuilt **every frame** on the source vertex stack `np.vstack([human_mapped_joints_in_object, obj_pts_demo_i])` via `scipy.spatial.Delaunay(vertices)`.
   - All 6 edges of every simplex `(u, v)` populate an undirected 1-ring adjacency list `adj_list`. The **same** source adjacency topology is then applied to the target vertices `L = calculate_laplacian_matrix(target_vertices, adj_list)` (`interaction_mesh_retargeter.py:629`).
3. **Laplacian Coordinates & Contact vs. Non-Contact Weighting (`Eq. 1–2`, `utils.py:431–500`):**
   $$L(p_{t,i}) = p_{t,i} - \sum_{j \in \mathcal{N}(i)} w_{ij}\, p_{t,j}, \qquad E_L = \sum_{i=1}^{V} \left\| L(p_{t,i}^{\text{source}}) - L(p_{t,i}^{\text{target}}(q_t)) \right\|_2^2$$
   - **Paper & Code Default (`uniform_weight=True`):** Uniform weights $w_{ij} = 1 / |\mathcal{N}(i)|$ for all experiments (Sec. III-A). Vertex cost weights `w_v` are uniform (`laplacian_weights = 10.0`, line 108, 640).
   - **Inverse-distance option present in code (unused by default):** `calculate_laplacian_coordinates` has `1.0 / (1.5 * d + eps)` (line 456), while `calculate_laplacian_matrix` has `1.0 / (d + eps)` (line 491) — an internal inconsistency in `holosoma`'s unused non-uniform branch.
   - **How OmniRetarget prioritizes contacts without edge-weight tuning:** (i) denser vertex sampling on object/terrain surfaces (100 scene points vs. 15 body joints biases Delaunay 1-rings toward nearby contact surfaces), (ii) **hard linearized SDF constraints** (`Eq. 3b, 15c`, `interaction_mesh_retargeter.py:700–715`), and (iii) **hard stance foot pinning** (`Eq. 3e, 15f`, xy velocity threshold $1\text{ cm/s}$ in paper / `0.01 m/frame` in `utils.py:688`, tolerance `1e-3 m`).
4. **How OmniRetarget Handles Scaled Embodiments (`Sec. VI-A1–VI-A2`, `Eq. 7–8`, `utils.py:210–255`):**
   - Uses **Direct Global Scalar Scaling** before building the source interaction mesh:
     $$p_{t,i}^{\text{source}} = \alpha \cdot M_i(q_t^{\text{demo}}; \beta^{\text{demo}}), \qquad \alpha = \frac{h_{\text{robot}}}{h_{\text{demo}}}$$
     (e.g., $\alpha = 1.27 / 1.70 \approx 0.747$ for LAFAN $\to$ Unitree G1; $\alpha = 1.32 / h_{\text{sub}}$ for OMOMO; ground-normalized by subtracting `z_min` of toes first).
   - **Limitation on non-uniform characters (1.8 m human $\to$ 1.0 m chibi):** Uniform $\alpha$ assumes approximately anthropomorphic ratios. On a 1.0 m chibi ($\alpha \approx 0.57$) whose head radius is $1.8\times$ larger than a human's while arms are $0.5\times$ as long, $\alpha \cdot p_i^{\text{source}}$ drives hand-to-head targets **deep inside the skull** and produces non-zero Laplacian error even in T-pose.
5. **Sequential SOCP Formulation & Contact Jacobians (`Sec. VI-D`, `Eq. 15a–15g`, `interaction_mesh_retargeter.py:578–775, 1056–1081`):**
   - Stacks vertex Jacobians $J_V \in \mathbb{R}^{3V \times n_q}$ (zero rows for fixed object points), builds vectorized Laplacian Jacobian $J_L = (L \otimes I_3) J_V$, and solves per-iteration CVXPY/Clarabel SOCP (up to `50` iterations at $t=0$, `10` for $t>0$, warm-started from $q_{t-1}^\star$):
     $$\min_{dq_n} \; 10 \left\| L^{\text{src}} - (J_L^n dq_n + \bar{L}_n^{\text{tgt}}) \right\|_2^2 + 0.2 \left\| \bar{q}_n + dq_n - q_{t-1}^\star \right\|_2^2 + \left\| \bar{q}_n + dq_n \right\|_{Q_{\text{diag}}}^2 + w_{\text{nom}}\left\| (\bar{q}_n + dq_n - \bar{q}_{\text{nom}})_I \right\|_2^2$$
     subject to linearized non-penetration $J_j^n dq_n + \phi_j(\bar{q}_n) \ge -\text{tol}_{\text{pen}}$ (`1e-3 m`), self-collision $J_{\text{sc}}^n dq_n + \phi_{\text{sc}}(\bar{q}_n) \ge \text{tol}_{\text{sc}}$ (`0.02 m`), foot sticking, joint limits, and Lorentz-cone trust region $\|dq_n\|_2 \le \epsilon = 0.2$.
   - Relative contact Jacobian (`line 1056–1081`): $\hat{\mathbf{n}}_{BA} = \operatorname{sign}(\phi)\frac{\mathbf{p}_1 - \mathbf{p}_2}{\|\mathbf{p}_1 - \mathbf{p}_2\|}$, $J_{\text{rel}} = \hat{\mathbf{n}}_{BA}^\top (J_{\text{bodyA}}(\mathbf{p}_1) - J_{\text{bodyB}}(\mathbf{p}_2))$.

---

### 2.2 MeshRet (NeurIPS 2024 Spotlight)
- **Primary Sources Inspected:**
  - Paper HTML: `https://arxiv.org/html/2410.20986` (v2, 16 Jan 2025, Ye, Liu, Jia, Sun, Shou — Tsinghua / NUS).
  - Official Repo (`abcyzj/MeshRet`): `utils/body_armatures.py`, `utils/lbs.py`, `utils/mesh.py`, `model/retnet.py`, `data_loaders/mret.py`, `run/motion2points.py`, `meshret_config.yaml`.

#### Exact Technical Formulation & Code Mechanics
1. **Semantically Consistent Sensors (SCS, `Sec. 3.2`, `Alg. 1`, `body_armatures.py:155–388`):**
   - Treats each skeletal bone $b \in \{0,\dots,17\}$ (18 body bones across 6 chains: `LeftArm`, `RightArm`, `LeftLeg`, `RightLeg`, `Torso`, `Head`) as an approximate Medial Axis (inspired by MAIT).
   - Semantic coordinates $(b, l, \phi)$: $l \in \{0, 0.25, 0.5, 0.75\}$ (`num_ring_per_bone = 4`), $\phi \in \{0, \frac{\pi}{2}, \pi, \frac{3\pi}{2}\}$ (`num_point_per_ring = 4` in `meshret_config.yaml`, or `8` in `(4,8)`).
   - For bone axis $\hat{\mathbf{t}} = \text{norm}(\mathbf{x}_{\text{child}} - \mathbf{x}_{\text{parent}})$, Gram-Schmidt orthogonalizes character rest forward $\mathbf{b}_0 = (0,0,1)$:
     $$\hat{\mathbf{b}} = \text{norm}\big(\mathbf{b}_0 - (\mathbf{b}_0 \cdot \hat{\mathbf{t}})\hat{\mathbf{t}}\big), \qquad \hat{\mathbf{s}} = \hat{\mathbf{t}} \times \hat{\mathbf{b}}$$
     Casts ray $\mathbf{r}(u) = (\mathbf{x}_{\text{parent}} + l\,\ell_b \hat{\mathbf{t}}) + u\,(\cos\phi\,\hat{\mathbf{b}} + \sin\phi\,\hat{\mathbf{s}})$ against the rest mesh (`RayMeshIntersector`). Keeps the **farthest hit** (`farmost_mask`, `body_armatures.py:330–339`) whose triangle belongs to the bone's LBS submesh (`lbs_weights[:, joint_group].sum() > 0.1`).
   - Stores hit triangle index, barycentric coordinates, barycentrically interpolated LBS weights, and orthonormal **local tangent frame** $\mathbf{T}_i = [\hat{\mathbf{t}}_i, \hat{\mathbf{n}}_i, \hat{\mathbf{s}}_i] \in SO(3)$ (`body_armatures.py:256–267`: $\hat{\mathbf{n}}_i$ = interpolated vertex normal; $\hat{\mathbf{t}}_i$ = bone axis projected orthogonal to $\hat{\mathbf{n}}_i$; $\hat{\mathbf{s}}_i = \hat{\mathbf{t}}_i \times \hat{\mathbf{n}}_i$).
   - **Auto-estimated per-limb diameter/radius (`motion2points.py:12–17`, `body_armatures.py:404–415`):** Measures mean distance between opposing rays ($\phi$ vs $\phi + \pi$) across valid sensor rings: `limb_radius = mean(||p[:, :M/2] - p[:, M/2:]||)`.
2. **Dense Mesh Interaction (DMI) Field (`Sec. 3.3`, `Eq. 2–4`, `mret.py:354–443`):**
   - Deforms sensors via LBS (`sensor_lbs`, `utils/lbs.py:88–122`) to get posed positions $\mathbf{p}_i^t$ and posed tangent frames $\mathbf{T}_i^t$.
   - Computes pairwise relative position of target sensor $j$ inside observation sensor $i$'s local tangent frame:
     $$\mathbf{d}^{t,i,j} = (\mathbf{T}_i^t)^\top (\mathbf{p}_j^t - \mathbf{p}_i^t)$$
   - **Two-level Sparsification (`meshret_config.yaml:87–115`, `mret.py:398–412`):**
     1. Restricts pairs to critical body-part groups: `LeftArm_{1..3} -> Head`, `RightArm_{1..3} -> Head`, `LeftArm_{2,3} -> {RightArm, Torso}`, `RightArm_{2,3} -> {LeftArm, Torso}`, `LeftLeg_1 -> {RightLeg, Torso}`, `RightLeg_1 -> {LeftLeg, Torso}`.
     2. Per observation sensor, picks $L=20$ targets: **$L/2 = 10$ nearest** (proximal: contact & anti-penetration) and **$L/2 = 10$ farthest** (distal: global pose framing).
3. **Training Losses & Empirical Ablations (`Eq. 5–9`, `retnet.py:349–382`, `Tables 1, 5, 6`):**
   - Paper Eq. (5) uses cosine similarity on $\mathbf{d}^{t,k,l}$; actual code (`retnet.py:349–366`) splits regimes by `src_limb_radius` and adds **limb-radius-normalized contact distance MSE** (`||d_A||/R_A` vs `||d_B||/R_B`, also Eq. 11 Contact Error) plus clamped far cosine (`far_cos_bound = 0.75`).
   - **Ablation proof (Table 1):** Replacing directional cosine with pure scalar distance matrices (`Ours_dm`) destroys performance — Contact Error jumps $3.3\times$ (`0.772` $\to$ `2.568`) and Penetration worsens (`3.45%` $\to$ `4.69%`), proving **directionality in a local surface frame is essential** (scalar distances cannot distinguish "outside surface" from "penetrating inside surface").
   - **Ablation proof (Table 5):** 0% proximal pairs doubles Contact Error (`1.642` vs `0.772`) and raises Penetration (`5.37%` vs `3.45%`); 25%–75% proximal/distal mix is robust with optimum at 50%/50%.
   - **Documented Failure Mode (`Sec. 5`, Figs. 12–13):** Fails on noisy inputs containing source self-penetration, and raw raycasting breaks on complex multi-layer clothing without a smoothed proxy.

#### What Transfers Zero-Training (WITHOUT a Mixamo-Trained Network)
1. **Surface-offset thickness normalization** (`d_surface = d_center - (R_i + R_j)` and scaling gaps by limb/body scale rather than scaling bone centers linearly) — directly lets a hand-to-head touch transfer from a 0.10 m human head to a 0.18 m chibi head without penetrating.
2. **Directional vectors (not bare scalar distances)** — preserves front-of-chest / side-of-cheek polarity and eliminates left/right or front/back fold-overs.
3. **Combined proximal (contact) + distal (global posture) edges** — keeps arms naturally framed even when far from the body, while snapping tightly during contact.

---

### 2.3 KAIST VML `KinRef` (`seokhyeonhong/kinematic-refinement`, SIGGRAPH Asia / TOG 2026)
- **Primary Sources Inspected:**
  - Paper HTML: `https://arxiv.org/html/2609.06517` (v1, 06 Sep 2026, Hong, Kim, Jang, Choi, Noh — KAIST).
  - Official Repo (`seokhyeonhong/kinematic-refinement`): `src/utils/geo_utils.py`, `src/kinref/geo_model.py`, `src/kinref/geo_loss.py`, `src/preprocess/preprocess_mesh.py`, `config/geo_config.yaml`, `src/kinref/metric.py`.

#### Exact Collision, SDF & Jacobian Refinement Code Dissection
1. **8-Part Semantic Vertex Partition (`preprocess_mesh.py:21–29, 98–147, 463–471`):**
   - Collapses non-template child bones up the parent chain (`align_joint_data_to_template`, lines 408–421), then assigns every vertex via `argmax` over collapsed skinning weights to `PartIndex`: `0=eBody` (`Hips, Spine, Spine1, Spine2`), `1=eHead` (`Neck, Head, Head_End`), `2=eLArm` (`LeftShoulder, LeftArm, LeftForeArm`), `3=eRArm`, `4=eLLeg`, `5=eRLeg`, `6=eLHand`, `7=eRHand`.
2. **Part-Aware Chamfer-NN 3-Gate Penetration Detector (`src/utils/geo_utils.py:18–224`, Paper `Eq. 14–16` & `Sec. A.2`):**
   - Operates in **centimeters** (`dist_threshold = 5.0` cm, `normal_sim_threshold = 0.0`).
   - Asymmetric query-vs-reference rules (`geo_utils.py:100–105`):
     - `larm + lhand` $\to$ queried against `{body, head, rarm, rhand, lleg, rleg}`
     - `rarm + rhand` $\to$ queried against `{body, head, larm, lhand, lleg, rleg}`
     - `lleg` $\to$ queried against `{body, head}`
     - `rleg` $\to$ queried against `{body, head}`
     - *(Note: `lleg` vs `rleg` is **not** checked in KinRef's `part_rules`, an explicit omission our REACH solver should include for tight cross-legged poses.)*
   - **Spatial acceleration (`geo_utils.py:129–144`):** Computes query AABB `[qmin, qmax]`, prunes reference vertices outside `[qmin - 5cm, qmax + 5cm]`, detaches `rpos = vp.detach()`, `rnrm = vn.detach()` (so gradients only push the limb out rather than warping the torso backward!), then runs exact batched `torch.cdist(qpos, rpos).min(dim=-1)`.
   - **Three-Gate Penetration Predicate (`geo_utils.py:176–190`):** Let $\mathbf{d}_v = \mathbf{v}_{\text{ref,nn}} - \mathbf{v}_{\text{query}}$ (`disp`), $\hat{\mathbf{n}}_{\text{ref}}$ be the nearest reference vertex normal, and $\hat{\mathbf{n}}_{\text{query}}$ be the query vertex normal:
     $$\text{coll}(v) = \underbrace{\big(\mathbf{d}_v \cdot \hat{\mathbf{n}}_{\text{ref}} > 0\big)}_{\text{behind local tangent plane}} \;\wedge\; \underbrace{\big(\|\mathbf{d}_v\|_2 < 5.0\text{ cm}\big)}_{\text{rejects far opposite-side false hits}} \;\wedge\; \underbrace{\big(\hat{\mathbf{n}}_{\text{query}} \cdot \hat{\mathbf{n}}_{\text{ref}} < 0.0\big)}_{\text{opposing surface normals}}$$
3. **Exact Motion-to-Vertex Jacobian via Reverse-Mode VJP (`src/kinref/geo_model.py:118–148`, Paper `Eq. 17–20`):**
   - Rather than forming the dense $3N_V \times D$ Jacobian $J_{v,z}$, KinRef evaluates the exact **Vector-Jacobian Product (VJP)** in $O(1)$ backward pass:
     ```python
     delta_x = pen_disp.detach()  # (B, V, 3), zero on non-penetrating verts
     correction_hint = torch.autograd.grad(
         posed_vp, z, grad_outputs=delta_x, retain_graph=True, create_graph=False
     )[0]
     correction_hint = F.normalize(correction_hint, dim=-1)
     delta_z = self.jacobian_mlp(torch.cat([correction_hint, z], dim=-1))
     ```
     Algebraically: $u^t = (J_{v,z}^t)^\top (\mathbb{I}(\text{coll}) \cdot \mathbf{d}^t)$, where `jacobian_mlp`'s final linear layer is zero-initialized.
   - **Skinning-weight static geometry enrichment (`geo_model.py:151–166`, Paper `Eq. 21–22`):** Aggregates rest-pose vertex MLP features onto joints via $j_{\text{tgt}} = \operatorname{Norm}_1(W_{\text{tgt}}^\top)\,\phi_{\text{geo}}([v_{\text{tgt}}, n_{\text{tgt}}])$.
   - **Penetration Loss (`geo_loss.py:262–269`, Paper `Eq. 25`):** Mean of $\operatorname{ReLU}(\mathbf{d}_v \cdot \hat{\mathbf{n}}_{\text{ref}})$ over penetrating vertices (`weight = 0.1` in `config/geo_config.yaml:55`).
4. **Critical Limitations of KinRef's Vertex-NN Detector for Zero-Training Optimization:**
   - **Deep tunneling blind spot:** If a limb penetrates $> 5\text{ cm}$ into a giant chibi head or torso, `nn_dist < 5.0 cm` silently drops the vertex! Raising `dist_threshold` causes opposite-side false positives (acknowledged in Sec. A.2).
   - **Thin-shell pass-through normal flip:** If a hand pokes all the way through a thin skirt/hair sheet, `cos_sim < 0` turns false on the far side.
   - **Non-smooth $C^0$ NN switching:** Nearest-vertex index `nn_idx` jumps discretely across triangles, making direct gradient descent chatter unless paired with smooth analytical primitives.
   - **Best Zero-Training Use:** Use **analytical capsules/ellipsoids/round-cones** as the $C^2$-smooth primary collision engine, and optionally use KinRef's exact 3-gate Chamfer-NN + LBS-to-joint VJP only as a final high-precision micro-audit / penetration diagnostic!

---

### 2.4 KAIST VML `SAIG` — SIGGRAPH 2026 ("Skinned Motion Retargeting with Spatially Adaptive Interaction Guidance")
- **Primary Sources Inspected:**
  - Paper HTML (Main + full Supplementary Material): `https://arxiv.org/html/2605.19355` (v1, 19 May 2026, Choi, Hong, Kim, Nam, Jeon, Noh — Visual Media Lab, KAIST).

#### Exact Technical Formulation (Anchor Adaptation & Soft Projection)
1. **Initial Anchors & Proximity Representation (`Sec. 3.1`, `Eq. 3–6`, `Supp. Sec. 1.1`):**
   - Initializes a fixed-size set of $N_A$ rest anchors $\mathbf{A}_r \in \mathbb{R}^{N_A \times 3}$ and tangent frames $\mathbf{T}_r \in \mathbb{R}^{N_A \times 3 \times 3}$ via MeshRet's bone-raycasting SCS procedure, deformed via LBS to $\mathbf{A}_d^t, \mathbf{T}_d^t$.
   - Computes pairwise Euclidean distance $\mathbf{D}_{\text{dist}}^t(i,j) = \|\mathbf{A}_{d,i}^t - \mathbf{A}_{d,j}^t\|_2$, tangent-frame relative direction $\mathbf{D}_{\text{dir}}^t(i,j) = (\mathbf{T}_{d,i}^t)^{-1}(\mathbf{A}_{d,j}^t - \mathbf{A}_{d,i}^t)$, and **height-relative exponential proximity weights** (from ReConForM, Cheynel et al. 2025):
     $$\mathbf{W}_{\text{dist}}^t(i,j) = \exp\!\left(-\alpha \cdot \frac{\max\big(\mathbf{D}_{\text{dist}}^t(i,j) - d_{\min},\, 0\big)}{d_{\max} - d_{\min}}\right), \qquad d_{\min} = 0.05\,h,\quad d_{\max} = 0.15\,h$$
2. **Adaptive Anchor Sampling & Differentiable Soft Projection (`Sec. 3.2`, `Eq. 7–8`, `Supp. Sec. 1.2–1.3`, `Eq. 25–28`):**
   - **Core problem solved:** When a target character has exaggerated proportions (e.g., giant chibi head or wide belly), static bone-indexed anchors on the crown of the head or far side of the torso are **kinematically unreachable** by the target's shorter arms, forcing static proximity matchers (like MeshRet) to over-stretch and stab straight through the mesh (shown qualitatively in SAIG Fig. 7–8 and quantitatively in Table 1: MeshRet Pen `18.78%` vs SAIG `14.73%`, Precision `0.295` vs `0.415`).
   - **Signed-log directional bias (`Eq. 25–26`):** Encodes source pose spatial structure via $\tilde{\mathbf{D}}_{\text{dir}}^{\text{src}} = \operatorname{sign}(\mathbf{D}_{\text{dir}}^{\text{src}}) \odot \log(1 + |\mathbf{D}_{\text{dir}}^{\text{src}}| + \epsilon)$, $\mathbf{B} = \lambda_b \tanh(\operatorname{MLP}(\tilde{\mathbf{D}}_{\text{dir}}^{\text{src}}))$.
   - **Residual prediction + Soft Projection (`Eq. 8, 27–28`):** Predicts rest-pose offset $\tilde{\mathbf{A}}_r^{\text{tgt}} = \mathbf{A}_r^{\text{tgt}} + \Delta\mathbf{A}$, then projects onto the $k=10$ nearest rest-mesh vertices $\mathcal{N}_i$ via temperature-annealed softmax (from SampleNet, Lang et al. 2020):
     $$\hat{\mathbf{A}}_{r,i}^{\text{tgt}} = \sum_{j \in \mathcal{N}_i} \omega_j \mathbf{V}_{r,j}^{\text{tgt}}, \qquad \omega_j = \frac{\exp\!\left(-d_j^2 / \tau^2\right)}{\sum_{l \in \mathcal{N}_i} \exp\!\left(-d_l^2 / \tau^2\right)}, \qquad d_j = \|\tilde{\mathbf{A}}_{r,i}^{\text{tgt}} - \mathbf{V}_{r,j}^{\text{tgt}}\|_2$$
     with $\mathcal{L}_{\text{proj}} = \tau^2$ annealing $\tau: 1.0 \to 0$ toward crisp surface snapping.
3. **The 5 Anchor Adaptation Objectives (`Sec. 3.4.1`, `Eq. 9–19`):**
   - **Simplification** ($\lambda_{\text{simp}}=0.01$): Bidirectional Chamfer + max-NN keeping anchors on-surface and spread out.
   - **Projection** ($\lambda_{\text{proj}}=0.01$): $\tau^2$.
   - **Reachability** ($\lambda_{\text{reach}}=1000.0$, `Eq. 14–16`): For end-effectors $e \in \{\text{lh},\text{rh},\text{lf},\text{rf}\}$ with ball joint $b(e)$ (shoulder/pelvis) and straightened rest limb length $\ell(e)$:
     $$\mathcal{P}(e,j) = \Big[\max\!\big(0,\; \|\hat{\mathbf{p}}_{b(e)} - \hat{\mathbf{A}}_{d,j}\|_2 - \ell(e)\big)\Big]^2, \qquad \mathcal{L}_{\text{reach}} = \frac{1}{|\mathcal{R}|}\sum_{(e,i,j)\in\mathcal{R}} \mathbf{W}_{\text{dist}}^{\text{src}}(i,j)\,\mathcal{P}(e,j)$$
   - **Anchor Ordering** ($\lambda_{\text{ord}}=1.0$, `Eq. 17–18`, from ReConForM): Preserves front/back tangent-plane polarity:
     $$\mathbf{D}_{\text{ord}}(i,j) = \mathbf{n}_{d,i} \cdot (\mathbf{A}_{d,j} - \mathbf{A}_{d,i}), \qquad \mathcal{L}_{\text{ord}} = \frac{1}{|\mathcal{M}|}\sum_{(i,j)\in\mathcal{M}} \mathbf{W}_{\text{dist}}^{\text{src}}(i,j)\,\|\mathbf{D}_{\text{ord}}^{\text{src}}(i,j) - \mathbf{D}_{\text{ord}}^{\text{tgt}}(i,j)\|^2$$
   - **Anchor Initialization** ($\lambda_{\text{init}}=1.0$): $\|\hat{\mathbf{A}}_r^{\text{tgt}} - \mathbf{A}_r^{\text{tgt}}\|_2^2$.
4. **Alternating Optimization Discovery (`Sec. 3.4.3`, `Table 6`, `Supp. Sec. 2`):**
   - Optimizing anchors and poses **jointly** fails catastrophically (Pen jumps `14.73%` $\to$ `21.99%`, Precision drops `0.415` $\to$ `0.262`) because joint angles update faster to satisfy proximity loss than regularized anchors, leaving anchors stuck at unreachable spots and distorting posture.
   - **Zero-Training Takeaway:** Always perform **reachability-constrained target anchor projection BEFORE (or alternating outside) the kinematic IK step**, never letting IK fight an unreachable target!
   - Also note **Limitation #2 (`Sec. 5`)**: SAIG propagates penetration if the source motion itself penetrates — directly motivating our source surface-gap clamping in Section 3.

---

### 2.5 Synthesis Matrix: What Transfers Zero-Training to REACH

| Method | Core Geometric Mechanism | Zero-Training Transferable Core | Fatal Gap if Copied Verbatim |
|---|---|---|---|
| **OmniRetarget** | 15-node + scene Delaunay Interaction Mesh + Sequential SOCP + hard SDF constraints | Laplacian coordinate objective + trust-region linearized Jacobian + hard/barrier collision + warm-start | Uniform $\alpha$ scaling breaks on chibis; omits `Head`/`Spine2`; Delaunay flips pop on sparse 11-node body-only graphs |
| **MeshRet** | Bone-raycast SCS + tangent-frame directional vectors $\mathbf{d}^{t,i,j}$ + limb-radius-normalized gap + proximal/distal balance | Surface-offset gap (`d - (R_i+R_j)`), directional edge vectors (not scalar distances), 50/50 close+far weighting | Trained on Mixamo/ScanRet; static anchors fail on extreme proportions; raw raycast fails on multi-layer cloth; propagates noisy source penetration |
| **KinRef** | 8-part vertex partition + 3-gate Chamfer-NN penetration + reverse-mode VJP (`grad_outputs=pen_disp`) + detached ref surface | Detached reference-body gradients (prevent torso recoil) + exact vertex-level audit + bone-hierarchy weight collapse | Hard 5 cm cutoff misses deep chibi-head penetration; non-smooth NN switching chatters; skips LLeg-vs-RLeg |
| **SAIG** | Height-normalized exponential proximity weight $\mathbf{W}_{\text{dist}}$, reachability penalty $\mathcal{P}(e,j)$, normal-ordering $\mathbf{D}_{\text{ord}}$, alternating anchor/pose update | Analytical **reachability projection** of unreachable targets onto target surface + signed normal ordering + alternating solve | Assumes fixed skeleton topology; propagates noisy source penetrations |

---

## 3. Part I: Zero-Training Sparse Interaction Mesh Across Drastic Non-Uniform Scale (1.8 m Human $\to$ 1.0 m Chibi)

### 3.1 Node Selection & Canonical Frame Alignment
Let the sparse semantic node set $\mathcal{V}$ ($N = 11$ core nodes, optionally $N = 13$ by adding `LeftArm`/`RightArm` shoulders for wider chest-arm triangulation) be mapped on both source SMPL-H and target REACH rig via `resolve_humanoid_bones()` (`reachkit/skeleton.py`):

$$\mathcal{V} = \big\{\text{Hips},\; \text{Spine2},\; \text{Head}^\star,\; \text{LeftForeArm},\; \text{RightForeArm},\; \text{LeftHand}^\star,\; \text{RightHand}^\star,\; \text{LeftLeg},\; \text{RightLeg},\; \text{LeftFoot},\; \text{RightFoot}\big\}$$

**Crucial semantic landmark placement (avoiding bone-origin bias!):**
- `Head*`: Placed at the **cranial center** (the centroid $\mathbf{c}_{\text{Head}}$ of the auto-fitted core head ellipsoid from Section 4, rather than the `Head` bone base at the chin/neck junction! On SMPL-H, $\mathbf{c}_{\text{Head}}^s = \mathbf{p}_{\text{Head}}^s + 0.08\,\hat{\mathbf{u}}_{\text{head}}^s$). This guarantees `Hand -> Head*` radial directions match the actual face/cheek/temple geometry.
- `LeftHand*`, `RightHand*`: Placed at the **palm center** ($\mathbf{c}_{\text{LH}}, \mathbf{c}_{\text{RH}}$ of the auto-fitted hand ellipsoid, $\approx 40\%$ from wrist toward middle MCP), not the wrist crease, so claps and cheek touches measure actual palm contact.

**Canonical Character Frame (Generalizing OmniRetarget Sec. VI-C2):**
To make Laplacian coordinates invariant to global yaw/position (and decoupled from leg-scaled world root translation), express both source nodes $\mathbf{p}_i^s(t)$ and target nodes $\mathbf{p}_i^t(\mathbf{q}_t)$ in each character's instantaneous **Pelvis Facing Frame** $\mathcal{F}_t = (\mathbf{p}_{\text{Hips}}(t),\, \mathbf{R}_{\text{face}}(t))$, where $\mathbf{R}_{\text{face}} = [\hat{\mathbf{l}}_{\text{xy}},\, \hat{\mathbf{f}}_{\text{xy}},\, \hat{\mathbf{u}}_{\text{world}}]$ is constructed from horizontal hip-left and world up (already available via `get_facing_vectors()` in `reachkit/kinematics.py:144–161`):
$$\tilde{\mathbf{p}}_i^s(t) = (\mathbf{R}_{\text{face}}^s(t))^\top (\mathbf{p}_i^s(t) - \mathbf{p}_{\text{Hips}}^s(t)), \qquad \tilde{\mathbf{p}}_i^t(\mathbf{q}_t) = (\mathbf{R}_{\text{face}}^t(t))^\top (\mathbf{p}_i^t(\mathbf{q}_t) - \mathbf{p}_{\text{Hips}}^t(\mathbf{q}_t))$$
*(When computing world-space FK Jacobians at frame $t$, we simply rotate the target adapted edge vectors back into target world space via $\mathbf{R}_{\text{face}}^t(t)$ so the solver works directly on REACH's world-space $SE(3)$ kinematics without differentiating through the facing basis.)*

### 3.2 Graph Edges & Contact-Boosted Smooth Weighting (Eliminating Delaunay Flips)
In OmniRetarget, 100 dense object points smooth out discrete Delaunay edge flips. On an **11-node body-only graph**, per-frame `scipy.spatial.Delaunay` has $\sim 20\text{--}30$ tetrahedra and **flips diagonals discontinuously** whenever four joints become coplanar (e.g., arms passing torso mid-plane), causing $15\text{--}25\%$ jumps in uniform $1/|\mathcal{N}(i)|$ weights and visible arm pops.

Because $\binom{11}{2} = 55$ unordered pairs is tiny ($< 10\,\mu\text{s}$ in NumPy), we define the interaction graph as **all non-rigid-bone pairs** $\mathcal{E} = \{(i,j) : i \neq j,\; (i,j) \notin \mathcal{E}_{\text{bone}}\}$ (or union of Delaunay edges + semantic backbone with continuous weights; the complete non-bone graph is strictly $C^\infty$ in time!). Excluding direct rigid parent-child bone edges (like `Elbow–Hand`, `Knee–Foot`) is deliberate: FK already enforces exact bone lengths, so putting rigid bone edges in the Laplacian wastes rank and fights proportion changes.

For each directed pair $(i, j) \in \mathcal{E}$, let $d_{ij}^s(t) = \|\tilde{\mathbf{p}}_i^s(t) - \tilde{\mathbf{p}}_j^s(t)\|_2$, unit direction $\hat{\mathbf{u}}_{ij}^s(t) = (\tilde{\mathbf{p}}_i^s(t) - \tilde{\mathbf{p}}_j^s(t)) / \max(d_{ij}^s(t), \varepsilon)$, and let $g_{ij}^s(t)$ be the **source surface-to-surface gap**:
$$g_{ij}^s(t) = d_{ij}^s(t) - D_{ij}^{\text{con},s}(\hat{\mathbf{u}}_{ij}^s(t)), \qquad D_{ij}^{\text{con},s}(\hat{\mathbf{u}}) = R_i^s(\hat{\mathbf{u}}) + R_j^s(-\hat{\mathbf{u}})$$
where $R_i^s(\hat{\mathbf{u}})$ is the directional surface support radius of node $i$'s collision primitive along $\hat{\mathbf{u}}$ (for an ellipsoid $(\mathbf{R}_E, \mathbf{a})$: $R(\hat{\mathbf{u}}) = \|\mathbf{A}\mathbf{R}_E^\top \hat{\mathbf{u}}\|_2$ — exact support function of an ellipsoid; for a sphere/capsule cross-section: $r_i$).

Define **contact-boosted smooth inverse-distance weights** combining Ho, Komura & Tai (SIGGRAPH 2010) with SAIG/ReConForM's height-relative proximity kernel (Eq. 6 of `arXiv:2605.19355`):
$$\tilde{w}_{ij}(t) = \underbrace{\frac{1}{\big(d_{ij}^s(t) / h_s\big) + \varepsilon_0}}_{\text{Ho 2010 global posture tail}} \;+\; \underbrace{\gamma_{\text{con}} \exp\!\left(-\alpha_{\text{con}}\,\frac{\max\!\big(g_{ij}^s(t) - g_{\min}^s,\, 0\big)}{g_{\max}^s - g_{\min}^s}\right)}_{\text{SAIG/ReConForM contact & near-body boost}}$$
$$w_{ij}(t) = \frac{\tilde{w}_{ij}(t)}{\sum_{k \in \mathcal{N}(i)} \tilde{w}_{ik}(t)}$$
Recommended scale-free constants (height-normalized to source height $h_s$): $\varepsilon_0 = 0.08$, $\gamma_{\text{con}} = 6.0$, $\alpha_{\text{con}} = 3.0$, $g_{\min}^s = 0.015\,h_s$ ($\approx 2.6\text{ cm}$ on 1.75 m human), $g_{\max}^s = 0.14\,h_s$ ($\approx 24.5\text{ cm}$).
- **Far apart ($g_{ij}^s \gg g_{\max}^s$):** Exponential term vanishes; smooth $1/(d/h_s + \varepsilon_0)$ preserves global silhouette framing (MeshRet's distal half).
- **Contact / near-body ($g_{ij}^s \le g_{\min}^s$):** Contact boost dominates ($6\times$), locking hands onto cheeks, chest, hips, or opposite palm (MeshRet's proximal half) with $C^\infty$ temporal smoothness.

### 3.3 Exact Normalization Across Drastic Non-Uniform Scale (1.8 m Human $\to$ 1.0 m Chibi)
Observe the exact identity for any row-normalized Laplacian ($\sum_j w_{ij} = 1$):
$$\mathbf{L}(\tilde{\mathbf{p}}_i) = \tilde{\mathbf{p}}_i - \sum_{j \in \mathcal{N}(i)} w_{ij}\tilde{\mathbf{p}}_j = \sum_{j \in \mathcal{N}(i)} w_{ij}\,(\tilde{\mathbf{p}}_i - \tilde{\mathbf{p}}_j) = \sum_{j \in \mathcal{N}(i)} w_{ij}\,\mathbf{e}_{ij}$$
Because $\mathbf{L}(\tilde{\mathbf{p}}_i)$ is a convex combination of edge vectors $\mathbf{e}_{ij}$, we normalize across non-uniform morphology **at the edge level** before forming the target Laplacian coordinate!

#### Step 1: Anisotropic Rest-Pose + Surface-Offset Edge Scaling
In canonical T-pose (with both rigs arm-aligned to T-pose via REACH's existing `minimal_arc_rot` calibration), precompute for every pair $(i, j) \in \mathcal{E}$:
- Source & target rest center distances: $d_{ij}^{\text{rest},s} = \|\tilde{\mathbf{p}}_i^{\text{rest},s} - \tilde{\mathbf{p}}_j^{\text{rest},s}\|_2$, $d_{ij}^{\text{rest},t} = \|\tilde{\mathbf{p}}_i^{\text{rest},t} - \tilde{\mathbf{p}}_j^{\text{rest},t}\|_2$.
- Source & target rest contact radii sum along rest direction $\hat{\mathbf{u}}_{ij}^{\text{rest}}$: $D_{ij}^{\text{con,rest},s}$, $D_{ij}^{\text{con,rest},t}$.
- **Per-edge free-space gap scale ratio:**
  $$s_{ij}^{\text{gap}} = \operatorname{clip}\!\left(\frac{\max\!\big(d_{ij}^{\text{rest},t} - D_{ij}^{\text{con,rest},t},\; 0.02\,h_t\big)}{\max\!\big(d_{ij}^{\text{rest},s} - D_{ij}^{\text{con,rest},s},\; 0.02\,h_s\big)},\;\; 0.35\,\frac{h_t}{h_s},\;\; 2.2\,\frac{h_t}{h_s}\right)$$

At frame $t$, given source edge $\mathbf{e}_{ij}^s(t) = d_{ij}^s(t)\,\hat{\mathbf{u}}_{ij}^s(t)$ and directional target surface-contact distance $D_{ij}^{\text{con},t}(t) = R_i^t(\hat{\mathbf{u}}_{ij}^s) + R_j^t(-\hat{\mathbf{u}}_{ij}^s)$, define the **geometry-adapted target edge length & vector**:
$$d_{ij}^{\star,t}(t) = D_{ij}^{\text{con},t}(t) \;+\; s_{ij}^{\text{gap}} \cdot \max\!\Big(0,\;\; d_{ij}^s(t) - D_{ij}^{\text{con},s}(t)\Big)$$
$$\mathbf{e}_{ij}^{\star,t}(t) = d_{ij}^{\star,t}(t)\,\hat{\mathbf{u}}_{ij}^s(t)$$

#### Mathematical Sanity Check (1.8 m Human $\to$ 1.0 m Chibi)
Consider a 1.8 m SMPL-H actor ($R_{\text{Head}}^s = 0.10\text{ m}$, $R_{\text{Hand}}^s = 0.035\text{ m}$, arm $= 0.55\text{ m}$) retargeted to a 1.0 m chibi ($R_{\text{Head}}^t = 0.18\text{ m}$, $R_{\text{Hand}}^t = 0.030\text{ m}$, arm $= 0.28\text{ m}$):
1. **Canonical T-pose ($d^s = d^{\text{rest},s}$):** $d_{ij}^{\star,t} = D^{\text{con},t} + \frac{d^{\text{rest},t} - D^{\text{con},t}}{d^{\text{rest},s} - D^{\text{con},s}}(d^{\text{rest},s} - D^{\text{con},s}) = d_{ij}^{\text{rest},t}$ **identically** $\implies E_L(\text{T-pose}) \equiv 0$ despite a $3.5\times$ head-to-arm proportion mismatch!
2. **Cheek touch ($d^s = 0.135\text{ m} = D^{\text{con},s}$, so $g^s = 0$):** $d^{\star,t} = 0.18 + 0.030 + 0 = 0.210\text{ m}$ $\implies$ chibi palm lands **exact skin-tangent** on the 0.18 m chibi cheek (whereas uniform scaling $\alpha = 0.57$ gives $0.077\text{ m}$, stabbing **13.3 cm inside the skull**!).
3. **Hand clap ($d^s = 0.070\text{ m} = 2 R_{\text{Hand}}^s$, so $g^s = 0$):** $d^{\star,t} = 2 R_{\text{Hand}}^t = 0.060\text{ m}$ $\implies$ chibi palms meet cleanly at exact contact.
4. **Noisy monocular FlowHMR penetration ($d^s < D^{\text{con},s}$):** $\max(0, d^s - D^{\text{con},s}) = 0 \implies d^{\star,t} = D^{\text{con},t}$. Source interpenetration is **automatically sanitized to exact surface tangency** instead of propagating (fixing MeshRet & SAIG's #1 documented limitation).

#### Step 2: Zero-Training SAIG Reachability Surface Projection (Pre-IK Adaptation)
What if the human touches the **top crown of their head**, where $d_{\text{LH,Head}}^{\star,t} = 0.21\text{ m}$ above `Head*`, putting the target anchor at $\mathbf{a}_{\text{LH}}^\star = \tilde{\mathbf{p}}_{\text{Head}}^t + \mathbf{e}_{\text{LH,Head}}^{\star,t}$ which is $0.36\text{ m}$ from the chibi's shoulder — strictly exceeding $\ell_{\max}(\text{LH}) = 0.985 \cdot 0.28 = 0.276\text{ m}$?

Following SAIG's alternating insight (`Sec. 3.4.3`, `Eq. 14`), **adapt unreachable end-effector edges BEFORE the IK solve** (using the current/warm-started torso & head positions $\tilde{\mathbf{p}}_{b(e)}^t, \tilde{\mathbf{p}}_j^t$):
For any end-effector $i \in \{\text{LH}, \text{RH}\}$ and non-limb body anchor $j \in \{\text{Head}^\star, \text{Spine2}, \text{Hips}\}$ with active proximity weight $w_{ij}(t)$:
1. Form candidate anchor $\mathbf{a}_{ij} = \tilde{\mathbf{p}}_j^t + \mathbf{e}_{ij}^{\star,t}$.
2. Let $\mathbf{s}_e = \tilde{\mathbf{p}}_{b(e)}^t$ be the shoulder position and $\ell_{\max}(e) = 0.985\,(\ell_{\text{upper}}^t + \ell_{\text{lower}}^t)$ (plus modest $+0.05\,\ell_{\text{arm}}^t$ allowance for cooperative clavicle shrug).
3. If $\|\mathbf{a}_{ij} - \mathbf{s}_e\|_2 > \ell_{\max}(e)$, solve the tiny 2-constraint surface-reach projection:
   $$\hat{\mathbf{a}}_{ij} = \arg\min_{\mathbf{a} \in \mathbb{R}^3} \;\frac{1}{2}\|\mathbf{a} - \mathbf{a}_{ij}\|_2^2 \quad \text{s.t.}\quad \phi_{\mathcal{C}_j}(\mathbf{a}) \ge R_i^t,\;\; \|\mathbf{a} - \mathbf{s}_e\|_2 \le \ell_{\max}(e)$$
   **Fast closed-form alternating projection (5 iterations, $< 5\,\mu\text{s}$):**
   - Project onto reach ball: $\mathbf{a} \leftarrow \mathbf{s}_e + \ell_{\max}(e)\,\frac{\mathbf{a} - \mathbf{s}_e}{\|\mathbf{a} - \mathbf{s}_e\|_2}$.
   - Project outside target collision surface $\mathcal{C}_j$ (using exact SDF & normal from Section 5): if $\phi_{\mathcal{C}_j}(\mathbf{a}) < R_i^t$, set $\mathbf{a} \leftarrow \mathbf{a} + (R_i^t - \phi_{\mathcal{C}_j}(\mathbf{a}))\,\hat{\mathbf{n}}_{\mathcal{C}_j}(\mathbf{a})$.
   - Replace $\mathbf{e}_{ij}^{\star,t} \leftarrow \hat{\mathbf{a}}_{ij} - \tilde{\mathbf{p}}_j^t$ (and symmetrically $\mathbf{e}_{ji}^{\star,t} = -\mathbf{e}_{ij}^{\star,t}$).

Result: An unreachable crown-of-head touch slides smoothly down the chibi's skull surface to the highest **reachable** temple/ear point while remaining strictly outside the head/hair ellipsoid!

#### Step 3: Scale-Invariant Target Laplacian & Vectorized Jacobian
Assemble the adapted target Laplacian coordinate for each node $i \in \{1,\dots,N\}$ (rotated back to target world space via $\mathbf{R}_{\text{face}}^t$):
$$\mathbf{L}_i^{\star,t}(t) = \mathbf{R}_{\text{face}}^t(t)\sum_{j \in \mathcal{N}(i)} w_{ij}(t)\,\mathbf{e}_{ij}^{\star,t}(t)$$
and the actual target Laplacian coordinate from forward kinematics $\mathbf{p}^t(\mathbf{q}_t) \in \mathbb{R}^{N \times 3}$:
$$\mathbf{L}_i(\mathbf{q}_t) = \mathbf{p}_i^t(\mathbf{q}_t) - \sum_{j \in \mathcal{N}(i)} w_{ij}(t)\,\mathbf{p}_j^t(\mathbf{q}_t) = \big(L(t)\,\mathbf{p}^t(\mathbf{q}_t)\big)_i$$
where $L_{ii}(t) = 1$ and $L_{ij}(t) = -w_{ij}(t)$ for $j \neq i$.

To make the objective **completely scale-invariant** across 0.5 m fairies, 1.0 m chibis, and 2.5 m ogres (so one fixed set of regularization weights works for all rigs!), normalize by target height $h_t$:
$$E_{\text{IM}}(\mathbf{q}_t) = \frac{1}{2\,h_t^2} \sum_{i=1}^{N} \alpha_i \left\| \mathbf{L}_i(\mathbf{q}_t) - \mathbf{L}_i^{\star,t}(t) \right\|_2^2$$
with node weights $\alpha_i = 2.0$ for end-effectors (`LeftHand*`, `RightHand*`, `LeftFoot`, `RightFoot`) and $\alpha_i = 1.0$ for interior nodes. Its exact Jacobian w.r.t. the joint tangent vector $\delta\mathbf{q} \in \mathbb{R}^{n_{\text{dof}}}$ is (identical in structure to OmniRetarget `interaction_mesh_retargeter.py:633–634`):
$$\mathbf{J}_L(\mathbf{q}_t) = \big(L(t) \otimes I_3\big)\,\mathbf{J}_V(\mathbf{q}_t) \in \mathbb{R}^{3N \times n_{\text{dof}}}$$
where each 3-row block of $\mathbf{J}_V(\mathbf{q}_t)$ is the analytical screw Jacobian of node $\mathbf{p}_i^t(\mathbf{q}_t)$ derived in Section 5.3.

---

## 4. Part II: Zero-Config Auto-Fitting of Collision Primitives from REACH Bind Mesh

Given ONLY the standard `--include-mesh` output of `blender/export_canonical_npz.py` — `verts` $\mathbf{V} \in \mathbb{R}^{V \times 3}$, `faces` $\mathbf{F} \in \mathbb{Z}^{F \times 3}$, `weights` $\mathbf{W} \in \mathbb{R}^{V \times J}$, `rest` $\mathbf{T}^{\text{rest}} \in SE(3)^J$, `rest_tails` $\in \mathbb{R}^{J \times 3}$, `names`, `parents` — the following deterministic algorithm auto-fits tight, stylized-aware collision primitives in **$< 40\text{ ms}$ once per character** with **zero hand-authored config**.

### Step 1: Canonical Role Resolution & Hierarchical Weight Collapse
1. Call `bidx = resolve_humanoid_bones(names, bone_map=bone_map)` (`reachkit/skeleton.py:129`).
2. Define the canonical collision body set $\mathcal{B}_{\text{col}}$ (up to 15 links, gracefully skipping any missing optional spine link):
   - Core/Axial: `Hips`, `Spine`, `Spine1`, `Spine2`, `Head` *(note: `Neck` weights can be collapsed into `Spine2` or `Head` — collapsing `Neck` into `Head` if short or keeping as a tiny capsule prevents neck-chin gaps)*.
   - Arms: `LeftArm`, `LeftForeArm`, `LeftHand`, `RightArm`, `RightForeArm`, `RightHand` *(collapse `LeftShoulder`/`RightShoulder` clavicles into `Spine2` for collision so deltoid/chest stays unified)*.
   - Legs: `LeftUpLeg`, `LeftLeg`, `LeftFoot`, `RightUpLeg`, `RightLeg`, `RightFoot` *(collapse `ToeBase` into `Foot`)*.
3. **Collapse ALL secondary / physics / finger / hair / skirt / accessory bones up the parent tree** (exactly generalizing `reachkit/kinref_bridge.py:222–231`):
   - Every non-canonical bone $j \notin \mathcal{B}_{\text{col}}$ walks `p = parents[j]` until hitting the nearest ancestor $b \in \mathcal{B}_{\text{col}}$ (e.g., `Hair_L_01..05` $\to$ `Head`; `Skirt_F_01..03` $\to$ `Hips`; `LeftHandIndex1..3` $\to$ `LeftHand`; `Breast_L`, `Collar`, `Backpack` $\to$ `Spine2`), accumulating $W^{\text{col}}_{:, b} \mathrel{+}= W_{:, j}$.
   - **Important sub-tagging for hair & skirt:** Keep track of a boolean flag per vertex `is_secondary[v]` (true if $\sum_{j \in \text{desc}(b) \setminus \{b\}} W_{v,j} > 0.35$) — helpful for distinguishing primary skull vs dangling hair or primary pelvis vs skirt hem, though our geometric residual fitter below works even if hair/skirt are baked directly into `Head`/`Hips` weights!
   - **Guard against `export_canonical_npz.py:120` bone-0 fallback:** If bone `0` is a `Root` above `Hips`, discard vertices with `weights[:, 0] > 0.999` whose distance to the skeleton bounding box exceeds $0.25\,h_t$, and in all cases run the robust quantile filter below.

### Step 2: Area-Weighted Vertex Masses (Defeating Dense Anime Face/Accessory Bias)
Anime/stylized characters often have 40% of their vertices concentrated in eyes, eyelashes, lips, and belt buckles while thighs/arms have sparse quads. Unweighted PCA or quantiles will violently skew the head ellipsoid toward the eyes/nose!
Compute per-vertex Voronoi/barycentric surface area $A_v$ from `verts`, `faces`:
$$A_f = \frac{1}{2}\big\|(\mathbf{v}_{f_1} - \mathbf{v}_{f_0}) \times (\mathbf{v}_{f_2} - \mathbf{v}_{f_0})\big\|_2, \qquad A_v = \frac{1}{3}\sum_{f \ni v} A_f$$
For each collision link $b \in \mathcal{B}_{\text{col}}$, select its support vertex set:
$$\mathcal{I}_b = \{v : W^{\text{col}}_{v,b} \ge 0.50\} \quad \big(\text{fallback } \arg\max_k W^{\text{col}}_{v,k} = b \text{ if } |\mathcal{I}_b| < 16\big)$$
with per-vertex area-skin mass $m_{v,b} = A_v \cdot W^{\text{col}}_{v,b}$ (normalized to $\sum_{v \in \mathcal{I}_b} \hat{m}_{v,b} = 1$). Let $\operatorname{wQuantile}_p(\{x_v\}, \{\hat{m}_v\})$ denote the weighted $p$-th quantile.

### Step 3: Bone Segment & Primitive Auto-Fitting Rules by Anatomy
Transform vertices $\mathbf{x}_v \in \mathcal{I}_b$ into bone $b$'s bind-local frame: $\mathbf{y}_v = (\mathbf{R}_b^{\text{rest}})^\top (\mathbf{x}_v - \mathbf{p}_b^{\text{rest}})$ so fitted primitives ride rigidly on bone $b$'s world transform $(\mathbf{R}_b(t), \mathbf{p}_b(t))$ during animation with zero recomputation!

Define the bone's local axis segment $[\mathbf{0}, \mathbf{u}_b L_b]$ where the distal endpoint $\mathbf{p}_{\text{end},b}^{\text{rest}}$ is the child canonical joint position (or `rest_tails[b]` for leaves like `Head`, `LeftHand`, `LeftFoot`).

#### A. Tubular Limbs (`Left/RightArm`, `Left/RightForeArm`, `Left/RightUpLeg`, `Left/RightLeg`, `Left/RightFoot`) $\to$ **Seam-Trimmed Capsule (auto-upgraded to Round-Cone if tapered/puffy)**
1. Project $\mathbf{y}_v$ onto bone unit axis $\hat{\mathbf{u}}_b$: longitudinal coordinate $s_v = \mathbf{y}_v \cdot \hat{\mathbf{u}}_b$, radial vector $\mathbf{r}_{\perp,v} = \mathbf{y}_v - s_v \hat{\mathbf{u}}_b$, radius $\rho_v = \|\mathbf{r}_{\perp,v}\|_2$.
2. **Seam-trimming:** Exclude joint-crease vertices near the proximal/distal seam ($s_v < 0.10 L_b$ or $s_v > 0.90 L_b$, or $W^{\text{col}}_{v,b} < 0.65$) when computing cross-sectional radii so armpit/crotch blending vertices never bloat limb radii.
3. **Taper check (auto-detects puffy kimono sleeves, flared boots, conical thighs!):** Split the seam-trimmed vertices at the midpoint $s_{\text{mid}} = 0.5 L_b$ into proximal half $\mathcal{I}_b^{\text{prox}}$ and distal half $\mathcal{I}_b^{\text{dist}}$:
   $$r_1 = \operatorname{wQuantile}_{0.93}(\rho_v : v \in \mathcal{I}_b^{\text{prox}}), \qquad r_2 = \operatorname{wQuantile}_{0.93}(\rho_v : v \in \mathcal{I}_b^{\text{dist}})$$
   Compute endpoints with hemispherical inset so the capsule caps match the true longitudinal span:
   $$s_a = \min\!\big(\max(0,\, \operatorname{wQuantile}_{0.05}(s_v) + 0.5 r_1),\; 0.45 L_b\big), \qquad s_b = \max\!\big(\min(L_b,\, \operatorname{wQuantile}_{0.95}(s_v) - 0.5 r_2),\; 0.55 L_b\big)$$
   - If $\frac{\max(r_1, r_2)}{\min(r_1, r_2)} > 1.25$ and $|r_1 - r_2| < 0.9(s_b - s_a)$: emit a **Round-Cone (Tapered Capsule)** $(s_a \hat{\mathbf{u}}_b,\, s_b \hat{\mathbf{u}}_b,\, r_1,\, r_2)$! *(Captures wide manga sleeves, conical boots, tapered thighs automatically.)*
   - Otherwise: emit a standard **Capsule** $(s_a \hat{\mathbf{u}}_b,\, s_b \hat{\mathbf{u}}_b,\, r = \operatorname{wQuantile}_{0.93}(\rho_v))$.
   - Compute centroid offset in the radial plane $\bar{\mathbf{r}}_\perp = \sum \hat{m}_v \mathbf{r}_{\perp,v}$ and shift both endpoints by $\bar{\mathbf{r}}_\perp$ (handles off-center rigs where bone joints sit slightly behind the visual limb center, e.g., feet/calves!).

#### B. Hands (`LeftHand`, `RightHand` + collapsed fingers) $\to$ **Thin Oriented Ellipsoid**
A spherical hand proxy is too thick along the palm normal (causing false repulsion during claps/cheek touches). Instead, fit an **area-weighted oriented ellipsoid**:
1. Compute weighted mean $\boldsymbol{\mu} = \sum_v \hat{m}_v \mathbf{y}_v$ and covariance $\boldsymbol{\Sigma} = \sum_v \hat{m}_v (\mathbf{y}_v - \boldsymbol{\mu})(\mathbf{y}_v - \boldsymbol{\mu})^\top$.
2. Eigendecompose $\boldsymbol{\Sigma} = \mathbf{Q}\operatorname{diag}(\lambda_1, \lambda_2, \lambda_3)\mathbf{Q}^\top$ ($\det \mathbf{Q} = +1$, sorted $\lambda_1 \ge \lambda_2 \ge \lambda_3$).
3. Project onto principal axes $z_{v,k} = \mathbf{q}_k^\top (\mathbf{y}_v - \boldsymbol{\mu})$. Set centered box bounds $lo_k = \operatorname{wQuantile}_{0.04}(z_{v,k})$, $hi_k = \operatorname{wQuantile}_{0.96}(z_{v,k})$, center $\mathbf{c} = \boldsymbol{\mu} + \mathbf{Q}\frac{lo + hi}{2}$, and initial semi-axes $a_k^{(0)} = \max(\frac{hi_k - lo_k}{2},\, 0.008\,h_t)$.
4. Compute **tight enclosing ellipsoid scale** $\kappa = \operatorname{wQuantile}_{0.92}\!\left(\sqrt{\sum_{k=1}^3 \left(\frac{\mathbf{q}_k^\top(\mathbf{y}_v - \mathbf{c})}{a_k^{(0)}}\right)^2}\right)$, capped to $[0.85, 1.30]$, and set $\mathbf{a} = \kappa\,\mathbf{a}^{(0)}$.
   - On a real hand: $a_1 \approx 0.06\text{--}0.09\text{ m}$ (wrist-to-fingertip), $a_2 \approx 0.035\text{--}0.045\text{ m}$ (palm width), $a_3 \approx 0.014\text{--}0.022\text{ m}$ (thin palm thickness!).

#### C. Torso (`Spine`, `Spine1`, `Spine2`) $\to$ **Oriented Ellipsoid(s)**
1. Fit the exact same **area-weighted quantile-scaled oriented ellipsoid** $(\mathbf{c}_b, \mathbf{Q}_b, \mathbf{a}_b)$ per distinct torso bone (deduplicating when `Spine1 == Spine2` on 2-spine VRM rigs).
2. Because human/anime torsos have lateral width $\approx 1.5\text{--}1.8\times$ anteroposterior chest depth, an oriented ellipsoid hugs the front chest and back tightly without pushing arms awkwardly sideways like a cylinder/capsule would.
3. If `Spine2` carries bulky front/back accessories (armor chestplate, backpack, cape collar), run the **Residual Multi-Lobe Fitting** (Rule E below, $K_{\max} = 2$) so a backpack behind the character does not bloat the front chest!

#### D. Hips / Pelvis / Flared Skirt / Coat (`Hips` + collapsed skirt/belt/coat children) $\to$ **Automatic Flared Round-Cone vs. Ellipsoid**
1. Project $\mathbf{y}_v \in \mathcal{I}_{\text{Hips}}$ onto the character's bind-local vertical axis $\hat{\mathbf{u}}_{\text{up}, \text{Hips}} = (\mathbf{R}_{\text{Hips}}^{\text{rest}})^\top \hat{\mathbf{u}}_{\text{world}}$: height $h_v = \mathbf{y}_v \cdot \hat{\mathbf{u}}_{\text{up}}$, horizontal radius $\rho_v = \|\mathbf{y}_v - h_v \hat{\mathbf{u}}_{\text{up}}\|_2$.
2. Compute vertical span $[h_{\text{bot}}, h_{\text{top}}] = [\operatorname{wQuantile}_{0.04}(h_v),\, \operatorname{wQuantile}_{0.96}(h_v)]$, upper-slice radius $r_{\text{top}} = \operatorname{wQuantile}_{0.95}(\rho_v : h_v \ge h_{\text{top}} - 0.35(h_{\text{top}} - h_{\text{bot}}))$, and lower-hem radius $r_{\text{bot}} = \operatorname{wQuantile}_{0.95}(\rho_v : h_v \le h_{\text{bot}} + 0.35(h_{\text{top}} - h_{\text{bot}}))$.
3. **Automatic Skirt/Coat Detection (zero config!):**
   - If $r_{\text{bot}} > 1.22\, r_{\text{top}}$ and $(h_{\text{top}} - h_{\text{bot}}) > 0.10\,h_t$: fit a **Flared Round-Cone** with axis along $\hat{\mathbf{u}}_{\text{up}}$ from $h_{\text{top}} - 0.3 r_{\text{top}}$ down to $h_{\text{bot}} + 0.3 r_{\text{bot}}$ with top radius $r_{\text{top}}$ and hem radius $r_{\text{bot}}$ (directly replacing the hardcoded skirt cone in `reachkit/intent.py:206–225`!).
   - Otherwise (pants/shorts/bodysuit): fit an **Oriented Ellipsoid** $(\mathbf{c}_{\text{Hips}}, \mathbf{Q}_{\text{Hips}}, \mathbf{a}_{\text{Hips}})$.

#### E. Head + Bulky Anime Hair (`Head` + collapsed hair/hat/ear/ponytail children) $\to$ **Core Cranial Ellipsoid + Iterative Residual Multi-Lobe Fitting**
A single sphere/ellipsoid fails catastrophically on anime characters with **side hair locks, twin-tails, high ponytails, hats, or bunny ears**: fitting one ellipsoid to `Head + twin-tails` creates a gigantic watermelon swallowing the shoulders! Instead:
1. **Stage 1 (Core Cranial Ellipsoid $\mathcal{E}_0$):**
   - Prefer primary-head vertices $\mathcal{I}_{\text{core}} = \{v \in \mathcal{I}_{\text{Head}} : \neg\text{is\_secondary}[v]\}$ if $|\mathcal{I}_{\text{core}}| \ge 32$; else use all $\mathcal{I}_{\text{Head}}$ trimmed to vertices within the weighted 80th percentile distance from the weighted median point $\mathbf{m}_{\text{med}}$ (geometric median via 5 Weiszfeld steps — immune to long ponytails!).
   - Fit oriented ellipsoid $\mathcal{E}_0 = (\mathbf{c}_0, \mathbf{Q}_0, \mathbf{a}_0)$ with tightness quantile $p = 0.90$ (captures skull + face + close bangs tightly).
2. **Stage 2 (Iterative Residual Hair/Hat Lobe Extraction, $k = 1, \dots, K_{\max} = 3$):**
   - Evaluate exact signed distance $\phi_{\text{cur}}(\mathbf{y}_v) = \min_{m < k} \phi_{\mathcal{E}_m}(\mathbf{y}_v)$ for all $v \in \mathcal{I}_{\text{Head}}$.
   - Find uncovered outlier vertices $\mathcal{U} = \{v \in \mathcal{I}_{\text{Head}} : \phi_{\text{cur}}(\mathbf{y}_v) > \tau_{\text{res}}\}$, where $\tau_{\text{res}} = 0.018\,h_t$ ($\approx 1.8\text{ cm}$ on 1.0 m chibi, $3.1\text{ cm}$ on 1.75 m adult).
   - **Stopping rule:** Stop if uncovered surface area $\sum_{v \in \mathcal{U}} A_v < 0.05 \sum_{v \in \mathcal{I}_{\text{Head}}} A_v$ (less than 5% of head+hair area sticks out $\implies$ bald/short-hair characters automatically emit **1** ellipsoid!).
   - Otherwise, partition $\mathcal{U}$ into spatial lobes via **connected mesh components** on `faces` (or deterministic farthest-point weighted $k$-means with $K \in \{1, 2, 3\}$ selecting smallest $K$ whose per-cluster ellipsoids/capsules cover $\ge 94\%$ of area within $\tau_{\text{res}}$).
   - For each lobe cluster $\mathcal{U}_c$: fit an **Oriented Ellipsoid** (or **Capsule** if principal eigenvalue ratio $\sqrt{\lambda_1 / \lambda_2} > 2.2$, automatically capturing long twin-tails or hanging side-hair locks!).
   - **Optional safety cap on long hanging back hair:** If a residual lobe extends below `Spine2` height AND lies in the rear hemisphere behind the torso, assign it a softer collision weight (`0.35`) since dynamic cloth/hair yields slightly to arms, whereas front/side bangs and cranial skull keep full stiffness (`1.0`).

### Step 4: Automatic Collision-Pair Exclusion & Bind-Pose Clearance Calibration
Let $\mathcal{P} = \{P_1, \dots, P_M\}$ ($M \approx 16\text{--}22$ primitives total across the entire character!) be the fitted primitives, each rigidly attached to a bone $b(P_p) \in \mathcal{B}_{\text{col}}$.
Build the active self-collision pair list $\mathcal{C}_{\text{pairs}}$ automatically:
1. **Topology exclusion:** Exclude pair $(p, q)$ if $b(P_p) = b(P_q)$ OR shortest-path bone graph distance $d_{\text{skel}}(b(P_p), b(P_q)) \le 2$ *(prevents `Head`–`Spine2`, `Spine1`–`Hips`, `LeftArm`–`Spine2`, `LeftArm`–`LeftHand`, `LeftUpLeg`–`Hips` seam artifacts)*.
   - **Exception:** Keep `LeftHand` vs `RightHand`, `LeftForeArm` vs `RightForeArm`, `LeftUpLeg/LeftLeg` vs `RightUpLeg/RightLeg` (`d_skel(LeftUpLeg, RightUpLeg) = 2` via `Hips` — explicitly **include** contralateral thigh/calf/foot pairs!).
2. **Rest-pose overlap calibration:** Evaluate $\phi_{pq}(\text{rest})$ for every $(p, q) \in \mathcal{C}_{\text{pairs}}$. Store per-pair baseline floor:
   $$\phi_{pq}^{\text{floor}} = \min\!\big(0.0,\; \phi_{pq}(\text{rest}) - 0.002\big)$$
   During solving, measure effective signed distance $\tilde{\phi}_{pq}(\mathbf{q}) = \phi_{pq}(\mathbf{q}) - \phi_{pq}^{\text{floor}}$. If an A-pose character's puffy sleeves already graze its torso by 1 cm in bind pose, $\tilde{\phi}_{pq}(\text{rest}) = +0.002\text{ m}$ (calm, zero explosive repulsion at rest!), while penetrating *deeper* than bind pose immediately triggers full restoring gradients.

---

## 5. Part III: Smooth $C^2$ Barrier / SDF Penalty, Analytical Screw-Jacobians & Failure Modes

### 5.1 Closed-Form Differentiable Primitive SDFs (All Numerically Verified to $< 10^{-9}$)
Every primitive pair $(A, B)$ returns three exact quantities in world space: signed distance $\phi_{AB}(\mathbf{q}) \in \mathbb{R}$, closest surface/axis-witness points $\mathbf{c}_A \in \mathbb{R}^3$ (attached to bone $b_A$) and $\mathbf{c}_B \in \mathbb{R}^3$ (attached to bone $b_B$), and unit separating normal $\hat{\mathbf{n}}_W \in \mathbb{S}^2$ pointing **from $B$ toward $A$**.

1. **Capsule $A = ([\mathbf{a}_1, \mathbf{b}_1], r_A)$ vs. Capsule $B = ([\mathbf{a}_2, \mathbf{b}_2], r_B)$:**
   Minimize $\|\mathbf{a}_1 + s(\mathbf{b}_1 - \mathbf{a}_1) - \mathbf{a}_2 - t(\mathbf{b}_2 - \mathbf{a}_2)\|_2^2$ over $(s,t) \in [0,1]^2$ via Ericson's exact clamped linear-complementarity formula (handling parallel segments via midpoint overlap). Let $\mathbf{c}_A = \mathbf{a}_1 + s^\star(\mathbf{b}_1 - \mathbf{a}_1)$, $\mathbf{c}_B = \mathbf{a}_2 + t^\star(\mathbf{b}_2 - \mathbf{a}_2)$, $\mathbf{v} = \mathbf{c}_A - \mathbf{c}_B$:
   $$\phi_{AB} = \|\mathbf{v}\|_2 - (r_A + r_B), \qquad \hat{\mathbf{n}}_W = \frac{\mathbf{v}}{\sqrt{\|\mathbf{v}\|_2^2 + \varepsilon^2}}$$
2. **Point/Sphere $(\mathbf{x}, r_A)$ vs. Oriented Ellipsoid $(\mathbf{c}_E, \mathbf{R}_E, \mathbf{a} = (a_x, a_y, a_z))$:**
   *Do NOT use Quilez's algebraic approximation $k_0(k_0-1)/k_1$ for deep penetration*, because as $\mathbf{y} \to \mathbf{0}$ it falsely collapses to $\tilde{\phi} \to 0$ instead of $-\min_m a_m$, destroying deep-penetration escape gradients! Instead use **Eberly's exact Newton-secular solver** (5–8 safeguarded iterations, $< 3\,\mu\text{s}$):
   - Transform to local octant: $\mathbf{y} = \mathbf{R}_E^\top(\mathbf{x} - \mathbf{c}_E)$, $\mathbf{s} = \operatorname{sign}(\mathbf{y})$, $\mathbf{z} = |\mathbf{y}|$, $\text{inside} = \left(\sum_m (z_m / a_m)^2 < 1\right)$.
   - Solve strictly decreasing convex 1D secular equation on $t \in (-\min_{z_m > 0} a_m^2, +\infty)$:
     $$g(t) = \sum_{m: z_m > 0} \left(\frac{a_m z_m}{t + a_m^2}\right)^2 - 1 = 0, \qquad g'(t) = -2\sum_{m: z_m > 0} \frac{a_m^2 z_m^2}{(t + a_m^2)^3}$$
     *(Safeguard bracket $[t_{\text{lo}}, t_{\text{hi}}]$: for `inside`, $t \in (-\min a_m^2, 0)$; for `outside`, $t \in [0, \|\mathbf{a} \odot \mathbf{z}\|_2 - \min a_m^2]$. To avoid the degenerate interior focal ellipse when $z_k = 0$ on the smallest axis $k = \arg\min a_m$, clamp $z_m \leftarrow \max(z_m, 10^{-9} a_m)$ or apply Eberly's closed-form lift $y_k^\star = \pm a_k\sqrt{1 - \sum_{m\neq k}(a_m y_m/(a_m^2 - a_k^2))^2}$.)*
   - Exact closest point & outward normal:
     $$y_m^\star = s_m \frac{a_m^2 z_m}{t^\star + a_m^2}, \qquad \mathbf{c}_B = \mathbf{c}_E + \mathbf{R}_E \mathbf{y}^\star, \qquad \hat{\mathbf{n}}_W = \mathbf{R}_E \frac{\mathbf{A}^{-2}\mathbf{y}^\star}{\|\mathbf{A}^{-2}\mathbf{y}^\star\|_2}$$
     $$\phi_{AB} = \operatorname{sign}\!\left(\|\mathbf{A}^{-1}\mathbf{y}\|_2 - 1\right)\|\mathbf{y} - \mathbf{y}^\star\|_2 - r_A, \qquad \mathbf{c}_A = \mathbf{x}$$
   - **Capsule/Ellipsoid vs. Ellipsoid:** Represent the moving limb capsule (forearm/hand/shin) by $K_s = 3$ inscribed spheres along its segment $[\mathbf{a}_1, \mathbf{b}_1]$ (or 3-step alternating projection between segment $[0,1]$ and ellipsoid surface) and aggregate via smooth min (LogSumExp with temperature $\beta = 0.005\text{ m}$) or individual sphere-ellipsoid barrier terms. Individual sphere-ellipsoid terms are strictly additive, $C^2$, and let both wrist and elbow receive simultaneous independent torque!
3. **Point/Sphere $(\mathbf{x}, r_A)$ vs. Flared Round-Cone (Tapered Capsule) $([\mathbf{p}_1, \mathbf{p}_2], r_1, r_2)$:**
   Let $\mathbf{ba} = \mathbf{p}_2 - \mathbf{p}_1$, $l^2 = \|\mathbf{ba}\|_2^2$, $\Delta r = r_1 - r_2$, $a^2 = l^2 - (\Delta r)^2$.
   *(Guard: if $a^2 \le 10^{-10}$, the larger sphere encloses the smaller; degenerate cleanly to a single sphere at $\arg\max(r_1, r_2)$.)*
   Let $\mathbf{pa} = \mathbf{x} - \mathbf{p}_1$, $y = \mathbf{pa} \cdot \mathbf{ba}$, $z = y - l^2$, $\mathbf{v} = l^2\mathbf{pa} - y\mathbf{ba}$, $x^2 = \|\mathbf{v}\|_2^2$, $y^2 = y^2 l^2$, $z^2 = z^2 l^2$, $k = \operatorname{sign}(\Delta r)(\Delta r)^2 x^2$:
   $$\phi_{\text{RC}}(\mathbf{x}) = \begin{cases} \dfrac{\sqrt{x^2 + z^2}}{l^2} - r_2, & \operatorname{sign}(z)\,a^2 z^2 > k \quad (\text{cap 2},\; s^\star = 1) \\[6pt] \dfrac{\sqrt{x^2 + y^2}}{l^2} - r_1, & \operatorname{sign}(y)\,a^2 y^2 < k \quad (\text{cap 1},\; s^\star = 0) \\[6pt] \dfrac{\sqrt{x^2 a^2 / l^2} + y\,\Delta r}{l^2} - r_1, & \text{otherwise (conical body)} \end{cases}$$
   with unit normal $\hat{\mathbf{n}}_W = \nabla_{\mathbf{x}}\phi_{\text{RC}}$ (for caps: $(\mathbf{x} - \mathbf{p}_{1,2})/\|\cdot\|$; for conical body: $\frac{\sqrt{a^2/l^2}\,\hat{\mathbf{v}} + (\Delta r / l)\,\hat{\mathbf{ba}}}{1}$ which has exact unit norm since $(a^2 + \Delta r^2)/l^2 \equiv 1$!) and witness point $\mathbf{c}_B = \mathbf{x} - \phi_{\text{RC}}\hat{\mathbf{n}}_W$. Verified numerically against 50,001-sphere union ground truth to $< 4 \times 10^{-11}$!

### 5.2 $C^2$ Smooth Barrier Penalty & Intent-Adaptive Contact Margin
Standard IPC logarithmic barriers $-(\phi - \hat{d})^2\ln(\phi/\hat{d})$ explode to $+\infty / \text{NaN}$ when the initial direct-FK pose from FlowHMR starts **already penetrating** ($\phi \le 0$), while plain $\max(0, -\phi)^2$ has a $C^1$ curvature jump at $\phi = 0$ that causes Gauss-Newton step oscillation.

Define penetration violation beyond an **intent-adaptive margin** $m_{pq}(t)$:
$$u_{pq}(\mathbf{q}) = m_{pq}(t) - \tilde{\phi}_{pq}(\mathbf{q})$$
Use the **$C^2$ Cubic-to-Quadratic Penetration Penalty** with smooth activation band $\delta_{pq}(t) > 0$:
$$\Psi(u;\,\delta) = \begin{cases} 0, & u \le 0 \\[4pt] \dfrac{u^3}{3\delta}, & 0 < u < \delta \\[6pt] u^2 - \delta u + \dfrac{\delta^2}{3}, & u \ge \delta \end{cases}, \qquad \Psi'(u;\,\delta) = \begin{cases} 0, & u \le 0 \\[4pt] \dfrac{u^2}{\delta}, & 0 < u < \delta \\[4pt] 2u - \delta, & u \ge \delta \end{cases}, \qquad \Psi''(u;\,\delta) = \begin{cases} 0, & u \le 0 \\[4pt] \dfrac{2u}{\delta}, & 0 < u < \delta \\[4pt] 2, & u \ge \delta \end{cases}$$
**Properties (all verified numerically):**
- Strictly $C^2$-continuous everywhere on $\mathbb{R}$ (at both $u=0$ and $u=\delta$).
- Strictly finite and quadratic ($\Psi'' = 2$, ideal conditioning for Gauss-Newton / L-BFGS / SQP!) even when initialized 15 cm inside a giant chibi head!
- Identically zero energy and zero gradient once $\tilde{\phi}_{pq} \ge m_{pq}(t)$ (zero spurious drift in free space).

#### Intent-Adaptive Margin $m_{pq}(t)$ (Solving Clap & Cheek-Touch Over-Repulsion!)
Let $g_{b(p),b(q)}^s(t)$ be the source surface-to-surface gap between the corresponding canonical links in the source SMPL-H clip. Define:
$$\sigma_{\text{free}}(t) = \operatorname{smoothstep}\!\left(\frac{g_{b(p),b(q)}^s(t) - 0.015\,h_s}{0.055\,h_s - 0.015\,h_s}\right) \in [0, 1]$$
$$m_{pq}(t) = m_{\text{con}} + \big(m_{\text{free}} - m_{\text{con}}\big)\,\sigma_{\text{free}}(t), \qquad \delta_{pq}(t) = \delta_{\text{con}} + \big(\delta_{\text{free}} - \delta_{\text{con}}\big)\,\sigma_{\text{free}}(t)$$
with target-height-scaled defaults: $m_{\text{free}} = 0.015\,h_t$ ($1.5\text{ cm}$ on 1.0 m chibi), $m_{\text{con}} = 0.002\,h_t$ ($2\text{ mm}$ skin touch!), $\delta_{\text{free}} = 0.015\,h_t$, $\delta_{\text{con}} = 0.004\,h_t$.
- **During intentional claps, cheek touches, praying, hands-on-hips** ($g^s \le 0.015\,h_s \implies \sigma_{\text{free}} = 0$): Margin shrinks to 2 mm with a tight 4 mm cubic ramp. Because our Interaction Mesh target $d_{ij}^{\star,t} = D_{ij}^{\text{con},t}$ aims for exact surface tangency ($\tilde{\phi} = 0\text{--}2\text{ mm}$), **the interaction mesh attraction and the collision barrier meet at the exact same equilibrium without fighting!**
- **During non-contact swings** ($g^s \ge 0.055\,h_s \implies \sigma_{\text{free}} = 1$): Full 1.5 cm safety cushion smoothly steers forearms/hands around anime hair, sleeves, and flared skirts.

### 5.3 Exact Analytical Gradient w.r.t. Joint Angles (Unified Screw-Jacobian Formula)
Parameterize per-joint incremental updates on the Lie algebra $\mathfrak{so}(3)$ directly around current REACH local matrices $\mathbf{R}_k^{\text{loc}} \in SO(3)$ (zero gimbal lock, matching REACH's pure $SE(3)$ representation):
$$\mathbf{R}_k^{\text{loc}}(\delta\boldsymbol{\omega}_k) = \exp\!\big([\delta\boldsymbol{\omega}_k]_\times\big)\,\mathbf{R}_k^{\text{loc}}, \qquad \mathbf{t}_{\text{root}}(\delta\mathbf{t}_0) = \mathbf{t}_{\text{root}} + \delta\mathbf{t}_0$$
where $\delta\boldsymbol{\omega}_k \in \mathbb{R}^3$ is expressed in parent bone $p(k)$'s frame, so its world-space angular velocity axis is $\delta\boldsymbol{\omega}_k^W = \mathbf{R}_{p(k)}^W\,\delta\boldsymbol{\omega}_k$ (with $\mathbf{R}_{-1}^W = I_3$).

By the **Envelope Theorem** (Danskin's theorem), for *every* primitive pair $(A, B)$ (Capsule–Capsule, Sphere–Ellipsoid, Sphere–Round-Cone), the first-order variation of $\phi_{AB}$ equals the normal projection of the relative velocity of the two witness points $(\mathbf{c}_A, \mathbf{c}_B)$ rigidly moving with bones $(b_A, b_B)$:
$$\delta\phi_{AB} = \hat{\mathbf{n}}_W^\top (\delta\mathbf{c}_A - \delta\mathbf{c}_B)$$
Since $\delta\mathbf{c} = \delta\mathbf{t}_0 + \sum_{k \preceq b} (\mathbf{R}_{p(k)}^W \delta\boldsymbol{\omega}_k) \times (\mathbf{c} - \mathbf{p}_k)$, applying the scalar triple product $\hat{\mathbf{n}}_W \cdot (\boldsymbol{\omega} \times \mathbf{r}) = \boldsymbol{\omega} \cdot (\mathbf{r} \times \hat{\mathbf{n}}_W)$ yields the **exact analytical SDF gradient** for every joint $k$ (verified against central finite differences to $\le 2.6 \times 10^{-10}$ on both Capsule–Capsule and Moving-Ellipsoid pairs!):
$$\mathbf{g}_{AB, k} \equiv \frac{\partial \phi_{AB}}{\partial \delta\boldsymbol{\omega}_k} = (\mathbf{R}_{p(k)}^W)^\top \Big[\,\big((\mathbf{c}_A - \mathbf{p}_k) \times \hat{\mathbf{n}}_W\big)\,\mathbb{I}(k \preceq b_A) \;-\; \big((\mathbf{c}_B - \mathbf{p}_k) \times \hat{\mathbf{n}}_W\big)\,\mathbb{I}(k \preceq b_B)\,\Big]$$
$$\frac{\partial \phi_{AB}}{\partial \delta\mathbf{t}_0} = \mathbf{0} \quad (\text{exact internal invariance!})$$

**Exact Common-Ancestor Cancellation:** For any joint $k$ that is an ancestor of *both* $b_A$ and $b_B$ (e.g., `Hips` for `LeftHand` vs `Head`), $\mathbb{I}(k \preceq b_A) = \mathbb{I}(k \preceq b_B) = 1$, so $\mathbf{p}_k$ cancels and $(\mathbf{c}_A - \mathbf{c}_B) \times \hat{\mathbf{n}}_W = (\phi \hat{\mathbf{n}}_W) \times \hat{\mathbf{n}}_W \equiv \mathbf{0}$ identically!

Therefore, the **exact analytical barrier gradient** for the total penetration energy $E_{\text{pen}}(\mathbf{q}) = \frac{1}{h_t^2}\sum_{(p,q)\in\mathcal{C}_{\text{pairs}}} \beta_{pq}\,\Psi\!\big(m_{pq}(t) - \tilde{\phi}_{pq}(\mathbf{q});\,\delta_{pq}(t)\big)$ is:
$$\nabla_{\delta\mathbf{q}} E_{\text{pen}} = -\frac{1}{h_t^2}\sum_{(p,q)\in\mathcal{C}_{\text{pairs}}} \beta_{pq}\,\Psi'\!\big(u_{pq};\,\delta_{pq}\big)\,\mathbf{g}_{pq}$$
and its **exact positive-semidefinite Gauss-Newton Hessian approximation** (guaranteed PSD, zero negative-curvature instability!) is:
$$\mathbf{H}_{\text{pen}}^{\text{GN}} = \frac{1}{h_t^2}\sum_{(p,q)\in\mathcal{C}_{\text{pairs}}} \beta_{pq}\,\Psi''\!\big(u_{pq};\,\delta_{pq}\big)\,\mathbf{g}_{pq}\,\mathbf{g}_{pq}^\top$$

### 5.4 Complete Per-Frame Solver Objective (Gauss-Newton / Levenberg-Marquardt on $\mathfrak{so}(3)^J$)
At each frame $t$, starting from direct-FK pose $\mathbf{q}_t^{\text{fk}}$ (from `reachkit/retarget.py`) blended/warm-started with previous solved frame $\mathbf{q}_{t-1}^\star$, run 5–8 damped Gauss-Newton steps ($\approx 0.8\text{ ms/frame}$ in pure NumPy on CPU for 18 body joints $\Rightarrow 54$ DOFs!):
$$\min_{\delta\mathbf{q}} \; w_{\text{IM}}\,E_{\text{IM}}(\mathbf{q} \oplus \delta\mathbf{q}) + w_{\text{pen}}\,E_{\text{pen}}(\mathbf{q} \oplus \delta\mathbf{q}) + w_{\text{ord}}\,E_{\text{ord}}(\mathbf{q} \oplus \delta\mathbf{q}) + \frac{1}{2}\big\|\mathbf{q} \oplus \delta\mathbf{q} \ominus \mathbf{q}_t^{\text{fk}}\big\|_{\mathbf{W}_{\text{prior}}}^2 + \frac{w_{\text{vel}}}{2}\big\|\mathbf{q} \oplus \delta\mathbf{q} \ominus \mathbf{q}_{t-1}^\star\big\|_{\mathbf{W}_{\text{vel}}}^2$$
with:
- **Inverse-stiffness diagonal metric $\mathbf{W}_{\text{prior}}$ (prevents torso/head recoil!):** High stiffness on `Hips/Spine/Spine1/Spine2/Head` ($w_{\text{axial}} = 6.0\text{--}12.0$), moderate on `Left/RightShoulder` clavicles ($3.0$), low on `Left/RightArm`, `Left/RightForeArm` ($0.4\text{--}0.8$). Arms naturally route around the torso/head first; clavicles/spine only lean cooperatively when arm reach nears saturation!
- **Normal-Ordering Term $E_{\text{ord}}$ (adapted from SAIG Eq. 17):** For active near-body pairs where source has $\mathbf{n}_{j}^s \cdot (\mathbf{p}_i^s - \mathbf{a}_j^s) > 0$ (e.g., hand in *front* of chest/face), add a soft one-sided penalty $\Psi\big(-(\hat{\mathbf{n}}_j^t \cdot (\mathbf{p}_i^t - \mathbf{c}_j^t) - 0)\big)$ so a deeply penetrating hand is always expelled out the **same hemisphere** (front of face/chest), never popping backward through the skull!
- **Per-iteration trust-region clamping:** Clamp $\|\delta\boldsymbol{\omega}_k\|_2 \le 0.25\text{ rad}$ per GN iteration, update $\mathbf{R}_k^{\text{loc}} \leftarrow \exp([\delta\boldsymbol{\omega}_k]_\times)\mathbf{R}_k^{\text{loc}}$, clamp anatomical hinge limits (elbow/knee no hyper-extension), and post-smooth with REACH's hemisphere-aligned quaternion filter (`intent.py:610–621`) while preserving exact stance foot locks (`reachkit/contacts.py`).

### 5.5 Failure Modes & Exact Engineering Mitigations

| # | Failure Mode | Root Mechanism | Exact Mitigation in This Spec |
|---|---|---|---|
| 1 | **Over-repelling claps, cheek touches, praying, hands-on-hips** | Fixed clearance buffer (e.g. `0.118 m` palm guard) or fat spherical hand collider pushes hands apart before skin contact | Intent-adaptive margin $m_{pq}(t)$ drops to $2\text{ mm}$ when $g^s \le 0.015\,h_s$ + thin oriented ellipsoid hand collider + surface-offset target $d^{\star,t} = D^{\text{con},t}$ (zero conflict at $\tilde{\phi}=0$). |
| 2 | **Chibi arm stabbing face/skull on top-of-head touches** | Static anchor on oversized chibi crown is outside arm reach $\ell_{\max}$ (SAIG Fig. 7–8) | Pre-IK reachability projection onto $\partial\mathcal{C}_{\text{Head}} \cap \mathcal{B}(\mathbf{p}_{\text{sh}}, 0.985\ell_{\text{arm}})$ slides anchor cleanly to reachable temple/cheek before IK runs. |
| 3 | **Delaunay edge-flip popping (C0 jitter)** | Per-frame 3D Delaunay flips diagonals on 11-node body graphs, changing $1/|\mathcal{N}(i)|$ by 20% | Use $C^\infty$ smooth complete non-bone graph (55 pairs) with continuous inverse-distance + exponential proximity weights + velocity prior. |
| 4 | **Wrong-side expulsion / tunneling through head or chest** | Initial FlowHMR pose penetrates $>50\%$ past primitive center, reversing outward normal $\hat{\mathbf{n}}_W$ | Warm-start from $\mathbf{q}_{t-1}^\star$ + SAIG-style hemisphere ordering term $E_{\text{ord}}$ anchored to source normal polarity + exact Newton ellipsoid SDF (no center collapse!). |
| 5 | **Violent torso/head recoil when hand brushes face** | Equal collision gradients applied to head/spine and arm chains | Asymmetric $\mathbf{W}_{\text{prior}}$ stiffness ($10\times$ stiffer on Spine/Head than Arm/ForeArm) or KinRef-style gradient scaling ($\gamma_{\text{axial}} = 0.15$ on $\mathbf{J}_{\mathbf{c}_B}$). |
| 6 | **Rest-pose collision explosion (A-pose inner thighs / puffy sleeves)** | Fitted primitives slightly overlap at bind pose ($\phi(\text{rest}) < 0$) | Skeletal graph-distance exclusion ($d_{\text{skel}} \le 2$, keeping L/R contralateral pairs) + per-pair rest floor $\phi_{pq}^{\text{floor}} = \min(0, \phi_{pq}(\text{rest}) - 2\text{ mm})$. |
| 7 | **Anime hair / flared skirt bloating or ignored** | Single head sphere swallows shoulders; unweighted PCA skewed by dense eye/mouth mesh; bone-0 orphan verts bloat hips | Area-weighted ($A_v \cdot W_{v,b}$) quantiles + Weiszfeld core skull + residual multi-lobe clustering ($K \le 3$) + flared Round-Cone auto-detector ($r_{\text{bot}} > 1.22 r_{\text{top}}$) + orphan outlier rejection. |
| 8 | **Propagating monocular FlowHMR source penetrations** | Noisy video mocap has $g_{ij}^s(t) < 0$; naive proximity transfer copies penetration (MeshRet/SAIG limitation) | Clamp $\max(0, d_{ij}^s - D_{ij}^{\text{con},s})$ inside $d_{ij}^{\star,t}(t)$ so every source penetration becomes exact non-penetrating tangency. |

---

## 6. Primary Sources & Inspected Artifacts

1. **OmniRetarget (ICRA 2026):** Yang et al., *"OmniRetarget: Interaction-Preserving Data Generation for Humanoid Whole-Body Loco-Manipulation and Scene Interaction"*, `https://arxiv.org/html/2509.26633` (v3, Secs. III, V-B, VI-A–VI-D, Eqs. 1–15), `https://omniretarget.github.io/`, and official implementation in `https://github.com/amazon-far/holosoma` (`src/holosoma_retargeting/holosoma_retargeting/src/interaction_mesh_retargeter.py`, `src/utils.py`, `config_types/data_type.py`, `config_types/retargeter.py`, `config_types/robot.py`, `examples/robot_retarget.py`).
2. **MeshRet (NeurIPS 2024 Spotlight):** Ye et al., *"Skinned Motion Retargeting with Dense Geometric Interaction Perception"*, `https://arxiv.org/html/2410.20986` (v2, Secs. 3.1–3.4, 4.3, 5, App. B–E, Alg. 1, Eqs. 1–12), and official repo `https://github.com/abcyzj/MeshRet` (`utils/body_armatures.py`, `utils/lbs.py`, `utils/mesh.py`, `model/retnet.py`, `data_loaders/mret.py`, `run/motion2points.py`, `meshret_config.yaml`).
3. **KinRef (SIGGRAPH Asia / TOG 2026):** Hong et al., *"Skinned Motion Retargeting via Artifact-driven Kinematic Prior Refinement"*, `https://arxiv.org/html/2609.06517` (v1, Secs. 3.1–3.3, 4.2, App. A.1–A.3, Eqs. 14–26), and official repo `https://github.com/seokhyeonhong/kinematic-refinement` (`src/utils/geo_utils.py`, `src/kinref/geo_model.py`, `src/kinref/geo_loss.py`, `src/preprocess/preprocess_mesh.py`, `src/kinref/skel_pose_mesh_graph.py`, `config/geo_config.yaml`).
4. **SAIG (SIGGRAPH 2026):** Choi, Hong, Kim, Nam, Jeon, Noh, *"Skinned Motion Retargeting with Spatially Adaptive Interaction Guidance"*, `https://arxiv.org/html/2605.19355` (v1, Main Secs. 3.1–3.4, 4.1–4.2, 5, Eqs. 1–24; Supplementary Secs. 1.1–1.3, 2, 3.1–3.3, 4, Eqs. 25–28).
5. **REACH Local Codebase:**
   - `blender\export_canonical_npz.py`
   - `reachkit\intent.py`
   - `reachkit\retarget.py`
   - `reachkit\kinref_bridge.py`
   - `reachkit\kinematics.py`
   - `reachkit\skeleton.py`
   - `reachkit\cli.py`
