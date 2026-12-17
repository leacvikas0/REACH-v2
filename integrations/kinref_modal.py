"""Parameterized Modal CPU runner for upstream KinRef `C_GEO` refinement.

Upstream project:
  KinRef / Kinematic Refinement (https://github.com/seokhyeonhong/kinematic-refinement)
  Uses Facebook AI Research's `fairmotion` (https://github.com/facebookresearch/fairmotion).

Input bundle NPZ schema (produced by `reach kinref-pack`):
  - `names`: (J,) str body bone names (topological order)
  - `parents`: (J,) int32 parent indices (`-1` for root)
  - `normalized_rest`: (J, 4, 4) float32/float64 bind pose in fairmotion +Y-up centimeters
  - `normalized_global`: (T, J, 4, 4) float32/float64 per-frame global joint transforms
  - `vp`: (V, 3) float32 bind mesh vertex positions
  - `vn`: (V, 3) float32 bind mesh vertex normals
  - `weights`: (V, J) float32 skinning weights
  - `part`: (V,) int32 semantic body-part ID per vertex
  - `fps`: scalar float32 (optional; defaults to `30.0` or `--fps` override)

Output NPZ schema (consumed directly by `reach kinref-unpack`):
  - `geo_fk`, `geo_r`, `geo_qR`: refined geometry-branch FK matrices, root velocities, and local rotations
  - `kin_fk`, `kin_r`, `kin_qR`: kinematics-only branch outputs for comparison
  - `source_fk`, `frames`, `fps`

Critical upstream notes preserved here:
  1. Call `skel.root_joint.set_xform_global_recursive(rest[0].copy())` before `motion_2_states`
     or non-zero root offsets drift from the mesh bind pose.
  2. NEVER wrap `model(source, target, ...)` in `torch.no_grad()`: `use_jacobian=True` requires
     autograd to compute the posed-vertex-to-latent Jacobian.

Usage (single bundle or directory batch):
  REACH_KINREF_VOLUME=my-kinref-vol modal run integrations/kinref_modal.py \
    --bundle runs/body_bundle.npz --output runs/kinref_geo.npz
"""
from __future__ import annotations

import os
from pathlib import Path

import modal

VOLUME_NAME = os.environ.get("REACH_KINREF_VOLUME", "kinref-volume")
app = modal.App("reach-kinref-cgeo")
vol = modal.Volume.from_name(VOLUME_NAME)

image = (
    modal.Image.debian_slim(python_version="3.10")
    .apt_install("tar", "gzip", "libgl1", "libglib2.0-0", "libglu1-mesa")
)


@app.function(image=image, volumes={"/work": vol}, cpu=4.0, memory=8192, timeout=600)
def infer_bundles_remote(bundles_bytes: dict[str, bytes], fps_override: float = 0.0) -> dict[str, bytes]:
    """Run upstream KinRef `C_GEO` (`use_static=True, use_jacobian=True`) on T-agnostic body bundles."""
    import subprocess
    import tempfile
    from pathlib import Path as _Path

    work = _Path("/work/kinref")
    if not _Path("/opt/kinref-env/bin/python").exists():
        subprocess.run(["tar", "-C", "/", "-xzf", str(work / "runtime_env.tar.gz")], check=True)

    tmp_in = _Path(tempfile.mkdtemp(prefix="kr_in_"))
    tmp_out = _Path(tempfile.mkdtemp(prefix="kr_out_"))
    for name, raw in bundles_bytes.items():
        (tmp_in / f"{name}.npz").write_bytes(raw)

    worker_py = tmp_in / "_worker.py"
    worker_py.write_text(
        r'''
import sys, time
from pathlib import Path
import numpy as np
import torch

REPO = Path('/work/kinref/repo')
sys.path.insert(0, str(REPO / 'src'))

from kinref.geo_save_bvh import prepare_model_test
from kinref.geo_dataset import PairedGraph_collate_fn, npz_2_data, npz_2_mesh_data
from kinref.kin_model import parse_hatD, FK
from kinref.skel_pose_mesh_graph import SkelPoseMeshGraph
from fairmotion.core.motion import Joint, Skeleton, Motion
from conversions.motion_to_graph import motion_2_states
from utils import tensor_utils

torch.set_num_threads(4)
torch.manual_seed(0)
tensor_utils.set_device('cpu')

model, cfg, ms = prepare_model_test('geo', 'cpu')
for p in model.parameters():
    p.requires_grad_(False)
model.use_static = True
model.use_jacobian = True

in_dir, out_dir = Path(sys.argv[1]), Path(sys.argv[2])
fps_override = float(sys.argv[3]) if len(sys.argv) > 3 else 0.0

for bundle_path in sorted(in_dir.glob("*.npz")):
    t0 = time.time()
    name = bundle_path.stem
    with np.load(bundle_path) as b:
        names = [str(x) for x in b['names'].tolist()]
        parents = b['parents'].copy()
        rest = b['normalized_rest'].astype(np.float64)
        poses = b['normalized_global'].astype(np.float64)
        vp = b['vp'].astype('float32')
        vn = b['vn'].astype('float32')
        skin_w = b['weights'].astype('float32')
        vidx_part = b['part'].astype('int32')
        fps = fps_override if fps_override > 0.0 else (float(np.asarray(b['fps']).reshape(-1)[0]) if 'fps' in b else 30.0)
    T = len(poses)

    skel = Skeleton(name='TargetRig', v_up=np.array([0., 1., 0.]), v_face=np.array([0., 0., 1.]))
    for bi, jname in enumerate(names):
        p = int(parents[bi])
        off = np.eye(4)
        off[:3, 3] = rest[bi, :3, 3] - (rest[p, :3, 3] if p >= 0 else 0.0)
        skel.add_joint(Joint(name=jname, xform_from_parent_joint=off), skel.joints[p] if p >= 0 else None)
    skel.root_joint.set_xform_global_recursive(rest[0].copy())

    motion = Motion(skel=skel, fps=fps)
    for fi in range(T):
        loc = np.broadcast_to(np.eye(4), (len(names), 4, 4)).copy()
        for bi, p in enumerate(parents):
            if p < 0:
                loc[bi, :3, :3] = poses[fi, bi, :3, :3]
                loc[bi, :3, 3] = poses[fi, bi, :3, 3] - rest[bi, :3, 3]
            else:
                loc[bi, :3, :3] = np.linalg.inv(poses[fi, p, :3, :3]) @ poses[fi, bi, :3, :3]
        motion.add_one_frame(loc)

    (lo, go, qb, edges), (q, p_arr, r_arr, pv, qv, pprev, c) = motion_2_states(motion, exclude_wov=False)
    sd, pdl = npz_2_data(lo=lo, go=go, qb=qb, edges=edges, q=q, p=p_arr, qv=qv, pv=pv, pprev=pprev, c=c, r=r_arr)
    md = npz_2_mesh_data(
        vp=vp,
        vn=vn,
        skin_w=skin_w,
        bind_xform_inv=np.linalg.inv(rest).astype('float32'),
        vidx_part=vidx_part,
        face=np.empty((0, 3), np.int32),
        name=name,
    )

    res = {k: [] for k in ('kin_qR', 'geo_qR', 'kin_r', 'geo_r', 'kin_fk', 'geo_fk', 'source_fk')}
    chunk = 20
    for start in range(0, T, chunk):
        end = min(start + chunk, T)
        n = end - start
        pairs = [(SkelPoseMeshGraph(sd, pdl[f], md), SkelPoseMeshGraph(sd, pdl[f], md)) for f in range(start, end)]
        source, target = PairedGraph_collate_fn(pairs, device='cpu')
        with torch.no_grad():
            _, kin = model.kin_model(source, target)
        # Keep autograd active: use_jacobian=True differentiates posed vertices wrt latent
        _, _, geo = model(source, target, ms, cfg['representation']['out'], n)
        for lbl, hat in (('kin', kin), ('geo', geo)):
            out = parse_hatD(hat, target.mask, cfg['representation']['out'], ms)
            qR = tensor_utils.tensor_q2qR(out['q'])
            fk = FK(target.lo, qR, out['r'], target.mask, target.skel_depth, target.parent_index)
            res[lbl + '_qR'].append(qR.detach().cpu().numpy())
            res[lbl + '_r'].append(out['r'].detach().cpu().numpy())
            res[lbl + '_fk'].append(fk.detach().cpu().numpy())
        ref = FK(target.lo, tensor_utils.tensor_q2qR(target.q), target.r_nopad, target.mask, target.skel_depth, target.parent_index)
        res['source_fk'].append(ref.detach().cpu().numpy())
        del geo, kin, source, target

    out_dict = {k: np.concatenate(v, axis=0) for k, v in res.items()}
    out_dict['frames'] = np.arange(T, dtype=np.int64)
    out_dict['fps'] = np.float32(fps)
    np.savez_compressed(out_dir / f"{name}_kinref_geo.npz", **out_dict)
    print(f"KINREF_DONE {name}: T={T} in {time.time() - t0:.2f}s", flush=True)
''',
        encoding="utf-8",
    )
    subprocess.run(["/opt/kinref-env/bin/python", str(worker_py), str(tmp_in), str(tmp_out), str(fps_override)], check=True)
    return {p.stem.removesuffix("_kinref_geo"): p.read_bytes() for p in sorted(tmp_out.glob("*_kinref_geo.npz"))}


@app.local_entrypoint()
def main(
    bundle: str = "",
    output: str = "",
    bundles_dir: str = "",
    out_dir: str = "",
    fps: float = 0.0,
) -> None:
    if bundle:
        src = Path(bundle)
        if not output:
            raise ValueError("Provide --output <path.npz> alongside --bundle")
        res = infer_bundles_remote.remote({src.stem: src.read_bytes()}, fps_override=fps)
        dst = Path(output)
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(res[src.stem])
        print(f"Saved KinRef C_GEO output -> {dst}")
        return

    if bundles_dir:
        bd = Path(bundles_dir)
        od = Path(out_dir or bd / "kinref_out")
        od.mkdir(parents=True, exist_ok=True)
        payload = {p.stem.replace("_body_bundle", ""): p.read_bytes() for p in sorted(bd.glob("*.npz"))}
        if not payload:
            raise FileNotFoundError(f"No .npz bundles found in {bd}")
        outputs = infer_bundles_remote.remote(payload, fps_override=fps)
        for name, raw in outputs.items():
            dst = od / f"{name}_kinref_geo.npz"
            dst.write_bytes(raw)
            print(f"Saved KinRef C_GEO output -> {dst}")
        return

    raise ValueError("Provide either (--bundle + --output) or (--bundles-dir + --out-dir)")
