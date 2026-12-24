#!/usr/bin/env python3
"""
FD check of the truncated-octahedron core-rotation hop at a chosen size (magnum.np, GNEB-FIRE solver).

Geometry: regular truncated octahedron |x|,|y|,|z| <= 2s, |x|+|y|+|z| <= 3s, s = TO_SIZE_NM/4
(square-face separation TO_SIZE_NM, default 100 nm), voxelised with cells of TO_CELL_NM (default 5 nm).
Material: MERRILL v2.2.1 'Type=Magnetite, TempC=20' constants including K2 (as prism_align_fd.py).
Outside cells: Ms = A = 0, all fields masked, m fixed to +z in every image.
Supplementary Table S1c: TO_SIZE_NM=100, TO_CELL_NM = 100/20, 100/24, 100/28, 100/32 (voxel volume = polyhedron volume).

Modes:
  relax  <outdir>                        : relax a [111] vortex seed -> m0.pt ; symmetry image I = R_[110](pi) m0, relax -> I.pt
  band   <outdir> <ax,ay,az> <label> [overrides] : covariant band m0 -> -m0   (Table S1c: 1,1,2 band112_ci3 tol_f=500 dt_max=1e-4 ci_gate=3e3)
  hop    <outdir> <start> <end.pt> <n_img> <label> [overrides] : geodesic-initialised NEB (Table S1c: m0 <outdir>/I.pt 19 hop70 tol_f=500)
Environment: TO_SIZE_NM, TO_CELL_NM, RC_NM (seed core radius, default 12), MAX_ITER (default 3000; 5000 for the band).
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
exec(open(Path(__file__).resolve().parent / "fd_defs.py").read())
from magnumnp import Mesh, State, DemagField, ExchangeField, MinimizerBB  # noqa: E402

torch.set_default_dtype(torch.float64)
import os
SIZE_NM = float(os.environ.get("TO_SIZE_NM", "100"))   # square-face separation
CELL_NM = float(os.environ.get("TO_CELL_NM", "5"))
_n = int(round(SIZE_NM / CELL_NM))
N, DX = (_n, _n, _n), (CELL_NM * 1e-9,) * 3
# MERRILL v2.2.1 'Type=Magnetite, TempC=20' constants (as prism_align_fd.py), with K2
MS, AEX, K1, K2 = 482476.91085597320, 1.3444090643665902e-11, -13039.710203218889, -3154.0197698514348


def make_mask():
    x = (torch.arange(N[0]) + 0.5) * DX[0] - 0.5 * N[0] * DX[0]
    X, Y, Z = torch.meshgrid(x, x, x, indexing="ij")
    s = SIZE_NM / 4 * 1e-9
    inside = (X.abs() <= 2 * s) & (Y.abs() <= 2 * s) & (Z.abs() <= 2 * s) & (X.abs() + Y.abs() + Z.abs() <= 3 * s + 1e-15)
    return inside.double()


MASK = make_mask()
M4 = MASK[..., None]
OUT = torch.tensor([0.0, 0.0, 1.0]) * (1 - M4)


class Masked:
    def __init__(self, term):
        self.t = term

    def h(self, state):
        return self.t.h(state) * M4

    def E(self, state):
        return self.t.E(state)


class MaskedK2:
    def __init__(self, K2, Ms):
        self.K2, self.Ms = float(K2), float(Ms)

    def h(self, state):
        m = state.m
        mx2, my2, mz2 = m[..., 0] ** 2, m[..., 1] ** 2, m[..., 2] ** 2
        pref = -2.0 * self.K2 / (MU0 * self.Ms)
        h = torch.stack([m[..., 0] * my2 * mz2, m[..., 1] * mz2 * mx2, m[..., 2] * mx2 * my2], dim=-1) * pref
        return h * M4

    def E(self, state):
        m = state.m
        dV = float(state.mesh.dx[0] * state.mesh.dx[1] * state.mesh.dx[2])
        return self.K2 * dV * torch.sum(MASK * m[..., 0] ** 2 * m[..., 1] ** 2 * m[..., 2] ** 2)


class MaskedCubic(ExactCubicAnisotropy):
    def h(self, state):
        return super().h(state) * M4

    def E(self, state):
        m = state.m
        dV = float(state.mesh.dx[0] * state.mesh.dx[1] * state.mesh.dx[2])
        return self.K1 * dV * torch.sum(MASK * (m[..., 0] ** 2 * m[..., 1] ** 2 + m[..., 1] ** 2 * m[..., 2] ** 2 + m[..., 2] ** 2 * m[..., 0] ** 2))


def fix(m):
    m = m * M4 + OUT
    return m / m.norm(dim=-1, keepdim=True)


def setup():
    mesh = Mesh(N, DX)
    st = State(mesh)
    st.material = {"Ms": MS * MASK[..., None], "A": AEX * MASK[..., None]}
    st.m = st.Constant([0.0, 0.0, 1.0])
    terms = [Masked(DemagField()), Masked(ExchangeField()), MaskedCubic(K1=K1, Ms=MS), MaskedK2(K2, MS)]
    return st, terms, MinimizerBB(terms)


def energy(st, terms, m):
    st.m = m
    return float(sum(t.E(st) for t in terms))


def relax(st, mn, m):
    st.m = fix(m)
    mn.minimize(st)
    return fix(st.m.clone())


def rms_in(a, b):
    d = torch.acos((a * b).sum(-1).clamp(-1, 1))[MASK > 0]
    return float(torch.rad2deg(torch.sqrt((d ** 2).mean())))


def rot_grid(m, R):
    perm = [int(np.nonzero(R[a])[0][0]) for a in range(3)]
    sgn = [int(R[a, perm[a]]) for a in range(3)]
    arr = m.permute(*perm, 3)
    for a in range(3):
        if sgn[a] < 0:
            arr = torch.flip(arr, dims=[a])
    return torch.einsum("ij,...j->...i", torch.tensor(R, dtype=torch.float64), arr)


def c2_110():
    # R_[110](pi): (x,y,z) -> (y,x,-z)
    return np.array([[0, 1, 0], [1, 0, 0], [0, 0, -1]], float)


def overrides(args):
    return {k: float(v) for k, v in (a.split("=") for a in args)}


def main():
    mode, out = sys.argv[1], Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    st, terms, mn = setup()
    if mode == "relax":
        seed = make_seed_vortex(N, DX, [1, 1, 1], st.m.device, st.m.dtype, Rc=float(os.environ.get("RC_NM", "12")) * 1e-9)
        m0 = relax(st, mn, seed)
        E0 = energy(st, terms, m0)
        mavg = (m0 * M4).sum((0, 1, 2)) / MASK.sum()
        I0 = fix(rot_grid(m0, c2_110()))
        I = relax(st, mn, I0)
        res = {"n_inside": int(MASK.sum()), "mean_m0": np.round(mavg.numpy(), 4).tolist(),
               "E_I_minus_E_m0_kBT": round((energy(st, terms, I) - E0) / KBT_300, 3),
               "I_vs_gm0_rms_deg": round(rms_in(I, I0), 3),
               "minus_m0_vs_C2_10m1_m0_rms_deg": round(rms_in(fix(-m0 * M4 + OUT * 0 + OUT), fix(rot_grid(m0, np.array([[0, 0, -1], [0, -1, 0], [-1, 0, 0]], float)))), 3)}
        torch.save(m0, out / "m0.pt")
        torch.save(I, out / "I.pt")
        (out / "relax.json").write_text(json.dumps(res, indent=1))
        print(json.dumps(res))
        return
    m0 = torch.load(out / "m0.pt")
    E0 = energy(st, terms, m0)
    if mode == "band":
        axis, label = [float(v) for v in sys.argv[3].split(",")], sys.argv[4]
        kw = overrides(sys.argv[5:])
        band = [fix(m) for m in build_so3_covariant_band(m0, fix(-m0 * M4 + OUT), DX, 19, axis)]
        band[-1] = fix(-m0 * M4 + OUT)
    else:
        a, b, nimg, label = sys.argv[3], sys.argv[4], int(sys.argv[5]), sys.argv[6]
        kw = overrides(sys.argv[7:])
        ma = m0 if a == "m0" else torch.load(a)
        mb = torch.load(b)
        band = [fix(m) for m in build_slerp_random_band(ma, mb, nimg, sigma=0.0, seed=0)]
    init_prof = [round((energy(st, terms, m) - E0) / KBT_300, 1) for m in band]
    r = run_gneb_fire(st, terms, band, label, max_iter=int(os.environ.get("MAX_ITER", "3000")), verbose=True, **kw)
    band = [fix(m) for m in band]
    r["profile_rel_m0_kBT"] = [round((energy(st, terms, m) - E0) / KBT_300, 2) for m in band]
    r["init_profile_rel_m0_kBT"] = init_prof
    r["solver_overrides"] = kw
    r["mean_m_inside"] = [np.round(((m * M4).sum((0, 1, 2)) / MASK.sum()).numpy(), 3).tolist() for m in band]
    torch.save(torch.stack(band), out / f"band_{label}.pt")
    (out / f"result_{label}.json").write_text(json.dumps(r, indent=1))
    print(json.dumps({k: r[k] for k in ["label", "conv", "iters", "barrier_kBT", "final_maxF"]}))
    print("profile:", r["profile_rel_m0_kBT"])


if __name__ == "__main__":
    main()
