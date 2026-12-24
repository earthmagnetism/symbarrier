"""Energies, distinct LEMs (5 deg rms) and full-O_h orbit membership for run_chunk.py output. Usage: analyze.py merrill wd n"""
import itertools, json, subprocess, sys, numpy as np
from pathlib import Path
P = Path(__file__).resolve().parent; sys.path.insert(0, str(P))
from merrill_diag import read_tec, ang_deg, tet_geometry, node_weights
from merrill_runner import P1Interpolator
KBT = 1.380649e-23 * 300.0
mbin, wd, n = str(Path(sys.argv[1]).resolve()), Path(sys.argv[2]), int(sys.argv[3])
mesh = next(wd.glob("*.pat")).name
el = ["Set: MaxMeshNumber = 1", f"ReadMesh: mesh=1, filename={mesh}", "Material: Type=Magnetite, TempC=20",
      f"Set: PathN = {n + 1}", "ReadMagnetization: filename=m0.dat", "MagnetizationToPath: 1"]
for k in range(n):
    el += [f"ReadMagnetization: filename=rand{k:03d}.dat", f"MagnetizationToPath: {k + 2}"]
(wd / "E.mscr").write_text("\n".join(el + ["RenewPath", "PathStructureEnergies: filename=E.txt", "End"]) + "\n")
subprocess.run([mbin, "E.mscr"], cwd=wd, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT, check=True)
e = np.array([float(l.split()[-1]) for l in open(wd / "E.txt") if l.strip()]); erel = (e - e[0]) / KBT
c, t, _ = read_tec(wd / "rand000_mult.tec"); vol, _ = tet_geometry(c, t); w = node_weights(c, t, vol)
d = lambda x, y: float(np.sqrt(np.sum(w * ang_deg(x, y) ** 2)))
L = lambda f: (lambda a: a[:, 3:6] / np.linalg.norm(a[:, 3:6], axis=1, keepdims=True))(np.loadtxt(f))
mean = lambda m: (vol[:, None] * m[t].mean(1)).sum(0) / vol.sum()
m0 = L(wd / "m0.dat"); Pi = P1Interpolator(c, t); cen = c.mean(0)
orbit, proper = [], []
for perm in itertools.permutations(range(3)):
    for sg in itertools.product([1, -1], repeat=3):
        R = np.zeros((3, 3))
        for i, j in enumerate(perm): R[i, j] = sg[i]
        det = np.linalg.det(R); mr = det * (R @ Pi((c - cen) @ R + cen, m0).T).T
        mr /= np.linalg.norm(mr, axis=1, keepdims=True)
        if all(d(mr, o) > 5 for o in orbit): orbit.append(mr); proper.append(bool(det > 0))
distinct = []
for k in range(n):
    m = L(wd / f"rand{k:03d}.dat")
    j = next((i for i, s in enumerate(distinct) if d(m, s["m"]) < 5.0), None)
    if j is None:
        dd = [d(m, o) for o in orbit]; oi = int(np.argmin(dd)); mv = mean(m)
        distinct.append({"m": m, "first_seed": k, "count": 1, "E_rel_m0_kBT": round(float(erel[k + 1]), 2),
                         "rms_to_orbit_deg": round(dd[oi], 2), "orbit_index": oi if dd[oi] < 5 else None,
                         "mean_m": round(float(np.linalg.norm(mv)), 3), "mean_m_dir": np.round(mv / np.linalg.norm(mv), 3).tolist()})
    else:
        distinct[j]["count"] += 1
hit = {s["orbit_index"] for s in distinct if s["orbit_index"] is not None}
out = [s for s in distinct if s["orbit_index"] is None]
res = {"mesh": mesh, "n_seeds": n, "init": "independent random direction per node (numpy seed base+k)",
       "orbit_size_full": len(orbit), "orbit_size_proper": int(sum(proper)), "n_distinct_LEMs": len(distinct),
       "orbit_states_found": len(hit), "orbit_states_missed": len(orbit) - len(hit),
       "found_only_via_improper": sum(1 for i in hit if not proper[i]), "n_outside_orbit": len(out),
       "min_E_rel_m0_kBT": round(float(erel[1:].min()), 2),
       "seeds_ending_in_orbit": sum(s["count"] for s in distinct if s["orbit_index"] is not None),
       "distinct": [{k: v for k, v in s.items() if k != "m"} for s in sorted(distinct, key=lambda s: s["E_rel_m0_kBT"])]}
(wd / "random_lem.json").write_text(json.dumps(res, indent=1))
print(json.dumps({k: v for k, v in res.items() if k != "distinct"}, indent=1))
for s in res["distinct"]: print({k: v for k, v in s.items()})
