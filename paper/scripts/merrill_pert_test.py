"""Perturbation test: three smooth random perturbations of 8 deg rms of a relaxed state, relaxed with the tight
protocol; reports rms angle to the reference and energy change (kBT at 300 K) per trial.
usage: pert_test.py mesh ref.dat workdir"""
import json, os, re, shutil, subprocess, sys
import numpy as np
mesh, ref, wd = sys.argv[1], sys.argv[2], sys.argv[3]
EXE = __import__('os').environ.get('MERRILL', 'merrill'); KT = 1.380649e-23 * 300.0
os.makedirs(wd, exist_ok=True); mn = os.path.basename(mesh); shutil.copy(mesh, f"{wd}/{mn}")
a = np.loadtxt(ref); x = a[:, :3]; m = a[:, 3:6] / np.linalg.norm(a[:, 3:6], axis=1, keepdims=True)
np.savetxt(f"{wd}/ref.dat", np.hstack([x, m]), fmt="%.10e")
rng = np.random.default_rng(2026)
xc = x - x.mean(0); xc /= np.abs(xc).max()
F = np.hstack([np.ones((len(x), 1)), xc, xc[:, [0]] * xc[:, [1]], xc[:, [1]] * xc[:, [2]], xc[:, [0]] * xc[:, [2]], xc ** 2])
def rms(p, q): return float(np.degrees(np.sqrt(np.mean(np.arccos(np.clip((p * q).sum(1), -1, 1)) ** 2))))
for j in range(3):
    v = F @ rng.normal(size=(F.shape[1], 3)); v -= (v * m).sum(1, keepdims=True) * m
    s = 1e-3
    for _ in range(60):
        mp = m + s * v; mp /= np.linalg.norm(mp, axis=1, keepdims=True); s *= np.radians(8) / max(np.radians(rms(mp, m)), 1e-12)
    mp = m + s * v; mp /= np.linalg.norm(mp, axis=1, keepdims=True)
    np.savetxt(f"{wd}/p{j}.dat", np.hstack([x, mp]), fmt="%.10e")
head = ["Set: MaxMeshNumber = 1", f"ReadMesh: mesh=1, filename={mn}", "Set: MaxEnergyEvaluations = 20000",
        "Material: Type=Magnetite, TempC=20", "ConjugateGradient", "Set: FTolerance = 1e-11"]
body = sum([[f"ReadMagnetization: filename=p{j}.dat", "Minimize", "Set: MaxEnergyEvaluations = 3000", "Minimize", "Set: MaxEnergyEvaluations = 20000", f"WriteMagnetization: filename=q{j}"] for j in range(3)], [])
open(f"{wd}/r.mscr", "w").write("\n".join(head + body + ["End"]) + "\n")
with open(f"{wd}/r.log", "w") as lf:
    subprocess.run([EXE, "r.mscr"], cwd=wd, stdout=lf, stderr=subprocess.STDOUT, check=True)
e = head[:2] + ["Material: Type=Magnetite, TempC=20", "Set: PathN = 4", "ReadMagnetization: filename=ref.dat", "MagnetizationToPath: 1"]
for j in range(3): e += [f"ReadMagnetization: filename=q{j}.dat", f"MagnetizationToPath: {j + 2}"]
e += ["RenewPath", "PathStructureEnergies: filename=E.txt", "End"]
open(f"{wd}/e.mscr", "w").write("\n".join(e) + "\n")
with open(f"{wd}/e.log", "w") as lf:
    subprocess.run([EXE, "e.mscr"], cwd=wd, stdout=lf, stderr=subprocess.STDOUT, check=True)
E = np.loadtxt(f"{wd}/E.txt")[:, 1] / KT
res = {"ref": ref, "trials": []}
for j in range(3):
    q = np.loadtxt(f"{wd}/q{j}.dat")[:, 3:6]; q /= np.linalg.norm(q, axis=1, keepdims=True)
    res["trials"].append({"rms_to_ref_deg": round(rms(q, m), 3), "dE_kBT": round(float(E[j + 1] - E[0]), 4)})
res["pass"] = all(t["rms_to_ref_deg"] < 1.0 and abs(t["dE_kBT"]) < 0.05 for t in res["trials"])
json.dump(res, open(f"{wd}/pert.json", "w"), indent=1); print(json.dumps(res))
