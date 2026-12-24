"""Relax random initial states (independent random direction per node, numpy seed = base + k) in MERRILL.
Same protocol as merrill_random_lem.py (FTolerance 1e-11, one restart). Usage: run_chunk.py merrill mesh.pat outdir k0 k1 base"""
import sys, subprocess, numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from symbarrier.geometry import read_patran
mbin, mesh, wd, k0, k1, base = sys.argv[1], sys.argv[2], Path(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6])
wd.mkdir(parents=True, exist_ok=True)
c, _ = read_patran(mesh)
(wd / Path(mesh).name).write_bytes(Path(mesh).read_bytes())
L = ["Set: MaxMeshNumber = 1", f"ReadMesh: mesh=1, filename={Path(mesh).name}", "Set: MaxEnergyEvaluations = 20000",
     "Material: Type=Magnetite, TempC=20", "ConjugateGradient", "Set: FTolerance = 1e-11"]
for k in range(k0, k1):
    m = np.random.default_rng(base + k).normal(size=(len(c), 3)); m /= np.linalg.norm(m, axis=1, keepdims=True)
    np.savetxt(wd / f"init{k:03d}.dat", np.hstack([c, m]), fmt="%.10e")
    L += [f"ReadMagnetization: filename=init{k:03d}.dat", "Minimize", "Set: MaxEnergyEvaluations = 3000", "Minimize",
          "Set: MaxEnergyEvaluations = 20000", f"WriteMagnetization: filename=rand{k:03d}"]
(wd / f"chunk{k0:03d}.mscr").write_text("\n".join(L + ["End"]) + "\n")
with open(wd / f"chunk{k0:03d}.log", "w") as f:
    subprocess.run([str(Path(mbin).resolve()), f"chunk{k0:03d}.mscr"], cwd=wd, stdout=f, stderr=subprocess.STDOUT, check=True)
