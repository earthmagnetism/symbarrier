"""Repeats of single MERRILL bands whose end states carry 1e-6 random noise per component (default_rng(1), rows renormalised)."""
import json, os, shutil, subprocess, sys
from pathlib import Path
import numpy as np
mb = sys.argv[1]; rng = np.random.default_rng(1)
if len(sys.argv) > 2:
    d = Path("out/prism_align/mer10_K2/sym"); jobs = [("prism_97deg", d / "m0.dat", next(d.glob("rep6_relaxed.dat")), "in/prism_120x120x200.pat", 4)]
else:
    n = Path("out/NET100_tight"); jobs = [("core_rotation_0_7", n / "node0_r.dat", n / "node7_r.dat", "in/to_100nm.pat", 8), ("direct_0_1", n / "node0_r.dat", n / "node1_r.dat", "in/to_100nm.pat", 8)]
for name, a, b, mesh, k in jobs:
    for i in range(k):
        o = Path("out/repeats") / name / f"r{i}"; o.mkdir(parents=True, exist_ok=True); f = []
        for tag, s in (("start", a), ("end", b)):
            x = np.loadtxt(s); x[:, 3:] += 1e-6 * rng.standard_normal(x[:, 3:].shape); x[:, 3:] /= np.linalg.norm(x[:, 3:], axis=1, keepdims=True)
            p = o / f"{tag}.dat"; np.savetxt(p, x, fmt="%.10e"); f.append(str(p))
        shutil.copy(mesh, o)
        subprocess.run([sys.executable, "repo/paper/scripts/merrill_runner.py", mb, Path(mesh).name, f[0], str(o), "default", "-", "1000"],
                       env=dict(os.environ, END_DAT=f[1]), stdout=open(o / "out.txt", "w"), stderr=subprocess.STDOUT)
        s = json.load(open(o / "summary.json")); print(name, i, s["barrier_kBT"], s["saddle_image"], flush=True)
