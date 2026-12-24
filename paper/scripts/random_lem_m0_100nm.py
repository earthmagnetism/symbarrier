"""Starting state for the 100 nm random search: the 150 nm sweep ground state (gs_random1.dat on to_150nm.pat), scaled
onto to_100nm.pat; relaxed afterwards in MERRILL with the tight protocol. Usage: random_lem_m0_100nm.py <paper/scripts>"""
import sys, numpy as np
sys.path.insert(0, sys.argv[1]); sys.path.insert(0, sys.argv[1] + "/../..")
from symbarrier.geometry import read_patran
from merrill_runner import P1Interpolator
c150, t150 = read_patran("to_150nm.pat"); a = np.loadtxt("gs_random1.dat")
c100, t100 = read_patran("to_100nm.pat")
print("pat150 range", c150.min(0), c150.max(0), "dat range", a[:, :3].min(0), a[:, :3].max(0))
s = a[:, :3].max() / c150.max()           # dat units / pat units
m = P1Interpolator(c150, t150)((c100 - c100.mean(0)) * 1.5 + c150.mean(0), a[:, 3:6])
m /= np.linalg.norm(m, axis=1, keepdims=True)
np.savetxt("cand_vortex111_100.dat", np.hstack([c100 * s, m]), fmt="%.10e")
print("scale", s)
