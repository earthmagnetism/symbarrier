"""Re-evaluate the stored V092/V117 MERRILL bands image by image with the MERRILL build of paper/merrill_patches and
write the energies into the stored results (hop and default summaries, natural.json, net/network.json, node energies,
rate matrices, regen networks, regen/summary.json). Needs the full run tree (SYMBARRIER_RUNS) and MERRILL.
usage: python reeval_bands.py            (evaluate, then update paper/results)"""
import glob, json, os, shutil, subprocess, tempfile
from multiprocessing import Pool
import numpy as np
from _paths import MERRILL, PAPER, RUNS
from symbarrier.geometry import read_tecplot

KT = 1.380649e-23 * 300.0
F0 = 1e9
RES = PAPER / "results"
OUT = RES / "checks/boundary_operator_reeval_V092_V117_patched.jsonl"
MESH = {"V092/run": "regen/V092/V092_mesh.pat", "V092/run_rot1": "regen/V092_rot1/V092_rot1.pat",
        "V092/run_rot2": "regen/V092_rot2/V092_rot2.pat", "V117/run": "regen/V117/V117_mesh.pat",
        "V117/run_rot1": "regen/V117_rot1/V117_rot1.pat"}
RUNS_ = [("V092", "run", "V092"), ("V092", "run_rot1", "V092_rot1"), ("V092", "run_rot2", "V092_rot2"),
         ("V117", "run", "V117"), ("V117", "run_rot1", "V117_rot1")]
HOPS = {"0-1": "net/hop_0_1", "0-2": "net/hop_0_2", "0-3": "net/hop_0_3", "2-3": "net/hop_2_3"}
T = {0: 1, 1: 0, 2: 3, 3: 2}
r2 = lambda x: round(float(x), 2)


def evaluate(tec):
    rel = os.path.relpath(tec, f"{RUNS}/natural")
    key = "/".join(rel.split("/")[:2]); mesh = f"{RUNS}/{MESH[key]}"
    c, _, path = read_tecplot(tec)
    mats = [l.strip() for l in open(os.path.join(os.path.dirname(tec), "run.mscr"))
            if l.strip().lower().startswith(("material", "set: k", "set: ms", "set: aex", "set: exchange"))]
    wd = tempfile.mkdtemp(); shutil.copy(mesh, os.path.join(wd, "m.pat"))
    lines = ["Set: MaxMeshNumber = 1", "ReadMesh: mesh=1, filename=m.pat"] + mats + [f"Set: PathN = {len(path)}"]
    for k in range(len(path)):
        np.savetxt(os.path.join(wd, f"i{k}.dat"), np.hstack([c, path[k]]), fmt="%.10e")
        lines += [f"ReadMagnetization: filename=i{k}.dat", f"MagnetizationToPath: {k + 1}"]
    lines += ["RenewPath", "PathStructureEnergies: filename=E.txt", "End"]
    open(os.path.join(wd, "e.mscr"), "w").write("\n".join(lines) + "\n")
    subprocess.run([MERRILL, "e.mscr"], cwd=wd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
    E = np.loadtxt(os.path.join(wd, "E.txt"))[:, 1] / KT
    shutil.rmtree(wd)
    return {"band": rel.replace("/finalpath.tec", ""), "mesh": MESH[key], "material_lines": mats, "E_abs_kT": E.tolist(),
            "max_rel": float(E.max() - E[0])}


def minimax(edges, s, t):
    import heapq
    best = {s: -1e300}; pq = [(-1e300, s)]
    while pq:
        c, u = heapq.heappop(pq)
        if u == t:
            return c
        for a, b, w in edges:
            for x, y in ((a, b), (b, a)):
                if x == u and max(c, w) < best.get(y, 1e300):
                    best[y] = max(c, w); heapq.heappush(pq, (best[y], y))


def network(sad, En):
    edges = []
    for k, w in sad.items():
        a, b = map(int, k.split("-")); edges.append((a, b, w))
        if {T[a], T[b]} != {a, b}:
            edges.append((T[a], T[b], w))
    esc = {str(f): r2(min(w - En[u] for a, b, w in edges for u in (a, b) if u in nodes)) for f, nodes in ((0, (0, 1)), (1, (2, 3)))}
    K = np.zeros((4, 4))
    for a, b, w in edges:
        K[a, b] = F0 * np.exp(-(w - En[a])); K[b, a] = F0 * np.exp(-(w - En[b]))
    return r2(minimax(edges, 0, 1)), esc, K


def ratecsv(K):
    return "\n".join(",".join(f"{x:.6e}" for x in row) for row in K) + "\n"


def apply(B):
    regen_sum = json.load(open(RES / "regen/summary.json"))
    for g, rd, name in RUNS_:
        base = RES / "natural" / g / rd
        e0 = B[f"{g}/{rd}/default"][0]
        fam = B[f"{g}/{rd}/net/hop_2_3"][0] - e0
        En = {0: 0.0, 1: 0.0, 2: fam, 3: fam}
        sad = {k: B[f"{g}/{rd}/{h}"].max() - e0 for k, h in HOPS.items()}
        sb = B[f"{g}/{rd}/default"]
        for h in list(HOPS.values()) + ["default"]:
            p = base / h / "summary.json"; s = json.load(open(p)); E = B[f"{g}/{rd}/{h}"]
            s.update(barrier_kBT=r2(E.max() - E[0]), saddle_image=int(E.argmax()) + 1, profile_kBT=[round(float(x), 1) for x in E - E[0]])
            p.write_text(json.dumps(s, indent=1))
        mm, esc, K = network(sad, En)
        for p in (base / "natural.json", base / "net/network.json"):
            d = json.load(open(p)); net = d.get("network", d)
            if "distinct_LEMs_mod_T" in d:
                d["distinct_LEMs_mod_T"][1]["E_kBT"] = r2(fam)
            net["family_energy_kBT"]["1"] = r2(fam)
            for k, w in sad.items():
                a, b = map(int, k.split("-"))
                net["hops"][k].update(saddle_E_kBT=r2(w), barrier_from_a=r2(w - En[a]), barrier_from_b=r2(w - En[b]))
            net["minimax_m0_to_minus_m0_kBT"] = mm
            if "escape_barrier_by_family_kBT" in net:
                net["escape_barrier_by_family_kBT"] = esc
            if "single_band_default" in d:
                d["single_band_default"].update(barrier_kBT=r2(sb.max() - sb[0]), profile_kBT=[round(float(x), 1) for x in sb - sb[0]])
            p.write_text(json.dumps(d, indent=1))
        (base / "net/rate_matrix_per_s.csv").write_text(ratecsv(K))
        (base / "net/node_energy_kBT.csv").write_text("node,family,E_kBT\n" + "".join(f"{n},{n // 2},{En[n]:.4f}\n" for n in range(4)))
        rs = dict(sad); rs["0-1"] = min(sad["0-1"], sb.max() - e0)
        mm, esc, K = network(rs, En)
        p = RES / "regen" / name / "out/network.json"; d = json.load(open(p))
        d["family_energy_kT"]["1"] = r2(fam)
        for k, w in rs.items():
            d["hops"][k]["saddle_E_kT"] = r2(w)
        d["minimax_m0_to_minus_m0_kT"] = mm; d["escape_barrier_by_family_kT"] = esc
        p.write_text(json.dumps(d, indent=1)); (p.parent / "rate_matrix_per_s.csv").write_text(ratecsv(K))
        for row in regen_sum:
            if row["run"] == name:
                row["family_energy_kT"]["1"] = r2(fam); row["reversal_kT"] = mm; row["escape_kT"] = esc
    (RES / "regen/summary.json").write_text(json.dumps(regen_sum, indent=1))


if __name__ == "__main__":
    tecs = sorted(glob.glob(f"{RUNS}/natural/V092/**/finalpath.tec", recursive=True) + glob.glob(f"{RUNS}/natural/V117/**/finalpath.tec", recursive=True))
    with Pool(2) as p:
        rows = p.map(evaluate, tecs)
    OUT.write_text("".join(json.dumps(r) + "\n" for r in rows))
    apply({r["band"]: np.array(r["E_abs_kT"]) for r in rows})
