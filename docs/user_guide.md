# symbarrier user guide

This guide describes the inputs, outputs, options and expected behaviour of `symbarrier`, followed by tutorials for
typical uses. Installation and a quick start are in the top-level `README.md`; the scripts that reproduce the paper are
described in `paper/README.md`.

## 1. Concepts

- **Sample points.** The positions at which the magnetisation is stored: the nodes of a tetrahedral mesh (MERRILL
  backend) or the active cells of a regular grid (magnum.np backend).
- **State.** An array of unit vectors of shape (n, 3), one per sample point, in the backend's sample order.
- **Seed / family.** A relaxed state supplied by the user (or recovered by the adaptive loop). All states related to a
  seed by the symmetry group form one family; the first seed is the reference state m0.
- **Group.** The elements of the cubic group O_h that map the sample points onto themselves (detected automatically),
  combined with time reversal T (m → −m).
- **Node.** One state of the network: an element of the orbit of a family.
- **Edge class.** An orbit of the group on pairs of nodes. One minimum-energy path is computed per class; its energy
  profile applies to every pair in the class.
- **Path maximum.** The highest image energy of a computed band. Each class keeps the lowest path maximum over all
  bands computed for it.
- **Reversal and escape.** The reversal value is the minimax barrier from m0 to −m0 over the network; the escape value
  of a family is the lowest barrier over the edges that leave it.

Energies are reported in units of kT with T = 300 K unless `temperature_K` is changed.

## 2. Inputs

### 2.1 MERRILL backend (finite elements)

| Input | Format |
|---|---|
| MERRILL executable | path to a MERRILL 2.2.1 binary (key=value script syntax). See `paper/merrill_patches/` for the build used in the paper. |
| Mesh | PATRAN neutral file (`.pat`), coordinates in micrometres, as read by MERRILL. The cubic crystal axes are the mesh x, y and z axes; rotate the mesh for another orientation (`paper/scripts/rotate_pat.py`). |
| Seed states | text files with one line per mesh node, `x y z mx my mz`, in MERRILL's node order (the format written by MERRILL's `WriteMagnetization`). Only the last three columns are used; they are normalised. |
| Material | a MERRILL material line, default `Type=Magnetite, TempC=20`; further MERRILL lines through `--extra`. |

### 2.2 magnum.np backend (finite differences)

| Input | Format |
|---|---|
| Grid | number of cells `Nx,Ny,Nz` and cell size in nm (cubic cells). |
| Mask | optional `.npy` boolean array of shape (Nx, Ny, Nz); cells outside the mask carry no magnetisation. |
| Seed states | `.npy` arrays of shape (Nx, Ny, Nz, 3); values outside the mask are ignored. |
| Material | preset `fd` (Ms = 480 kA/m, A = 13.3 pJ/m, K1 = −13.3 kJ/m³) or `merrill20C` (MERRILL's magnetite constants at 20 °C including K2); in Python any dictionary with `Ms`, `A`, `K1`, `K2` in SI units. |

### 2.3 Seeds

Seeds should be relaxed states. They are relaxed again before the network is built (`relax_nodes=True`); a seed that
moves onto the orbit of an earlier seed is merged with it. Supply several seeds when several kinds of state are
expected (for example single-vortex states along different axes); the adaptive loop (`--explore`) can recover further
states from the computed bands.

## 3. Command line

```
symbarrier-network merrill MERRILL_BIN MESH WORKDIR SEED [SEED ...] [options]
symbarrier-network grid NX,NY,NZ DX_NM WORKDIR SEED [SEED ...] [options]
```

| Option | Backend | Default | Meaning |
|---|---|---|---|
| `--K N` | both | 4 | each node is joined to its N nearest nodes in the short-edge graph |
| `--K-cross N` | both | 2 | each node is also joined to its N nearest nodes of every other family |
| `--proper-only` | both | off | restrict the group to proper rotations (omits handedness-changing elements) |
| `--explore` | both | off | adaptive loop: relax interior band minima, add new families, repeat until none is new |
| `--max-evals N` | merrill | 1000 | MERRILL path evaluations per band |
| `--material LINE` | merrill | `Type=Magnetite, TempC=20` | MERRILL material line |
| `--extra LINE` | merrill | none | extra MERRILL script line, repeatable (e.g. `--extra "Set: K2 = 0"`) |
| `--mask FILE` | grid | none | boolean mask `.npy` |
| `--material NAME` | grid | `fd` | material preset, `fd` or `merrill20C` |

The command prints a JSON summary (group size, nodes, classes, reversal and escape values, timing) and writes the
files of Section 5.

## 4. Python interface

```python
import numpy as np
from symbarrier.backends import MerrillBackend, MagnumNPBackend
from symbarrier.workflow import run_network, explore

be = MerrillBackend("/path/to/merrill", "grain.pat", "work")     # or MagnumNPBackend((24, 24, 40), (5e-9,) * 3)
m0 = np.loadtxt("m0.dat")[:, 3:6]
m0 /= np.linalg.norm(m0, axis=1, keepdims=True)
res = run_network(be, [m0], outdir="work/out")                   # one pass
res = explore(be, [m0], outdir="work/out")                       # adaptive loop
```

Main keyword arguments of `run_network` (also accepted by `explore`):

| Argument | Default | Meaning |
|---|---|---|
| `K`, `K_cross`, `proper_only` | 4, 2, False | as on the command line |
| `n_images` | 19 | images per band |
| `split_kT` | 2.0 | an interior image is a band minimum if it lies this far (kT) below both neighbours and below the maxima on both sides |
| `tol_deg` | 5.0 | two states are the same node if their volume-weighted rms angle is below this value |
| `f0` | 1e9 | attempt frequency (s⁻¹) of the rate matrix |
| `cache` | None | list of earlier paths `{"start", "end", "saddle_abs_kT"}`; a class whose orbit contains a cached pair is not recomputed |
| `cache_only` | False | assemble the network from cached paths only (no new bands) |
| `relax_nodes` | True | relax the seeds before building the network |

`explore` also takes `max_rounds` (default 5). The relaxation protocol of the MERRILL backend (tight stopping
tolerance and one restart) is set in `symbarrier/merrill.py`.

A new solver can be added by implementing the four operations of `symbarrier/backends/base.py`: `energy(fields)`,
`relax(fields)`, `neb(a, b, n_images)` returning the image energies and fields, together with the sample points
(`coords`), volume weights (`weights`) and an interpolator for the group action.

## 5. Outputs

In `WORKDIR` (command line) or `outdir` (Python):

| File | Content |
|---|---|
| `network.json` | group size with and without T; nodes per family and family energies (kT above m0); the short-edge graph and the network edges; the number of classes and of new paths; `minimax_m0_to_minus_m0_kT`; `escape_barrier_by_family_kT`; `hops`: one entry per class with the path maximum (`saddle_E_kT`), the barriers from both ends, the energy profile, the largest rms angle between neighbouring images, the interior minima and the solver's stop reason and evaluation count (or `reused` for cached classes); timing |
| `rate_matrix_per_s.csv` | Arrhenius rates k_ab = f0 exp[−(E_s − E_a)/kT] between all nodes; detailed balance holds by construction |
| `round1/`, `round2/`, … | with `--explore`: `network.json` and `rate_matrix_per_s.csv` of each round, `path_cache.npz` (all paths so far), and `new_families.npy` with `new_family_energy_kT.json` when a family is added |
| `explore.json` | with `--explore`: one record per round (families, nodes, classes, new paths, band minima relaxed, new families, reversal and escape values, timing) |
| `families.npy`, `path_cache.npz` | with `--explore`: the final set of families and all computed paths, ready for reuse (Section 7.5) |

The solver working directory (MERRILL backend) keeps every script, log, relaxed state and band, so each reported value
can be traced to the path that produced it.

## 6. Expected behaviour

- **Group detection.** An element is accepted if it maps every sample point onto a sample point within 10⁻³ of the
  shortest mesh edge (or cell size). Symmetric meshes give the full group (48 elements of O_h for a truncated
  octahedron or cube); a grain without point symmetry gives the identity only, and the reduction comes from time
  reversal and from reusing paths in the adaptive loop.
- **Unstructured meshes.** On a Delaunay mesh the group action interpolates the field, and symmetry copies of a state
  can differ slightly in energy (a few kT on coarse meshes). The network uses one representative per class; refine the
  mesh if this residual matters for the barrier of interest.
- **Path maxima.** Reported barriers are discrete path maxima of the computed bands. A band that MERRILL reports as
  failed or stagnated still gives a valid path maximum; a band with large gaps between images (the rms angle is stored)
  is less reliable. Adding bands or families can only lower the reported values, except when a new state lies below m0.
- **Adaptive loop.** Each round computes only the classes that involve new families; earlier classes are taken from
  the cache. The loop stops when no relaxed band minimum is new (outside 5° of every node) or after `max_rounds`.
- **Relaxation.** States are relaxed with a tight stopping tolerance and one restart. For states that will be reported,
  relax a few small random perturbations as well: a minimum returns to itself.

## 7. Tutorials

### 7.1 How many paths does a grain need? (no solver)

```
python examples/classes_without_merrill.py                    # built-in 100 nm truncated octahedron, <111> vortex
python examples/classes_without_merrill.py grain.pat m0.dat   # any mesh and saved state
```

The script prints the group order, the orbit of m0 and the number of edge classes, that is, the number of paths the
network needs, before any micromagnetic run.

### 7.2 Barrier network of a symmetric grain with MERRILL

1. Build MERRILL (see `paper/merrill_patches/README.md`) and relax a vortex state on the mesh, writing it with
   `WriteMagnetization` (`m0.dat`).
2. Run
   ```
   symbarrier-network merrill /path/to/merrill grain.pat work/ m0.dat
   ```
3. Read `work/network.json`: `minimax_m0_to_minus_m0_kT` is the reversal value, and `hops` lists one path per class
   with its profile and stop reason.

### 7.3 Grain without point symmetry: adaptive exploration

```
symbarrier-network merrill /path/to/merrill grain.pat work/ m0.dat m1.dat m2.dat --explore
```

Supply the lowest distinct states found by relaxing structured and random candidates. Round 1 computes the classes of
the seed families; each later round adds the states recovered from band minima and computes only the classes that
involve them. `work/explore.json` summarises the rounds.

### 7.4 Finite-difference grid with a mask

```python
import numpy as np
mask = np.zeros((24, 24, 40), bool); mask[...] = True          # replace by the grain shape
np.save("mask.npy", mask)
```
```
symbarrier-network grid 24,24,40 5 work/ m0.npy --mask mask.npy --material merrill20C
```

### 7.5 Reusing paths from another run

```python
from symbarrier.workflow import explore
cache = [{"start": a, "end": b, "saddle_abs_kT": e} for a, b, e in earlier_paths]   # end fields and path maximum
res = explore(be, seeds, outdir="work/out", cache=cache)
```

Every cached path enters the edge set, and each class keeps the lowest path maximum. `paper/scripts/cache_from_merrill.py`
builds such a cache from stored MERRILL bands.

An interrupted or finished `--explore` run stores its paths, so it can be continued without recomputing them:

```python
from symbarrier.workflow import explore, load_cache
cache = load_cache("work/round1/path_cache.npz")
res = explore(be, seeds, outdir="work/continued", cache=cache)
```

### 7.6 Reproducing a table of the paper

```
cd paper/scripts
python make_supplement.py          # Tables S1a-b and S2-S7, from paper/results alone (writes paper/Supplementary.md)
```

The scripts that run a solver read and write the run tree given by `SYMBARRIER_RUNS`; see `paper/README.md`.
