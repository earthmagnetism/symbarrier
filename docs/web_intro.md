`symbarrier` computes the energy barriers between the magnetic states of a single grain. It finds the symmetry of the grain from its mesh and runs one path calculation for each class of equivalent state pairs, in place of one for every pair. The result is a barrier network: the reversal barrier, the escape barrier of every state and a matrix of transition rates.

![The 16 symmetry-related vortex states of a 100 nm truncated octahedron form 120 pairs. Pairs with the same number are equivalent under the symmetry of the grain and time reversal. There are seven classes, so seven path calculations replace 120.](overview.svg)

It works with the finite-element code MERRILL and the finite-difference code magnum.np. Other solvers can be added through a small interface.

## Installation

```
git clone https://github.com/earthmagnetism/symbarrier
cd symbarrier
pip install .            # NumPy and SciPy
python examples/classes_without_merrill.py
```

The example needs no micromagnetic solver. It prints the symmetry group, the states and the number of paths for the grain in the figure. Python 3.9 or later.

A solver is needed only to relax states and compute paths:

- **MERRILL** (finite elements): an external program, called by `symbarrier`; tested with version 2.2.1. The build used for the paper is described in `paper/merrill_patches/README.md`.
- **magnum.np** (finite differences): `pip install ".[fd]"`; tested with version 2.2.0.

## How it works

1. **Symmetry.** The elements of the cubic group O~h~ that map the mesh onto itself are detected and combined with time reversal.
2. **States.** Each relaxed state you supply generates all its symmetry-related copies.
3. **Classes.** The connections between nearby states are sorted into classes of equivalent pairs.
4. **Paths.** One minimum-energy path is computed per class.
5. **Network.** The paths are assembled into the full network, which gives the reversal barrier, the escape barriers and the rate matrix.
6. **Exploration (optional).** Energy minima found along the paths are relaxed and added as new states, until no new one appears.

The number of paths falls by a factor of up to 96 for a grain with the full cubic symmetry, up to 32 for a square prism, and 2 for a grain without any symmetry.
