# MERRILL build used for the paper results

The MERRILL results in the paper were computed with MERRILL 2.2.1 (source revision 568f96f), built without H2Lib
(`cmake .. -DMERRILL_USE_H2LIB=OFF`) and with the two patches in this folder applied:

```
cd merrill
patch -p1 < 0001-boundmata-vertex-order.patch
patch -p1 < 0002-lindholm-outward-normal.patch
mkdir build && cd build && cmake .. -DMERRILL_USE_H2LIB=OFF -DCMAKE_BUILD_TYPE=Release && make
```

Both patches concern the boundary-element matrix that maps the boundary values of the potential phi1 to phi2
(Fredkin and Koehler, 1990; Lindholm, 1984).

- `0001-boundmata-vertex-order.patch` (`src/data/Finite_Element_Matrices.f90`, dense matrix assembly): the three
  coefficients returned by `Lindholm` for a boundary triangle are added to the matrix entries of the vertices in the
  same order in which the vertices were passed to `Lindholm`.
- `0002-lindholm-outward-normal.patch` (`src/data/BAmatrix.f90`, used by the dense and the H2Lib assembly): the normal
  of a boundary triangle is the outward normal of the triangle, independent of the observation point. With the
  normal chosen from the side of the triangle plane on which the observation point lies, the vertex coefficients
  differ for observation points on the outer side of a face plane, which occurs only for non-convex grains.

Which build needs which patch:

| Build | 0001 (vertex order) | 0002 (outward normal) |
|---|---|---|
| dense (used here, `-DMERRILL_USE_H2LIB=OFF`) | all grains | non-convex grains |
| H2Lib | not used by this assembly | non-convex grains |

Apply both patches in every case. On convex grains (truncated octahedra, cuboctahedron, cube, prism) the patched dense build and
the H2Lib build agree to 1e-3 kBT. The dense build without 0001 does not: on the 100 nm truncated octahedron its energies
differ by up to 12.5 kBT, and by up to 3.8 kBT relative to the first image along the core-rotation band.

The stored bands of the tomography grains V092 and V117 were
re-evaluated with the patched build, image by image, and the results report these energies (band maxima change by at
most 0.07 kBT; `results/checks/boundary_operator_reeval_V092_V117_patched.jsonl`, script
`paper/scripts/reeval_bands.py`); V091 and V116 were computed with the patched build.

Check: with both patches the dense build and an H2Lib build (with patch 0002) give the same energies, and the energies
do not change when the mesh nodes are renumbered.

## Licence

MERRILL is distributed under the GNU Affero General Public License v3. The two `.patch` files in this folder contain parts of
its source code and are distributed under that licence, not under the MIT licence of `symbarrier`.
