## Assumptions and scope

- **Crystal symmetry.** The package applies to cubic minerals such as magnetite, titanomagnetite, greigite and metallic iron, with exchange, demagnetising and cubic anisotropy energy. Uniaxial, hexagonal and trigonal anisotropy need a different group, which is not implemented.
- **Crystal axes.** The cubic axes are the x, y and z axes of the mesh or grid. For another orientation, rotate the mesh first with `paper/scripts/rotate_pat.py`.
- **Applied field.** Zero.
- **Barriers.** Each reported value is the lowest path maximum among the computed bands. More paths or states can only lower it, unless a new state lies below the reference state. To prove a rigorous upper bound along a computed path, use the companion package [certbarrier](https://github.com/earthmagnetism/certbarrier).

## Troubleshooting

| What you see | What to do |
|---|---|
| Fewer symmetry elements than expected | the mesh is not symmetric, or is rotated away from the crystal axes; check the node positions or rotate the mesh |
| `state file must list the mesh nodes in the same order` | write the state from the same mesh that you pass to the script |
| `minimax_m0_to_minus_m0_kT` is `null` | the network does not connect the state to its reverse; raise `--K` or `--K-cross`, or check for bands without finite energies |
| Two seeds give one family | they are symmetry copies of the same state |
| `--explore` stops at `max_rounds` | continue from the stored paths (Section 7.5) |

## Citation and licence

Xiangyu Zhao and Xiang Zhao, *Symmetry quotient networks for computing micromagnetic transition barriers in magnetic grains*, submitted to *Computers & Geosciences*.

Software: symbarrier v1.0.2, [doi.org/10.5281/zenodo.25594816](https://doi.org/10.5281/zenodo.25594816).

The package is under the MIT licence. The two `.patch` files in `paper/merrill_patches/` contain parts of MERRILL and are under the GNU AGPL v3. MERRILL itself is not included.
