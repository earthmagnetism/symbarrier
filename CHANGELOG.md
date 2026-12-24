# Changelog

## 1.0.2

- MERRILL relaxations use a tight stopping tolerance (`Set: FTolerance = 1e-11`) and one restart of the minimiser
  (`symbarrier/merrill.py` and the MERRILL drivers in `paper/scripts`). With MERRILL's default tolerance some relaxations
  stopped well above the minimum they reach, so a few states were reported as families although they are not minima.
- Paper results recomputed with this protocol: the 100 nm truncated octahedron (one family; the ⟨110⟩ and ⟨100⟩
  configurations are maxima of core rotations, not states) and grains V091 and V116 (natural runs, adaptive
  exploration, V091 warm start and the re-assembled networks), computed with MERRILL's dense boundary-element operator, with the double-layer kernel of each boundary triangle
  evaluated with its outward normal (`paper/results/checks/boundary_operator_reeval_V092_V117.jsonl` for V092/V117).
- V092 and V117: the stored bands re-evaluated image by image with the patched build; all reported energies of these grains
  (band maxima, family energies, networks, rate matrices) now use these energies
  (`paper/results/checks/boundary_operator_reeval_V092_V117_patched.jsonl`, `paper/scripts/reeval_bands.py`).
  All other stored relaxed states were re-relaxed and checked (`paper/results/checks`).
- V116 and V091 recomputed with the patched build so that every reported number has archived paths behind it
  (run archive `symbarrier_runs_V091_V116_final.tar.xz`); `regen_networks.py` re-assembles V091 from the family
  recovered by Algorithm 2 instead of the warm start.
- `paper/scripts/make_supplement.py` runs from `paper/results` alone: the largest neighbour rms angle of each first-protocol
  tomography band is stored in its `summary.json` (`max_neighbour_rms_deg`), and the band file is read only when that is missing.
- `paper/results/benchmarks/band_repeats.json` (Supplementary Table S3e): single MERRILL bands repeated from end states with 1e-6 noise;
  script `band_repeats.py`. `paper/results/prism_route.json`: a hop outside the short-edge graph that lowers the reversal minimax
  of the prism from 1064.4 to 888.9 kBT (states, saddle and scripts in the run archive, `prism_route/`).
- `paper/merrill_patches/`: the two MERRILL source patches of the build used for the paper, with build steps.
- `paper/scripts/regen_networks.py`: fixed a name clash that stopped the script; optional grain names on the command line.
- `paper/scripts/explore_V091_warm.py`: the added fourth state is read from `natural/V091/prelim`; with the final operator
  this state coincides with the family found by the adaptive loop, so the warm start adds nothing and is not reported.

## 1.0.1

- Zenodo DOI; assumptions and scope documented.
