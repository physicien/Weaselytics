# Changelog

## Unreleased

### New Features

* The peaks that set the regions of `custom_beads` are found by a new module, `weaselytics.regions`. A peak is a maximum of the raw signal above the prominence noise alone can reach (Dombi et al., 2027). Its width is that of a Gaussian fitted around it. The dip after the injection is detected, and the bumps it makes give no region (#31).
* Overlapping regions are no longer merged: each peak but the narrowest keeps its own region and its own decimation.
* A peak is dropped when its region would start within the first 20 samples (#31). At 60 to 180 samples per minute, this is at most the first 20 s, where no real peak is expected.
* A peak is dropped when the signal on both sides of it reaches the top of the curve fitted to it. This removes bumps of noise where the noise is louder than in the quiet windows, and bumps inside the dip after the injection.
* The part of the signal used to select the cutoff no longer ends inside the dip after the injection (#31).
* The cutoffs where the baseline is unstable are found from the bump they make in the sensitivity curve, without fixed limits.
* A proto-plateau that touches a kept plateau extends it. It was dropped before.

### Deprecations/Breaking Changes

* The `adapt` and `drop_enclosing` options of `peaks_params` are removed.
* `r2_plots` no longer takes `fcut_r2`. The number above the r² curve is now the selected cutoff, in place of its r² value.

## Version 0.2.1 (2026-12-04)

This is a patch version with a build fix.

### Other Changes

* The licence is given as an SPDX expression, and the `LICENSE` file ships with the package. The build needs setuptools 77 or newer.

## Version 0.2.0 (2026-12-04)

This is a minor version with new features, bug fixes, breaking changes and documentation improvements.

### New Features

* `auto_beads` chooses the frequency cutoff in a plateau that a changepoint search finds on the r² curve, after removing the plateaus that cannot hold it (the past-drop exclusion and the instability trim). It takes the midpoint of the surviving plateau, a placeholder (#10, #4).
* `-fc/--freq-cutoff` sets the cutoff and skips the automatic selection (#10).
* The r² curves are cached on disk (`-cd/--cache-dir`), with a key that holds across machines (#10).
* The sweep runs on several processes (`-w/--workers`) (#10).
* Peaks are also fitted with a modified Pearson VII, exported as `pearson7` (#10).
* A signal with no surviving plateau raises `NoSurvivingRegionError` after its figures are drawn (#10).
* `tools/synthetic/` generates chromatograms saved with their true baseline, peaks and noise, and scores the cutoff selection against the true baseline (#12). The peak shape and its tailing can be set (#26). The baselines are drawn at random after Ning et al. (2014), and the signals have a sample index and no units (#27).
* numba is an optional extra: `pip install weaselytics[numba]` (#11).

### Bug Fixes

* The r² statistic is computed on the baseline-corrected signal instead of the denoised one (#10).
* `ParsedData` keeps data lines written as integers (#10).
* A given `alpha` and `parabola_len` reach the final BEADS fit.
* `merge_intervals` leaves its input unchanged.
* The hatched r² overlays draw again under matplotlib 3.11 (#10).
* The solvent is the first field of the file name, so a file whose name lacks `LPYE` gets its solvent instead of "unknown" (#22).

### Other Changes

* `drop_level` is 0.1, down from 0.5, until #14 is solved.
* The past-drop exclusion is always applied; the signal-to-noise gate in front of it is removed.
* pybaselines is pinned to commit `4e21860b9` instead of its `development` branch (#10).
* The minimum versions are numpy 2.4.2, scipy 1.17.0, matplotlib 3.10.0 and pandas 2.2.2 (#10, #11).
* The CI runs the tests on Python 3.11 to 3.14, with and without numba, and at the minimum versions. It also runs them against the development heads of pybaselines, numpy and scipy, and runs `ruff check .` on the whole repository (#11).

### Deprecations/Breaking Changes

* `plot` is renamed `plot_chromatogram`.
* `smooth_SG` and the `-sm/--dosmoothing` flag are removed.
* `_beads` and `_custom_beads` raise a `TypeError` on an unknown keyword instead of ignoring it (#13).
* The plateau detection on the derivatives of the r² curve (`find_plateaus`) is removed (#10).

### Documentation/Examples

* `tools/fcut/segmentation.md` describes the cutoff selection, with its figures and the scripts that draw them (#10).
* `tools/fcut/fcut_history.md` records the approaches tried before it (#10).
* `tools/synthetic/synthetic_data.md` describes the synthetic benchmark (#12, #26, #27).
* The README has usage examples for a fixed cutoff and for the cache, and new License and Author sections. Its TO DO section is gone: open work is in the GitHub issues.

## Version 0.1.0 (2026-07-08)

First packaged version (#6).
