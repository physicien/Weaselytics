#!/usr/bin/python3
"""
Diagnose the fcut machinery against synthetic ground truth.

For every signal of a dataset produced by
``tools/synthetic/synth_dataset.py``:

* run ``auto_beads`` as production does, which fills the r2 cache;
* read the production selection back through ``baseline._fcutoff``,
  which returns the selected cutoff together with every intermediate
  mask;
* recompute the stage-2 trimming twice, with the stiff-side instability
  exclusion on and off, giving every signal a matched pair;
* compute the true error curve ``E(fcut)``: the RMSE between the
  baseline fitted with the final-correction configuration of
  ``auto_beads`` and the known true baseline, on a subsampled fcut grid.

The minimum of ``E`` at or above the fundamental ``1 / n_used`` is the
optimal cutoff frequency (see `true_optimum`). It is defined by the
baseline fit alone; the peak-area error is reported but enters no
decision.

Accuracy is also reported in units of the record's noise:

``target_noise = e_min / sigma``
    How far the best fit at or above the fundamental sits from the true
    baseline.
    Near 1, the grid holds a fit within the noise of the truth. Large,
    and no cutoff recovers this baseline, so an accuracy figure for that
    signal describes the benchmark rather than the method.

``excess_noise = (e_at_selected - e_min) / sigma``
    What the selection costs over that best fit. It is the sum of the
    next two.

``region_loss_noise = (e_kept - e_min) / sigma``
    The part lost when the regions are kept or removed. ``e_kept`` is
    the smallest error of the surviving cutoffs (see `best_kept`).

``pick_loss_noise = (e_at_selected - e_kept) / sigma``
    The part lost when one cutoff is picked among the surviving ones.
    Slightly negative when the selected cutoff falls between two points
    of the error-curve grid and beats both.

No source uses the noise units, and they mislead when the signal towers
over the noise. ``sigma`` is the generator's own noise array, so these
figures exist on synthetic data only.

Writes one ``<stem>__diag.npz`` per signal and a summary CSV to the
diagnostics directory, ``DATASET/diag`` unless ``--diag-dir`` is given.

Usage
-----
python tools/synthetic/synth_diag.py DATASET_DIR [--workers 4] [--stride 4]
    [--cache-dir DIR] [--diag-dir DIR] [--nshards N --shard K]
    [--limit N] [--pattern GLOB] [--refresh-err]
"""

import argparse
import contextlib
import csv
import hashlib
import io
import os
from glob import glob

import numpy as np
from pybaselines import Baseline

from weaselytics.baseline import (
    NoSurvivingRegionError,
    _custom_beads,
    _fcutoff,
    _relevant_regions,
    auto_beads,
    )
from weaselytics.parsers import ParsedData
from weaselytics.segmentation import (
    classify_segments,
    collapse_floor,
    detect_dips,
    pelt_linear,
    segment_features,
    select_center,
    trim_candidates,
    trim_plateaus,
    )

# Endpoint window BEADS anchors its parabola on, as production sets it.
# See `error_curve` for why this is 3 and not `end_window(s)`.
_PARABOLA_LEN = 3

SUMMARY_FIELDS = [
    'stem', 'peak_case', 'peak_model', 'baseline_case', 'noise_case',
    'n_points',
    'replicate', 'n_used',
    'fc_best', 'e_min', 'e_med', 'e_max', 'noise_sigma',
    'target_rmse', 'target_max', 'target_snr_db', 'target_area_pct',
    'selected_rmse', 'selected_max', 'selected_snr_db',
    'selected_area_pct',
    'target_rms_noise', 'target_max_noise',
    'selected_rms_noise', 'selected_max_noise',
    'target_noise', 'excess_noise',
    'fc_kept', 'e_kept', 'region_loss_noise', 'pick_loss_noise',
    'fcut_selected', 'e_at_selected',
    'fcut_selected_off', 'e_at_selected_off', 'excess_noise_off',
    'in_surviving', 'in_candidates',
    'region_lo', 'region_hi', 'region_width_dec',
    'rel_pos', 'trim_fired', 'excluded_by',
    'r2_at_best', 'r2_at_selected', 'n_fail', 'consistent',
    ]


def error_curve(x: np.ndarray, s: np.ndarray, b_true: np.ndarray,
                fcuts: np.ndarray) -> np.ndarray:
    """
    Compute the true baseline-recovery error along the fcut grid.

    Mirrors the final-correction configuration of ``auto_beads``
    (custom_beads, per-region sampling, ``alpha=1``, ``parabola_len=3``,
    asymmetry 1). `auto_beads` substitutes ``end_window(s)`` only when
    passed ``parabola_len=None``, which no caller does.

    The error is the RMSE against the known baseline on the original
    scale, Niezen et al. (2022) Eq. (15). The production sweep
    fits on ``_log_transform(s[:scut])`` instead, so the error curve and
    the r2 curve come from different signals over the same grid.

    Parameters
    ----------
    x : array-like, shape (N,)
        Time axis.
    s : array-like, shape (N,)
        The measured signal.
    b_true : array-like, shape (N,)
        The known true baseline.
    fcuts : array-like, shape (M,)
        Cutoff frequencies to evaluate.

    Returns
    -------
    err : numpy.ndarray, shape (M,)
        RMSE of the fitted baseline against `b_true`; NaN where the
        fit failed.

    References
    ----------
    Niezen, Schoenmakers & Pirok (2022), Anal. Chim. Acta 1201, 339605,
    Eq. (15).

    """
    peak_regions, sampling, _ = _relevant_regions(s)
    fitter = Baseline(x_data=x)
    kwargs = {'regions': peak_regions, 'sampling': sampling,
              'asymmetry': 1.0, 'fit_parabola': True, 'alpha': 1.0,
              'parabola_len': _PARABOLA_LEN}
    err = np.full(len(fcuts), np.nan)
    for k, fc in enumerate(fcuts):
        try:
            bl, _ = _custom_beads(fitter, s, freq_cutoff=fc, **kwargs)
            err[k] = float(np.sqrt(np.mean((bl - b_true) ** 2)))
        except Exception:
            pass
    return err


def floor_cutoff(fcut_range: np.ndarray, r2: np.ndarray) -> float:
    """
    Cutoff at the collapse floor, the top of the range production uses.

    Production never selects at or above the collapse floor of
    ``segmentation.collapse_floor``: the rebound clip removes those
    cutoffs from the flat segments in ``segmentation.trim_candidates``
    and from the proto-plateaus in ``segmentation._trim_masks``. The
    segments are made by the same chain as in production.

    Parameters
    ----------
    fcut_range : array-like, shape (N,)
        The cutoff frequencies of the r2 sweep.
    r2 : array-like, shape (N,)
        The r2 curve on `fcut_range`.

    Returns
    -------
    f_floor : float
        The cutoff at the start of the collapse floor, or infinity when
        `collapse_floor` returns its sentinel and so clips nothing.

    Warnings
    --------
    Inherits the limits of ``collapse_floor``: the floor is placed by
    segment means, so it can start below the minimum of r2.

    """
    fcut_range = np.asarray(fcut_range, dtype=float)
    segments = classify_segments(
        segment_features(fcut_range, r2, pelt_linear(r2)))
    k = collapse_floor(segments)
    return float(fcut_range[k]) if k < len(fcut_range) else float('inf')


def true_optimum(fcuts: np.ndarray, err: np.ndarray,
                 n_used: int) -> tuple[float, float]:
    """
    Cutoff of smallest error, searched from the fundamental up.

    Production never selects below ``1 / n_used``:
    ``segmentation.trim_candidates`` clips those cutoffs, with
    ``c1 = 1``. The search covers the same range, so a minimum below
    it, such as a single grid point where the undetermined fit happens
    to land near the truth, is not taken as the optimum. Whether the
    fundamental of the full record, ``1 / N``, is the better bound is
    open in issue #15.

    Fails as an optimum when the error curve is still falling at the
    bound: `fc_best` is then the first grid point above it, and `e_min`
    overstates the best error a cutoff can reach.

    Parameters
    ----------
    fcuts : array-like, shape (M,)
        Cutoff frequencies of the error curve.
    err : array-like, shape (M,)
        The error curve, NaN where the fit failed.
    n_used : int
        Number of points of the signal the r2 sweep runs on.

    Returns
    -------
    fc_best : float
        The cutoff of smallest finite error at or above ``1 / n_used``,
        NaN when there is none.
    e_min : float
        The error at `fc_best`, NaN when there is none.

    """
    fcuts = np.asarray(fcuts, dtype=float)
    err = np.asarray(err, dtype=float)
    ok = np.isfinite(err) & (fcuts >= 1.0 / n_used)
    if not ok.any():
        return float('nan'), float('nan')
    k = int(np.flatnonzero(ok)[np.argmin(err[ok])])
    return float(fcuts[k]), float(err[k])


def best_kept(fcut_range: np.ndarray, surviving: np.ndarray,
              fcuts: np.ndarray, err: np.ndarray,
              n_used: int) -> tuple[float, float]:
    """
    Cutoff of smallest error among the surviving cutoffs.

    Every surviving region is searched, so the cost of taking the wrong
    one of several regions counts as a loss of the pick.

    Fails when a surviving region is narrower than the step of `fcuts`
    and holds none of its points: that region is then not searched.

    Parameters
    ----------
    fcut_range : array-like, shape (N,)
        The cutoff frequencies of the selection.
    surviving : array-like, shape (N,), dtype bool
        The surviving mask on `fcut_range`.
    fcuts : array-like, shape (M,)
        Cutoff frequencies of the error curve.
    err : array-like, shape (M,)
        The error curve, NaN where the fit failed.
    n_used : int
        Number of points of the signal the r2 sweep runs on.

    Returns
    -------
    fc_kept : float
        The surviving cutoff of smallest finite error, NaN when there is
        none.
    e_kept : float
        The error at `fc_kept`, NaN when there is none.

    """
    fcut_range = np.asarray(fcut_range, dtype=float)
    surviving = np.asarray(surviving, dtype=bool)
    near = [int(np.argmin(np.abs(fcut_range - fc))) for fc in fcuts]
    return true_optimum(fcuts, np.where(surviving[near], err, np.nan),
                        n_used)


# Classes of `optimum_location`, in the order they are checked.
OPTIMUM_CLASSES = (
    'past_collapse_floor', 'same_region', 'other_surviving_region',
    'unstable', 'past_drop', 'trimmed_proto_plateau', 'trimmed_other',
    'not_detected_stiffer', 'not_detected_more_flexible', 'not_detected')


def optimum_location(d) -> tuple[str, bool, float]:
    """
    Where the true optimum falls among the regions of the selection.

    Parameters
    ----------
    d : mapping
        The contents of a ``<stem>__diag.npz`` written by `diag_one`.

    Returns
    -------
    location : str
        One of `OPTIMUM_CLASSES`, the first that holds:

        * ``past_collapse_floor``: at or past the collapse floor, where
          production never selects;
        * ``same_region``: in the surviving region holding the selected
          cutoff;
        * ``other_surviving_region``: in another surviving region;
        * ``unstable``: in a region removed by the instability trim;
        * ``past_drop``: in a region removed by the past-drop
          exclusion;
        * ``trimmed_proto_plateau``: in a proto-plateau the fallback
          rule dropped;
        * ``trimmed_other``: in another detected region removed by the
          trimming;
        * ``not_detected_stiffer``, ``not_detected_more_flexible``: in
          no detected region, below or above the selected cutoff;
        * ``not_detected``: in no detected region, with no selected
          cutoff to compare with.
    no_selection : bool
        True when no plateau survived, so no cutoff was selected.
    fc_best : float
        The true optimum, NaN when the error curve has no finite value
        in range (the location is then ``not_detected``).

    Notes
    -----
    The classes are checked in the order of `OPTIMUM_CLASSES` and the
    first that holds is returned, so a cutoff in two masks gets the
    earlier class. The optimum is placed on `fcut_range` at the nearest
    grid point.

    Fails in these cases:

    * the collapse floor is placed by segment means and can start below
      the minimum of r2 (see `floor_cutoff`), so an optimum production
      could select is then filed as ``past_collapse_floor``;
    * ``not_detected`` holds two different cases, an error curve with
      no finite value in range, and an optimum in no detected region on
      a signal with no selected cutoff;
    * a surviving point is assumed to exist only when a cutoff was
      selected, as in production, which raises when nothing survives.

    """
    fcut_range = np.asarray(d['fcut_range'], dtype=float)
    f_floor = floor_cutoff(fcut_range, d['r2'])
    fc_best, _ = true_optimum(d['fcuts'], d['err'], int(d['n_used']))
    f_sel = float(d['fcut_selected'])
    no_selection = not np.isfinite(f_sel)
    if not np.isfinite(fc_best):
        return 'not_detected', no_selection, fc_best
    k = int(np.argmin(np.abs(fcut_range - fc_best)))
    if fc_best >= f_floor:
        return 'past_collapse_floor', no_selection, fc_best
    surviving = np.asarray(d['surviving'], dtype=bool)
    if surviving[k]:
        i_sel = int(np.argmin(np.abs(fcut_range - f_sel)))
        lo, hi = sorted((k, i_sel))
        same = bool(surviving[lo:hi + 1].all())
        return (('same_region' if same else 'other_surviving_region'),
                no_selection, fc_best)
    if d['instab_removed'][k]:
        return 'unstable', no_selection, fc_best
    if d['snr_removed'][k]:
        return 'past_drop', no_selection, fc_best
    if d['removed'][k]:
        return (('trimmed_proto_plateau' if d['dip_mask'][k]
                 else 'trimmed_other'), no_selection, fc_best)
    if no_selection:
        return 'not_detected', no_selection, fc_best
    return (('not_detected_stiffer' if fc_best < f_sel
             else 'not_detected_more_flexible'), no_selection, fc_best)


def _err_key(s: np.ndarray, x: np.ndarray, b_true: np.ndarray,
             fcuts: np.ndarray) -> str:
    """
    Key identifying an error curve, for reuse across runs.

    The curve depends on the signal, the true baseline, the grid, and
    the fit configuration `error_curve` uses, which includes
    `_relevant_regions`, so a change there must invalidate it. It does
    not depend on the trimming, the selection or the reported metrics,
    which change from run to run.

    Arrays are hashed at float32 as in `baseline._r2_cache_key`, since
    neither `np.geomspace` nor the signal is bit-reproducible across
    numpy versions and platforms; a value within one ulp of a rounding
    boundary costs a recomputation, never a wrong curve.

    Parameters
    ----------
    s, x, b_true : array-like, shape (N,)
        Measured signal, time axis and known baseline.
    fcuts : array-like, shape (M,)
        The grid the curve is evaluated on.

    Returns
    -------
    key : str
        Hexadecimal digest.

    """
    regions, sampling, _ = _relevant_regions(s)
    sha = hashlib.sha1()
    for arr in (s, x, b_true, fcuts):
        sha.update(str(len(arr)).encode())
        sha.update(np.ascontiguousarray(arr, dtype=np.float32).tobytes())
    for arr in (regions, sampling):
        sha.update(repr(None if arr is None else np.asarray(arr).shape
                        ).encode())
        if arr is not None:
            sha.update(np.ascontiguousarray(arr).tobytes())
    sha.update(str(_PARABOLA_LEN).encode())
    return sha.hexdigest()[:12]


def _region_of(fcut_range: np.ndarray, mask: np.ndarray
               ) -> tuple[float, float] | tuple[None, None]:
    """
    Bounds of the last contiguous run of a boolean mask.

    The last run, as `select_center` takes the last surviving region,
    Navarro-Huerta et al. (2017) §3.4.

    Parameters
    ----------
    fcut_range : array-like, shape (N,)
        The cutoff frequencies.
    mask : array-like, shape (N,), dtype bool
        A surviving mask.

    Returns
    -------
    lo, hi : float or None
        The region bounds, or ``(None, None)`` when nothing survives.

    """
    idx = np.flatnonzero(mask)
    if idx.size == 0:
        return None, None
    splits = np.where(np.diff(idx) > 1)[0] + 1
    region = np.split(idx, splits)[-1]
    return float(fcut_range[region[0]]), float(fcut_range[region[-1]])


def _err_stats(x: np.ndarray, s: np.ndarray, b_true: np.ndarray,
               sig_true: np.ndarray, fcut: float | None) -> dict:
    """
    Departure of one fitted baseline from the true one, four ways.

    ``rms``
        Plain RMSE against the known baseline, in the signal's units,
        dividing only by the point count. Niezen et al. (2022) Eq. (15).
    ``peak``
        Maximum absolute departure. No source uses this. The RMS
        averages a local defect over the whole record, so the same
        defect scores lower in a long run than in a short one.
    ``snr_db``
        ``10 log10( energy(b_true) / energy(b_true - fit) )``. Ning,
        Selesnick & Duval (2014) §5.1, the BEADS paper, quoted there as
        "the energy of the generated baseline divided by the energy of
        the difference between the generated and the estimated
        baselines". The energy includes the baseline's offset, so a
        trace sitting far from zero scores high whatever the fit does.
        Their simulated baselines are near zero; ours are not.
    ``area_pct``
        Percent error in recovered peak area against the known one.
        Navarro-Huerta et al. (2017) §3.6; Niezen et al. (2022) §4.3.3
        uses the same measure. Taken over the whole record rather than
        per peak, since the region boundaries would otherwise be a
        choice of ours. NaN when the true area is too small to divide
        by, which is most blanks.

    Parameters
    ----------
    x, s, b_true, sig_true : array-like, shape (N,)
        Time axis, measured signal, known baseline, and known peak
        component.
    fcut : float or None
        The cutoff to evaluate. None returns all-NaN.

    Returns
    -------
    stats : dict
        The four figures above; NaN where the fit failed.

    """
    nan = float('nan')
    blank = {'rms': nan, 'peak': nan, 'snr_db': nan, 'area_pct': nan}
    if fcut is None:
        return blank
    peak_regions, sampling, _ = _relevant_regions(s)
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            bl, _ = _custom_beads(
                Baseline(x_data=x), s, freq_cutoff=float(fcut),
                regions=peak_regions, sampling=sampling, asymmetry=1.0,
                fit_parabola=True, alpha=1.0, parabola_len=_PARABOLA_LEN)
    except Exception:
        return blank
    d = bl - b_true
    e_diff = float(np.sum(d ** 2))
    e_true = float(np.sum(b_true ** 2))
    a_true = float(np.trapezoid(sig_true, x))
    a_fit = float(np.trapezoid(s - bl, x))
    # A blank has essentially no area; the ratio is then meaningless
    # rather than large, so it is not reported.
    rel = (100. * (a_fit - a_true) / a_true
           if abs(a_true) > 1e-9 * (abs(a_fit) + 1.) else nan)
    return {'rms': float(np.sqrt(np.mean(d ** 2))),
            'peak': float(np.abs(d).max()),
            'snr_db': (10. * np.log10(e_true / e_diff)
                       if e_diff > 0 and e_true > 0 else nan),
            'area_pct': rel}


def _err_at(x: np.ndarray, s: np.ndarray, b_true: np.ndarray,
            fcut: float | None) -> float:
    """
    Error at one cutoff, fitted exactly rather than interpolated.

    Parameters
    ----------
    x, s, b_true : array-like, shape (N,)
        Time axis, measured signal, and known baseline.
    fcut : float or None
        The cutoff to evaluate. None returns NaN.

    Returns
    -------
    err : float
        RMSE against `b_true`, or NaN.

    """
    if fcut is None:
        return float('nan')
    return float(error_curve(x, s, b_true, np.array([fcut]))[0])


def stem_fields(stem: str) -> dict:
    """
    Read the case keys from a synthetic signal's name.

    Parameters
    ----------
    stem : str
        A name ``SYN__peaks__model__type<k>__noise__n__replicate``, as
        `synth_dataset.signal_stem` writes it. The ``peaks`` field is the peak
        count, with ``a`` when the t0 disturbance is present. Names
        of the earlier generator start with ``SYN__erb`` and hold the
        peak case and Erb's baseline name instead; without a peak model
        they are read with ``peak_model`` empty, and those written
        before the replicate moved ahead of the length read their length
        as the replicate.

    Returns
    -------
    fields : dict
        ``peak_case``, ``peak_model``, ``baseline_case``, ``noise_case``
        and ``replicate``, empty where the name is shorter.

    """
    parts = stem.split('__')
    old = len(parts) > 1 and parts[1] == 'erb'
    if old and len(parts) < 8:
        keys = ('peak_case', 'baseline_case', 'noise_case', 'replicate')
    else:
        keys = ('peak_case', 'peak_model', 'baseline_case', 'noise_case',
                'replicate')
    places = list(range(2, 7)) if old else [1, 2, 3, 4, 6]
    fields = {k: parts[i] if len(parts) > i else ''
              for k, i in zip(keys, places)}
    fields.setdefault('peak_model', '')
    return fields


def diag_one(stem: str, sig_dir: str, truth_dir: str, cache_dir: str,
             diag_dir: str, workers: int, stride: int,
             reuse_err: bool = True) -> dict:
    """
    Run the diagnostics of a single signal.

    Parameters
    ----------
    stem : str
        Signal name (file stem).
    sig_dir, truth_dir : str
        Directories of the signals and of their true components.
    cache_dir, diag_dir : str
        Directories of the r2 cache and of the per-signal diagnostics.
    workers : int
        Workers for the r2 sweep.
    stride : int
        fcut grid stride of the error curve.
    reuse_err : bool, optional
        Reuse a stored error curve when its key matches. Default True.
        The key covers `_relevant_regions`, so a change there
        invalidates it.

    Returns
    -------
    row : dict
        Summary of the signal's diagnostics, keyed by `SUMMARY_FIELDS`.

    """
    path = os.path.join(sig_dir, f'{stem}.txt')
    x, s = ParsedData(path).data
    truth = np.load(os.path.join(truth_dir, f'{stem}__truth.npz'))
    b_true = truth['baseline']

    # `_fcutoff` holds the whole selection and is called here as
    # `auto_beads` calls it (its `method_kwargs` block and `_fcutoff`
    # call). With its own defaults it runs plain `beads` with no peak
    # regions instead of `custom_beads` with them. `test_synth_diag.py`
    # checks these against the signature of `auto_beads`.
    peak_regions, sampling, scut = _relevant_regions(s)
    method_kwargs = {
        'asymmetry': 1.0,
        'fit_parabola': True,
        'alpha': 1.0,
        'parabola_len': 3,
        'regions': peak_regions,
        'sampling': sampling,
        }
    # The production run fills the cache; `_fcutoff` then reads the
    # same curve back, so the sweep is paid once.
    # When no plateau survives there is no selected cutoff, but the sweep
    # ran and the exception carries its masks: the signal is still
    # scored, so the true optimum can be located against the removed
    # regions.
    with contextlib.redirect_stdout(io.StringIO()):
        try:
            auto_beads(s, x, method='custom_beads', cache_dir=cache_dir,
                       path=path, workers=workers)
        except NoSurvivingRegionError:
            pass
        try:
            fcut_sel, pd = _fcutoff(s, x, scut, method='custom_beads',
                                    cache_dir=cache_dir, path=path,
                                    workers=workers, **method_kwargs)
        except NoSurvivingRegionError as exc:
            fcut_sel, pd = None, exc.plot_data
    fcut_range = pd['fcut_range']
    r2 = pd['r2_val']
    sens = pd['sensitivity_val']
    n_used = pd['n_used']
    surviving = pd['cp_surviving']

    # The same chain with the stiff-side exclusion on and off.
    segments = classify_segments(
        segment_features(fcut_range, r2, pelt_linear(r2)))
    dips = detect_dips(fcut_range, r2)
    common = dict(exclude_past_drop=True)
    trim_on = trim_plateaus(fcut_range, segments, dips, n_used,
                            sensitivity=sens, **common)
    trim_off = trim_plateaus(fcut_range, segments, dips, n_used,
                             sensitivity=None, **common)
    # The flat segments after the sub-fundamental and rebound clips
    # only: no past-drop exclusion, no instability trim, no dips.
    candidates = trim_candidates(fcut_range, segments, n_used)
    fcut_on = select_center(fcut_range, trim_on['surviving'])
    fcut_off = select_center(fcut_range, trim_off['surviving'])
    # If the re-derivation disagrees with production the harness is
    # wrong, and the disagreement is recorded.
    if fcut_sel is None:
        consistent = fcut_on is None
    else:
        consistent = bool(fcut_on is not None
                          and np.isclose(fcut_on, fcut_sel, rtol=0, atol=0))

    fcuts = fcut_range[::stride]
    # The error curve is 250 BEADS fits and is unchanged by anything
    # downstream of it, so it is reused when its key still matches.
    npz = os.path.join(diag_dir, f'{stem}__diag.npz')
    err_key = _err_key(s, x, b_true, fcuts)
    err = None
    if reuse_err and os.path.isfile(npz):
        try:
            with np.load(npz) as d:
                if str(d.get('err_key', '')) == err_key:
                    err = d['err']
        except Exception:
            err = None
    if err is None:
        err = error_curve(x, s, b_true, fcuts)
    fc_best, e_min = true_optimum(fcuts, err, n_used)
    if not np.isfinite(fc_best):
        raise ValueError('no finite error at or above the fundamental')
    fc_kept, e_kept = best_kept(fcut_range, surviving, fcuts, err, n_used)

    e_sel = _err_at(x, s, b_true, fcut_sel)
    e_off = _err_at(x, s, b_true, fcut_off)

    # See the module docstring for the figures in units of the noise.
    sigma = float(np.std(truth['noise']))
    sig_true = truth['signal']
    tg = _err_stats(x, s, b_true, sig_true, fc_best)
    sl = _err_stats(x, s, b_true, sig_true, fcut_sel)
    t_rms, t_max = tg['rms'], tg['peak']
    s_rms, s_max = sl['rms'], sl['peak']
    if sigma > 0:
        target_noise = e_min / sigma
        target_rms_noise, target_max_noise = t_rms / sigma, t_max / sigma
        selected_rms_noise = s_rms / sigma
        selected_max_noise = s_max / sigma
        excess_noise = (e_sel - e_min) / sigma
        region_loss_noise = (e_kept - e_min) / sigma
        pick_loss_noise = (e_sel - e_kept) / sigma
        excess_noise_off = ((e_off - e_min) / sigma if np.isfinite(e_off)
                            else float('nan'))
    else:
        target_noise = excess_noise = excess_noise_off = float('nan')
        region_loss_noise = pick_loss_noise = float('nan')
        target_rms_noise = target_max_noise = float('nan')
        selected_rms_noise = selected_max_noise = float('nan')

    lo, hi = _region_of(fcut_range, surviving)
    i_best = int(np.argmin(np.abs(fcut_range - fc_best)))
    i_sel = (None if fcut_sel is None
             else int(np.argmin(np.abs(fcut_range - fcut_sel))))
    rel_pos = float('nan')
    if lo is not None and hi is not None and hi > lo:
        rel_pos = float((np.log10(fc_best) - np.log10(lo))
                        / (np.log10(hi) - np.log10(lo)))

    excluded_by = ''
    if not surviving[i_best]:
        for name, field in (('instability', 'cp_instab_removed'),
                            ('past_drop', 'cp_snr_removed'),
                            ('clip_or_tail', 'cp_removed')):
            if pd[field][i_best]:
                excluded_by = name
                break
        else:
            excluded_by = 'not_detected'
    i_cand = min(np.searchsorted(fcut_range, fc_best), len(fcut_range) - 1)

    np.savez(os.path.join(diag_dir, f'{stem}__diag.npz'),
             fcut_range=fcut_range, r2=r2, sensitivity=sens,
             candidates=candidates,
             fcuts=fcuts, err=err, err_key=err_key, n_used=n_used,
             fcut_selected=(np.nan if fcut_sel is None else fcut_sel),
             fcut_selected_off=(np.nan if fcut_off is None else fcut_off),
             surviving=surviving, surviving_off=trim_off['surviving'],
             removed=pd['cp_removed'], snr_removed=pd['cp_snr_removed'],
             instab_removed=pd['cp_instab_removed'],
             dip_mask=pd['cp_dips'], flat_mask=pd['cp_flat'])

    return {
        'stem': stem, **stem_fields(stem), 'n_points': len(s),
        'n_used': n_used,
        'fc_best': fc_best, 'e_min': e_min,
        'e_med': float(np.nanmedian(err)), 'e_max': float(np.nanmax(err)),
        'noise_sigma': sigma, 'target_noise': target_noise,
        'target_rmse': tg['rms'], 'target_max': tg['peak'],
        'target_snr_db': tg['snr_db'], 'target_area_pct': tg['area_pct'],
        'selected_rmse': sl['rms'], 'selected_max': sl['peak'],
        'selected_snr_db': sl['snr_db'],
        'selected_area_pct': sl['area_pct'],
        'target_rms_noise': target_rms_noise,
        'target_max_noise': target_max_noise,
        'selected_rms_noise': selected_rms_noise,
        'selected_max_noise': selected_max_noise,
        'excess_noise': excess_noise,
        'fc_kept': fc_kept, 'e_kept': e_kept,
        'region_loss_noise': region_loss_noise,
        'pick_loss_noise': pick_loss_noise,
        'fcut_selected': (float('nan') if fcut_sel is None
                          else float(fcut_sel)),
        'e_at_selected': e_sel,
        'fcut_selected_off': (float('nan') if fcut_off is None
                              else float(fcut_off)),
        'e_at_selected_off': e_off,
        'excess_noise_off': excess_noise_off,
        'in_surviving': bool(surviving[i_best]),
        'in_candidates': bool(candidates[i_cand]),
        'region_lo': lo, 'region_hi': hi,
        'region_width_dec': (float(np.log10(hi / lo))
                             if lo and hi else float('nan')),
        'rel_pos': rel_pos,
        'trim_fired': bool(pd['cp_instab_removed'].any()),
        'excluded_by': excluded_by,
        'r2_at_best': float(r2[i_best]),
        'r2_at_selected': (float('nan') if i_sel is None
                           else float(r2[i_sel])),
        'n_fail': int((~np.isfinite(err)).sum()),
        'consistent': consistent,
        }


def main() -> None:
    """
    CLI entry point of the synthetic diagnostics runner.

    """
    parser = argparse.ArgumentParser(
        prog='synth_diag',
        description='score the fcut machinery on synthetic truth')
    parser.add_argument('dataset', help='directory from synth_dataset.py')
    parser.add_argument('--workers', type=int, default=4,
                        help='workers for the r2 sweep (default: 4)')
    parser.add_argument('--stride', type=int, default=4,
                        help='fcut grid stride of the error curve '
                             '(default: 4, i.e. 0.019 decade)')
    parser.add_argument('--cache-dir', default=None,
                        help='directory for the r2 curve cache. Default '
                             'is <dataset>/r2_cache. Point it elsewhere '
                             'to leave an existing cache untouched: a '
                             'miss deletes every entry of the same stem '
                             'before writing.')
    parser.add_argument('--diag-dir', default=None,
                        help='directory for the per-signal diagnostics. '
                             'Default is <dataset>/diag.')
    parser.add_argument('--nshards', type=int, default=1,
                        help='split the signals into this many shards so '
                             'a job array can cover them (default: 1)')
    parser.add_argument('--shard', type=int, default=0,
                        help='which shard this process handles, '
                             '0 <= shard < nshards (default: 0)')
    parser.add_argument('--limit', type=int, default=None,
                        help='stop after N signals (pilot runs)')
    parser.add_argument('--pattern', default='*',
                        help='glob on the stem (default: all)')
    parser.add_argument('--refresh-err', action='store_true',
                        help='recompute the error curve even when the '
                             'stored one still matches its key')
    args = parser.parse_args()
    if not 0 <= args.shard < args.nshards:
        parser.error('shard must satisfy 0 <= shard < nshards')

    sig_dir = os.path.join(args.dataset, 'signals')
    truth_dir = os.path.join(args.dataset, 'truth')
    cache_dir = args.cache_dir or os.path.join(args.dataset, 'r2_cache')
    diag_dir = args.diag_dir or os.path.join(args.dataset, 'diag')
    os.makedirs(cache_dir, exist_ok=True)
    os.makedirs(diag_dir, exist_ok=True)

    stems = sorted(os.path.splitext(os.path.basename(p))[0]
                   for p in glob(os.path.join(sig_dir,
                                              f'{args.pattern}.txt')))
    if args.limit:
        # Stride the sorted list rather than truncating it, so a pilot
        # spans every factor instead of one corner of the design.
        step = max(1, len(stems) // args.limit)
        stems = stems[::step][:args.limit]
    # Round-robin rather than contiguous blocks: the cost of a sweep
    # varies with the record length, and the stems are sorted by name,
    # which groups the long ones together. Interleaving keeps the shards
    # comparable in wall time.
    if args.nshards > 1:
        stems = stems[args.shard::args.nshards]
        print(f'shard {args.shard} of {args.nshards}: {len(stems)} signals')

    rows, failures = [], []
    for k, stem in enumerate(stems, 1):
        try:
            row = diag_one(stem, sig_dir, truth_dir, cache_dir, diag_dir,
                           args.workers, args.stride,
                           reuse_err=not args.refresh_err)
        except Exception as exc:
            failures.append(stem)
            print(f'[{k}/{len(stems)}] {stem}: FAILED ({exc!r})')
            continue
        rows.append(row)
        print(f"[{k}/{len(stems)}] {stem}: fc*={row['fc_best']:.3e} "
              f"sel={row['fcut_selected']:.3e} "
              f"cand={row['in_candidates']}")

    if args.nshards > 1:
        out = os.path.join(diag_dir,
                           f'diag_summary.shard{args.shard:03d}.csv')
    else:
        out = os.path.join(diag_dir, 'diag_summary.csv')
    with open(out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=SUMMARY_FIELDS)
        w.writeheader()
        w.writerows(rows)

    # The statistics cover the signals with a selected cutoff; those with
    # no surviving plateau are counted on their own line.
    scored = len(rows)
    n_none = sum(not np.isfinite(r['fcut_selected']) for r in rows)
    n_bad = sum(not r['consistent'] for r in rows)
    rows = [r for r in rows if np.isfinite(r['fcut_selected'])]
    print(f'\n{scored} scored, {len(failures)} failed -> {out}')
    print(f'  no surviving plateau, so no selected cutoff: {n_none}')
    if rows:
        exc = np.array([r['excess_noise'] for r in rows])
        tgt = np.array([r['target_noise'] for r in rows])
        n_cand = sum(r['in_candidates'] for r in rows)
        n_in = sum(r['in_surviving'] for r in rows)
        print(f'  true optimum inside candidates: {n_cand}/{len(rows)}')
        print(f'  optimum inside the surviving region: {n_in}/{len(rows)}')
        print('  green vs true, in noise units:')
        for key, lab in (('target_rms_noise', 'rms'),
                         ('target_max_noise', 'max')):
            v = np.array([r[key] for r in rows])
            print(f'    {lab:3s}  median {np.nanmedian(v):7.2f}  '
                  f'p90 {np.nanpercentile(v, 90):8.2f}  '
                  f'max {np.nanmax(v):9.2f}')
        print('  red vs true, in noise units:')
        for key, lab in (('selected_rms_noise', 'rms'),
                         ('selected_max_noise', 'max')):
            v = np.array([r[key] for r in rows])
            print(f'    {lab:3s}  median {np.nanmedian(v):7.2f}  '
                  f'p90 {np.nanpercentile(v, 90):8.2f}  '
                  f'max {np.nanmax(v):9.2f}')
        for thr in (3., 10.):
            n = int(np.nansum(tgt > thr))
            print(f'    beyond {thr:4.0f} sigma, no usable target : '
                  f'{n:3d}/{len(rows)}')
        print(f'  excess_noise   median {np.nanmedian(exc):7.2f}  '
              f'p90 {np.nanpercentile(exc, 90):7.2f}  '
              f'max {np.nanmax(exc):8.2f}   sigma')
        for key, lab in (('region_loss_noise', 'region'),
                         ('pick_loss_noise', 'pick')):
            v = np.array([r[key] for r in rows])
            print(f'    lost by the {lab:6s}  median {np.nanmedian(v):7.2f}'
                  f'  p90 {np.nanpercentile(v, 90):7.2f}  '
                  f'max {np.nanmax(v):8.2f}   sigma')
        good = tgt <= 3.
        if good.any():
            e = exc[good]
            print(f'    on the {int(good.sum())} with a usable target: '
                  f'median {np.nanmedian(e):.2f}  '
                  f'p90 {np.nanpercentile(e, 90):.2f} sigma')
    if n_bad:
        print(f'  WARNING: {n_bad} signals where the re-derived '
              f'selection disagrees with _fcutoff')
    if failures:
        print(f'{len(failures)} failures: {failures}')


if __name__ == '__main__':
    main()
