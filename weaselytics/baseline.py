# coding: utf-8
"""
Baseline correction, and the automatic choice of the BEADS cutoff.

Wraps the BEADS algorithm of Ning et al. (2014), on the whole signal
(``_beads``) or through the customized-baseline wrapper of Liland et al.
(2011) with per-region stiffness (``_custom_beads``). ``auto_beads`` is
the entry point; when no cutoff is given it sweeps the autocorrelation
of the baseline-corrected signal and hands the curve to
``weaselytics.segmentation`` to pick one.

The selection method is documented in ``tools/fcut/segmentation.md``.

References
----------
.. [1] Ning, X., Selesnick, I. W. and Duval, L. Chromatogram baseline
   estimation and denoising using sparsity (BEADS). Chemom. Intell.
   Lab. Syst. 139, 156-167 (2014). doi:10.1016/j.chemolab.2014.09.014
.. [2] Navarro-Huerta, J. A. et al. Assisted baseline subtraction in
   complex chromatograms using the BEADS algorithm. J. Chromatogr. A
   1507, 1-10 (2017). doi:10.1016/j.chroma.2017.05.057
.. [3] Liland, K. H. et al. Customized baseline correction. Chemom.
   Intell. Lab. Syst. 109(1), 51-56 (2011).
   doi:10.1016/j.chemolab.2011.07.005
.. [4] Bauer, F. and Kindermann, S. The quasi-optimality criterion for
   classical inverse problems. Inverse Probl. 24(3), 035002 (2008).
   doi:10.1088/0266-5611/24/3/035002
.. [5] MacDougall, D. et al. Guidelines for data acquisition and data
   quality evaluation in environmental chemistry. Anal. Chem. 52(14),
   2242-2249 (1980). doi:10.1021/ac50064a004
.. [6] Kaiser, H. Report for analytical chemists. II. Quantitation in
   elemental analysis. Anal. Chem. 42(4), 26A-59A (1970).
   doi:10.1021/ac60286a027
"""
import hashlib
import logging
import os
import time
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from pybaselines import Baseline
from scipy.ndimage import median_filter

from weaselytics.plot import plot_chromatogram, r2_plots
from weaselytics.segmentation import (
    classify_segments,
    detect_dips,
    dip_curve,
    dips_to_mask,
    pelt_linear,
    segment_features,
    select_center,
    trim_plateaus,
)
from weaselytics.utils import (
    _durbin_watson,
    end_window,
    l1_trend_filter,
    merge_intervals,
    noise_level,
    peaks_params,
)

logger = logging.getLogger(__name__)

# Quantity the autocorrelation of `_r2` is computed on. Part of the
# cache key: bump it whenever the definition changes, so that curves
# cached under the previous one are recomputed rather than reused.
_R2_CHANNEL = "y-baseline-dw"

# The cache also stores the baseline-sensitivity curve (see
# `_sensitivity_curve`). Bump this token whenever the sensitivity
# definition or the cache contents change, so old caches are recomputed
# rather than served silently. Bumped to "sens-1" on 2026-07-26 when the
# curve and its stored array were renamed from `stability`: the values
# are unchanged, but the npz key is not, so pre-rename caches must miss.
_SENSITIVITY_VERSION = "sens-1"


# Prominence a peak needs, in units of the noise. Kaiser [6] and
# MacDougall et al. [5] set the limit of detection at 3, with a 7% risk
# of a false positive and of a false negative according to [5].
# Chosen: 6.
_MIN_PROM_NOISE = 6.

# Smallest width of a peak, in samples. Chosen.
_MIN_WIDTH = 3

# Strength of the l1 trend filter the peaks are detected on, in units of
# the noise. Chosen.
_TREND_LAM_NOISE = 6.

# Half-width of a peak's bar, in FWHM. For a Gaussian, FWHM ≈ 2.355σ,
# and ±2σ around the apex holds about 95% of the area: 4σ in all,
# 4 / 2.355 ≈ 1.7 FWHM, so 0.85 FWHM on each side.
_FWHM_TO_HALF_PEAK = 0.85

# Window of the running median of the host search, in FWHM of the host.
# Chosen: 1/4 and 1 FWHM give about the same area of regions off the
# true peaks on the synthetic benchmark (#31).
_STAND_OUT_WINDOW = 0.5


class NoSurvivingRegionError(ValueError):
    """
    Stage 2 removed every detected region, so no cutoff can be selected.

    Raised by `_fcutoff`. A subclass of `ValueError`. It carries the
    sweep's diagnostic data, so the figures can still be drawn for the
    signal that failed.

    Parameters
    ----------
    message : str
        The error message.
    plot_data : dict
        The same dictionary `_fcutoff` returns on success, with
        ``fcut`` and ``fi_r2_val`` set to None.

    """

    def __init__(self, message: str, plot_data: dict) -> None:
        super().__init__(message)
        self.plot_data = plot_data


def _same_peak(apex_a: int, width_a: float,
               apex_b: int, width_b: float) -> bool:
    """
    Tell whether two tops are the same peak.

    Two tops are the same peak when they lie closer than half the FWHM
    of the narrower one, so each sits on the upper half of the other.

    Parameters
    ----------
    apex_a, apex_b : int
        Indices of the two tops.
    width_a, width_b : float
        Their FWHM, in samples.

    Returns
    -------
    bool
        True if the two tops are the same peak.

    Notes
    -----
    Used by `_host_search`, where the same peak is seen twice: once by
    the detection and once standing out of a host, or as the top of the
    host itself. Subtracting the running median moves a top by a sample
    or so, and more on a flat top.

    Fails on two peaks closer than half the narrower FWHM, which are
    taken as one, and on a narrow peak sitting on the top of a wide
    feature, which is taken as that feature's own top.

    """
    return abs(apex_a - apex_b) < min(width_a, width_b) / 2


def _stand_out(z: np.ndarray, apex: int, width: float,
               peak_kw: dict) -> tuple[np.ndarray, np.ndarray]:
    """
    Find the peaks standing out of a feature's running median.

    Within the feature's bar, ``apex +- ceil(_FWHM_TO_HALF_PEAK FWHM)``
    as for a region, the curve minus its running median over
    `_STAND_OUT_WINDOW` of the feature's FWHM keeps only what is narrow
    on the feature. The peak test of the detection runs on it.

    Parameters
    ----------
    z : numpy.ndarray, shape (N,)
        The trend-filtered curve the feature was found on.
    apex : int
        Index of the feature's apex.
    width : float
        FWHM of the feature, in samples.
    peak_kw : dict
        Keywords of `peaks_params`, the ones of the detection.

    Returns
    -------
    apexes : numpy.ndarray of int
        Index in `z` of each peak standing out, sorted.
    widths : numpy.ndarray of float
        Their FWHM above the running median, in samples.

    Notes
    -----
    The running median window is the smallest odd number of samples at
    least `_STAND_OUT_WINDOW` of the FWHM, and at least 3. The median is
    taken on the bar padded by half a window, so it equals the median of
    the whole curve within the bar.

    The widths are measured above the running median, so they are
    narrower than the full width of a peak sitting on a slope.

    Fails where a peak is about as wide as the window: the median then
    follows part of it, and its top stands out with a width well below
    its FWHM. Overlapping peaks of similar width, carried by a wider
    feature, each stand out by their core only.

    """
    n = len(z)
    half_bar = int(np.ceil(_FWHM_TO_HALF_PEAK * width))
    lo, hi = max(apex - half_bar, 0), min(apex + half_bar, n - 1)
    if hi - lo < 3:
        return np.array([], int), np.array([], float)
    window = max(3, int(np.ceil(width * _STAND_OUT_WINDOW)) | 1)
    pad = window // 2
    a, b = max(lo - pad, 0), min(hi + pad, n - 1)
    median = median_filter(z[a:b + 1], size=window, mode='nearest')
    residual = z[lo:hi + 1] - median[lo - a:hi - a + 1]
    apexes, widths = peaks_params(residual, **peak_kw)
    return np.asarray(apexes, int) + lo, np.asarray(widths, float)


def _host_search(z: np.ndarray, peaks: np.ndarray, widths: np.ndarray,
                 peak_kw: dict) -> tuple[np.ndarray, np.ndarray]:
    """
    Replace each host by the peaks standing out of it.

    A host is a feature out of which a peak other than its own top
    stands out, see `_stand_out`: a hump of the baseline, or a wide
    feature, carrying narrower peaks. Everything standing out of a host
    is kept as a peak, its top included, with the width it has above
    the running median. A feature out of which nothing else stands out
    is kept as it is.

    Parameters
    ----------
    z : numpy.ndarray, shape (N,)
        The trend-filtered curve the features were found on.
    peaks : numpy.ndarray of int, shape (M,)
        Apexes of the features, sorted.
    widths : numpy.ndarray of float, shape (M,)
        Their FWHM, in samples.
    peak_kw : dict
        Keywords of `peaks_params`, the ones of the detection.

    Returns
    -------
    peaks : numpy.ndarray of int
        Apexes of the peaks kept, sorted.
    widths : numpy.ndarray of float
        Their FWHM, in samples.

    Notes
    -----
    A peak found twice, see `_same_peak`, is kept once. When one of the
    two stands out of a host, the narrower width is kept, since what
    stands out of a host is the peak.

    Fails on a hump with nothing on top, which keeps its region; on a
    hump whose top is found but whose peaks are missed by the detection,
    which is not a host; and on a narrow peak sitting on the top of a
    hump, see `_same_peak`. A wide analyte peak with a narrower
    neighbour inside its bar is a host too, and its region can shrink
    off its own apex. The widths measured above the running median can
    make regions too thin, on breakthrough features and on overlapping
    peaks carried by a wider feature. On the synthetic benchmark of #31,
    34 of 4579 true peaks get a thinner region and 6 lose theirs.

    """
    kept_p: list[int] = []
    kept_w: list[float] = []
    for apex, width in zip(peaks.tolist(), widths.tolist()):
        out_p, out_w = _stand_out(z, apex, width, peak_kw)
        host = any(not _same_peak(q, v, apex, width)
                   for q, v in zip(out_p.tolist(), out_w.tolist()))
        found = (zip(out_p.tolist(), out_w.tolist()) if host
                 else [(apex, width)])
        for q, v in found:
            same = [j for j, o in enumerate(kept_p)
                    if _same_peak(q, v, o, kept_w[j])]
            if not same:
                kept_p.append(q)
                kept_w.append(v)
            elif host:
                kept_w[same[0]] = min(kept_w[same[0]], v)
    order = np.argsort(kept_p, kind='stable')
    return (np.asarray(kept_p, int)[order],
            np.asarray(kept_w, float)[order])


def _relevant_regions(
    s: np.ndarray
) -> tuple[np.ndarray | None, np.ndarray, int]:
    """
    Locate the peaks and the useful extent of the signal.

    Finds the peaks in a smoothed copy of the signal, replaces each
    feature carrying narrower peaks by those peaks (see `_host_search`),
    brackets every peak but the narrowest with a window reaching
    `_FWHM_TO_HALF_PEAK` (0.85) of that peak's FWHM on each side of its
    apex, and merges brackets that overlap. The 0.85 is half of the
    width that holds about 95% of a Gaussian peak, 1.70 FWHM. A region
    that starts at the first sample is dropped. The regions and their
    decimation factors control the per-region stiffness of
    ``_custom_beads``; `scut` truncates the signal past the last peak so
    the autocorrelation is not diluted by an empty tail.

    Parameters
    ----------
    s : array-like, shape (N,)
        The y-values of the signal.

    Returns
    -------
    peak_regions : array-like, shape (M,2), or None
        Start and stop indices of each region holding a peak, as
        ``data[start:stop]``, within ``[1, scut - 1]``. `None` when
        there is no peak, only one, or when every region starts at the
        first sample.
    sampling : array-like of shape (M,)
        Decimation factor for each region: one point in every
        `sampling` is kept when the baseline is fitted, which stiffens
        the fit there. ``[1]`` when there are no regions, which keeps
        every point and makes ``_custom_beads`` equivalent to
        ``_beads``.
    scut : int
        Exclusive bound of the useful extent: the sweep runs on
        ``s[:scut]``. Equals ``len(s)`` when the last peak leaves no
        room after it.

    Raises
    ------
    ValueError
        If no window of the signal is free of peaks, see `noise_level`.

    Notes
    -----
    A peak has to stand out by `_MIN_PROM_NOISE` times the noise. A
    negative peak gives no region.

    The smoothed copy is the l1 trend filter of the signal, whose
    strength is `_TREND_LAM_NOISE` times the noise. See
    `l1_trend_filter`.

    Fails where the noise is slower than the windows of `noise_level`:
    the noise estimate is then too small, and a bump of slow noise is
    admitted as a peak. Since `scut` follows the last admitted feature,
    such a bump near the tail extends the swept region. A signal whose
    noise is zero is not smoothed, and any bump at least `_MIN_WIDTH`
    samples wide is a peak.

    A hump of the baseline carrying peaks loses its region to the peaks
    on it, see `_host_search`, but a hump with nothing on top keeps its
    region. The bump some detectors give at the start of a record loses
    its region with the rule on the first sample, and so does a real
    peak whose region reaches the first sample. See GitHub issue #31.

    Widths are measured at half prominence, the default of scipy, or
    above the running median for a peak standing out of a host. They
    set the 0.85 buffer, the decimation and `scut`. A peak standing out
    of a host is narrower than the feature it replaces, so `scut` can
    come earlier, inside the tail of the last peak.

    """
    noise = noise_level(s, min_run=_MIN_WIDTH)
    z = l1_trend_filter(s, _TREND_LAM_NOISE * noise, noise)
    # A feature carrying taller peaks is structure, not a peak: the
    # peaks on it are what define the region.
    peak_kw = dict(width=_MIN_WIDTH, rel_prom_p=0.,
                   min_prom=_MIN_PROM_NOISE * noise, drop_enclosing=True,
                   negative=False)
    rel_peaks, rel_widths = peaks_params(z, **peak_kw)

    # No peak at all: fall back to the documented degraded mode (no
    # peak regions, uniform sampling and no truncation) instead of
    # crashing on the empty array below.
    if len(rel_peaks) == 0:
        return None, np.array([1]), len(s)
    # A feature carrying narrower peaks is a host: the peaks standing
    # out of it define the regions.
    rel_peaks, rel_widths = _host_search(z, rel_peaks, rel_widths, peak_kw)
    ratio_w = rel_widths/np.min(rel_widths)

    # Peak full width: assuming that `rel_widths` is the FWHM and that
    # the peak is Gaussian, `buffer` is half of the full peak width.
    buffer = np.ceil(_FWHM_TO_HALF_PEAK * rel_widths).astype(int)
    left_lim = rel_peaks - buffer
    right_lim = rel_peaks + buffer
    full_widths = np.array([left_lim,right_lim]).T

    # Signal cutoff
    arg_last_peak = rel_peaks.argmax()
    pos_last_peak = rel_peaks[arg_last_peak]
    buffer_last_peak = int(np.ceil(2*rel_widths)[arg_last_peak])
    scut = min(len(s), pos_last_peak + buffer_last_peak)

    # Peak regions and sampling
    large_peaks = full_widths[ratio_w > 1]      # Ignore the narrowest peak
    peak_regions = np.asarray(merge_intervals(large_peaks)).reshape(-1, 2)
    # A region has to lie within the part of the signal that the sweep
    # fits, and its values must be less than `scut`.
    peak_regions = np.clip(peak_regions, 0, scut - 1)
    # Drop a region that starts at the first sample: most often the bump
    # some detectors give there, or a hump of the baseline, but a real
    # peak there is dropped too (#31).
    peak_regions = peak_regions[peak_regions[:, 0] > 0]
    if len(peak_regions) == 0:
        return None, np.array([1]), scut
    # The region width covers 2×buffer per peak (= 2 × 0.85 × FWHM),
    # so dividing by 2 converts it to buffer units. Combined with the
    # division by rel_widths (FWHM), an isolated peak yields sampling≈1
    # (keep all points). Without the /2, sampling would be ≈2, making
    # the baseline unnecessarily stiff for isolated peaks.
    sampling = np.ceil((peak_regions[:,1]-peak_regions[:,0])/2
                       /np.min(rel_widths)).astype(int)
    return peak_regions, sampling, scut

def _log_transform(s: np.ndarray, epsilon: float = 1) -> np.ndarray:
    """
    Log transformation applied before the BEADS fit.

    ``log10(s - min(s) + epsilon)``, Navarro-Huerta et al. [1] Eq. (8).
    Their §3.3.2 introduces it to compress the dynamic range: a
    chromatogram with peaks of very different height makes BEADS return
    a baseline that ripples under the tall ones, and the transform
    removes those ripples.

    Parameters
    ----------
    s : array-like, shape (N,)
        The y-values of the signal to transform.
    epsilon : float, optional
        An arbitrary positive offset. The larger the offset, the less
        aggressive the pre-treatment. Default is 1 (see Notes).

    Returns
    -------
    log_s : numpy.ndarray
        The log transformed data.

    Notes
    -----
    Navarro-Huerta et al. [1] §3.3.2 give two reasons for
    ``epsilon = 1``: it suits signals whose maxima reach 500 to 10,000,
    and it sends the minimum of the signal to zero, since
    ``log10(1) = 0``. They apply it unchanged to every chromatogram
    they show, from the 60 A.U. of their Fig. 8 to the 2100 of their
    Fig. 6c.

    The offset behaves the same way at every scale. The local gain of
    the transform is ``1 / ((u + epsilon) ln 10)`` with
    ``u = s - min(s)``, so a signal of span ``S`` is compressed by
    ``(S + epsilon) / epsilon`` between its bottom and its top. Tall
    peaks are therefore compressed far more than small ones, and the
    ratio shrinks with the span, so a short signal is treated more
    gently than a tall one.

    ``epsilon`` has to be positive: at zero the minimum of the signal
    maps to negative infinity.

    Under the auto-scaled ``lam_d`` the penalty terms are
    scale-invariant while the data-fidelity term is not, so the base of
    the logarithm sets the balance between them.

    References
    ----------
    [1] Navarro-Huerta, J.A., et al. Assisted baseline subtraction in complex
        chromatograms using the BEADS algorithm. Journal of Chromatography A,
        2017, 1507, 1-10. https://doi.org/10.1016/j.chroma.2017.05.057.

    """
    log_s = np.log10(s - np.min(s) + epsilon)
    return log_s

def _beads(baseline_fitter: Baseline, s: np.ndarray,
           freq_cutoff: float = 0.005, asymmetry: float = 1.0,
           fit_parabola: bool = True, alpha: float = 1.0,
           parabola_len: int = 3
           ) -> tuple[np.ndarray, dict]:
    r"""
    Wrap ``pybaselines.Baseline.beads``.

    Parameters
    ----------
    baseline_fitter : pybaselines.Baseline
        The fitter, already built on the x-values of the signal.
    s : array-like, shape (N,)
        The signal to fit.
    freq_cutoff : float, optional
        Boundary between the baseline and the peaks plus noise, in
        cycles per sample. BEADS is a high-pass filter, so what falls
        below `freq_cutoff` becomes the baseline and what passes
        becomes the sparse signal; raising it lets the baseline follow
        faster structure. Default is 0.005, pybaselines' own, and in
        production this is the value `auto_beads` selects rather than
        one taken from here.
    asymmetry : float, optional
        Price of a negative excursion against a positive one in the
        BEADS cost. Default is 1.0, the one deliberate departure from
        pybaselines, which ships 6.0: these signals carry a genuine
        negative peak in the dead-time artefact, so the two directions
        are priced alike.
    fit_parabola : bool, optional
        Subtract a parabola through the endpoints before fitting, so
        the signal starts and ends near zero. Default is True,
        pybaselines' own.
    alpha : float, optional
        Scales all three sparsity penalties through
        ``lam_d = alpha / ||z^(d)||_1``. Default is 1.0, pybaselines'
        own; the form is Ning et al. (2014) §5.1.
    parabola_len : int, optional
        Window at each end used to reject an outlying endpoint before
        the parabola is built. Default is 3, pybaselines' own.

    Returns
    -------
    bl : numpy.ndarray, shape (N,)
        The fitted baseline.
    params : dict
        The parameter dictionary pybaselines returns. Its ``signal``
        key holds the denoised reconstruction.

    See Also
    --------
    auto_beads : selects `freq_cutoff` instead of taking it.

    """
    bl, params = baseline_fitter.beads(
            s,
            freq_cutoff=freq_cutoff,
            fit_parabola=fit_parabola,
            asymmetry=asymmetry,
            alpha=alpha,
            parabola_len=parabola_len
            )
    return bl, params

def _custom_beads(baseline_fitter: Baseline, s: np.ndarray,
                  regions: tuple | np.ndarray | None = None,
                  sampling: int | np.ndarray | None = None,
                  freq_cutoff: float = 0.005, asymmetry: float = 1.0,
                  fit_parabola: bool = True, alpha: float = 1.0,
                  parabola_len: int = 3
                  ) -> tuple[np.ndarray, dict]:
    """Customized BEADS with per-region stiffness control.

    Extends `_beads` by splitting the signal into regions, each fitted
    on a decimated subset of its points, which stiffens the baseline
    there. The decimated fit is interpolated back to full resolution by
    pybaselines' ``custom_bc``.

    Parameters
    ----------
    baseline_fitter : pybaselines.Baseline
        The fitter, already built on the x-values of the signal.
    s : array-like, shape (N,)
        The signal to fit.
    regions : array-like, shape (M,2), optional
        Start and stop indices for each region containing a relevant
        peak, as ``data[start:stop]``. If `None` (default), uses all
        points.
    sampling : int or array-like, optional
        Decimation step for each region in `regions`: one point in
        every `sampling` is kept when the baseline is fitted. Default
        1, which keeps every point.
    freq_cutoff, asymmetry, fit_parabola, alpha, parabola_len : optional
        The BEADS settings, passed through unchanged. See `_beads` for
        what each controls and where its default comes from.

    Returns
    -------
    bl : numpy.ndarray, shape (N,)
        The calculated baseline.
    params : dict
        The BEADS parameter dictionary, with ``signal`` rebuilt here;
        see Notes.

    Notes
    -----
    ``custom_bc`` returns only a baseline, so ``params["signal"]`` is
    rebuilt here as ``s - bl - noise``, with the noise interpolated from
    the reduced grid. Since points are dropped only inside `regions`,
    that noise estimate is exact outside them and a straight line
    through bin averages within them. ``params["signal"]`` is therefore
    a denoised signal whose region interiors keep their point-to-point
    noise, and it equals neither a uniformly denoised residual nor
    ``s - bl``.

    On raw signals the gap between the two is the BEADS noise, largest
    where there are no regions and so no binning at all. Choosing
    between them is a choice about whether to show the noise floor.

    The two paths give the identical baseline whenever `sampling` is all
    ones, which holds when every peak is within about 1.18 times the
    width of the narrowest. See ``_relevant_regions``.

    """
    if regions is None:
        regions = ((None, None),)
    if sampling is None:
        sampling = 1

    beads_kwargs = {'freq_cutoff': freq_cutoff,
                    'fit_parabola': fit_parabola,
                    'asymmetry': asymmetry,
                    'alpha': alpha,
                    'parabola_len': parabola_len
                    }

    bl, params = baseline_fitter.custom_bc(
            s,
            method="beads",
            regions=regions,
            sampling=sampling,
            lam=None,
            method_kwargs=beads_kwargs
            )

    noise_fit = (params['y_fit'] - params['baseline_fit']
                 - params['method_params']['signal'])
    params['noise'] = np.interp(baseline_fitter.x, params['x_fit'], noise_fit)
    params['signal'] = s - bl - params['noise']
    return bl, params

def _r2(
    algo: Callable[..., tuple[np.ndarray, dict]],
    baseline_fitter: Baseline, y: np.ndarray,
    p: float, param: str = "freq_cutoff", **kwargs
) -> float:
    """
    Autocorrelation of the baseline-corrected signal at one parameter.

    Fits a baseline with `algo` at ``param = p`` and returns
    ``r2 = ((2 - DW)/2)**2``, with `DW` the Durbin-Watson statistic of
    ``y - b``. Sweeping `p` over a grid gives the curve the cutoff is
    selected from.

    Parameters
    ----------
    algo : Callable
       The callable method corresponding to the input string.
    baseline_fitter : `Baseline` object
        Contains the x-values of the signal to baseline correct and all
        available baseline correction algorithms in pybaselines.
    y : array-like, shape (N,)
        The y-values of the signal.
    p : float
        Value of `param` at which r2 is evaluated.
    param : str, optional
        Label of the parameter to correlate with the value of r2. Default is
        "freq_cutoff".
    **kwargs
        Forwarded to `algo`, with `param` set to `p` among them.

    Returns
    -------
    r2 : float
        The autocorrelation of the baseline corrected signal for `param`=`p`.

    Notes
    -----
    The statistic runs on ``y - b``, the sparse chromatogram plus the
    noise, which is Navarro-Huerta et al. [1] Eq. (13), the quantity
    they monitor in §3.4. The subtraction happens in the log domain,
    since `y` arrives log-transformed; their Eq. (12) back-transforms
    the corrected signal to the original scale for the output. They
    read the cutoff off the log-domain plot by eye, which fixes their
    domain without testing it, so whether the statistic behaves
    differently on the back-transformed signal is unverified. The noise
    has to stay in. ``r2`` is a whiteness
    test, and the plateau structure exists because a good cutoff leaves
    the correlated peaks in the corrected signal while an excessive one
    leaves white noise behind, so the noise is the floor the drop is
    measured against.

    Taking the baseline as the only output used here also makes the
    quantity identical on the ``beads`` and ``custom_beads`` paths, so
    their curves can be compared.

    The statistic is a sum of squared differences between neighbouring
    points, so it is dominated by any small patch of un-subtracted noise
    once the sparse component is small. That is why the denoised
    ``params["signal"]`` is unusable here: on the ``custom_beads`` path
    its noise term is interpolated from the reduced grid, leaving raw
    point-to-point noise on the region interiors.

    References
    ----------
    [1] Navarro-Huerta, J.A., et al. Assisted baseline subtraction in
        complex chromatograms using the BEADS algorithm. Journal of
        Chromatography A, 2017, 1507, 1-10, §3.4 Eq. (13).

    """
    r2, _, _ = _r2_and_baseline(algo, baseline_fitter, y, p, param=param,
                                **kwargs)
    return r2


def _r2_and_baseline(
    algo: Callable[..., tuple[np.ndarray, dict]],
    baseline_fitter: Baseline, y: np.ndarray,
    p: float, param: str = "freq_cutoff", **kwargs
) -> tuple[float, np.ndarray]:
    """
    Evaluate `_r2` and also return the fitted baseline.

    The baseline is computed anyway to form ``y - baseline``; returning
    it lets the sweep measure how much it moves between adjacent
    parameter values (see `_sensitivity_curve`) at no extra fit.

    Parameters
    ----------
    algo : Callable
        ``_beads`` or ``_custom_beads``.
    baseline_fitter : `Baseline` object
        Carries the x-values and the pybaselines algorithms.
    y : array-like, shape (N,)
        The y-values of the signal, already log-transformed and
        truncated.
    p : float
        Value of `param` at which to fit.
    param : str, optional
        Name of the swept parameter. Default is "freq_cutoff".
    **kwargs
        Passed through to `algo`.

    Returns
    -------
    r2 : float
        Autocorrelation of ``y - baseline``.
    dw : float
        The Durbin-Watson statistic of ``y - baseline``. Returned
        because ``r2`` is a square and loses the sign of the
        correlation: ``r = 1 - dw/2``, and ``dw > 2`` marks a residual
        that alternates sign point to point, which is the baseline
        tracking the noise rather than the fit improving.
    baseline : numpy.ndarray, shape (N,)
        The fitted baseline.

    Notes
    -----
    The autocorrelation is taken on ``y - baseline``, which is not
    centred on zero, so it carries the assumption `_durbin_watson`
    documents: an offset between the fit and the noise reads as
    correlated structure.

    """
    kwargs[param] = p
    baseline, _ = algo(baseline_fitter, y, **kwargs)
    resid = y - baseline
    dw = _durbin_watson(resid)
    return ((2.0 - dw) ** 2) / 4.0, dw, baseline


def _sensitivity_curve(steps: np.ndarray, param_range: np.ndarray,
                     signal_range: float) -> np.ndarray:
    """
    Baseline-sensitivity curve from the step-to-step baseline changes.

    ``steps[i]`` is the rms change of the baseline from ``param_range``
    ``[i-1]`` to ``[i]`` (``steps[0] = 0``). Dividing by the signal
    range and by the log-frequency spacing makes it scale-free: the rms
    baseline change per decade of cutoff frequency, relative to the
    signal. It runs large and erratic where the fit is unstable, which
    Navarro-Huerta et al. (2017) §3.1(iv) report at low frequencies, and
    settles where the fit becomes reliable.

    Parameters
    ----------
    steps : array-like, shape (M,)
        Rms baseline change between adjacent grid points, ``steps[0]``
        being 0.
    param_range : array-like, shape (M,)
        The swept parameter values, geometrically spaced.
    signal_range : float
        Peak-to-peak range of the signal, used to make `steps`
        dimensionless.

    Returns
    -------
    sensitivity : numpy.ndarray, shape (M,)
        Rms baseline change per decade, relative to the signal range.

    Notes
    -----
    This is the quasi-optimality functional of Bauer and Kindermann
    [1]_. Their Definition 1.1 Eq. (6) minimises
    ``||x_n - x_{n+1}||``, which is `steps`; their continuous Eq. (7)
    minimises ``||a dx/da||``, the change per unit log-parameter, which
    is what dividing by `dlog` produces. They note that discretising
    (7) on a uniform grid returns (6), and this grid is uniform in log,
    so the two agree up to the constant spacing. Dividing further by
    `signal_range` is a positive per-signal constant, so an argmin over
    this curve is an argmin of their criterion.

    **``sensitivity[0]`` is zero by construction**, the first grid
    point having no predecessor, so it is the global minimum of the
    curve whatever the signal does. An argmin over the whole support
    lands there and must be restricted to the range of interest.

    `signal_range` and the log spacing are both floored at 1e-12, so a
    constant signal gives a curve of zeros.

    References
    ----------
    .. [1] Bauer, F. and Kindermann, S. The quasi-optimality criterion
       for classical inverse problems. *Inverse Problems* **24**,
       035002 (2008), Definition 1.1.

    """
    S = np.zeros_like(steps, dtype=float)
    denom = max(float(signal_range), 1e-12)
    dlog = np.abs(np.diff(np.log10(param_range)))
    S[1:] = steps[1:] / denom / np.maximum(dlog, 1e-12)
    return S


def _r2_chunk(args: tuple) -> tuple[list[float], np.ndarray,
                                    np.ndarray, np.ndarray]:
    """
    Evaluate `_r2` on a chunk of parameter values (worker helper).

    Module-level function so that it can be pickled by the process pool
    used in ``_r2_array``.

    Parameters
    ----------
    args : tuple
        The payload ``(algo, baseline_fitter, signal, chunk, param,
        kwargs)`` where `chunk` is the sub-array of parameter values to
        evaluate; the other elements are as in ``_r2``.

    Returns
    -------
    r2_values : list of float
        The r2 value for each parameter in `chunk`, in order.
    dw_values : list of float
        The Durbin-Watson statistic for each parameter in `chunk`, which
        carries the sign `r2` squares away.
    steps : numpy.ndarray, shape (len(chunk),)
        The rms baseline change between consecutive parameters *within*
        the chunk. ``steps[0]`` is 0 (the seam to the previous chunk is
        stitched by the caller from the edge baselines below).
    first_baseline, last_baseline : numpy.ndarray, shape (N,)
        The baselines at the two ends of the chunk, so the caller can
        compute the step across the chunk seam.

    Notes
    -----
    `steps` is the only output that is not a per-point quantity: it
    depends on the neighbour, which is why the two edge baselines are
    returned and why the caller stitches each seam. Splitting the range
    and stitching it back gives the same `steps` array as sweeping it
    whole, so the worker count does not enter the swept curves and need
    not enter the cache key.

    A chunk of one parameter yields ``steps == [0]`` with identical
    first and last baselines, so its whole contribution comes from the
    seams the caller builds.

    """
    algo, baseline_fitter, signal, chunk, param, kwargs = args
    r2_values, dw_values = [], []
    prev = None
    steps = np.zeros(len(chunk))
    first = last = None
    for i, p in enumerate(chunk):
        r2, dw, b = _r2_and_baseline(algo, baseline_fitter, signal, p,
                                     param=param, **kwargs)
        r2_values.append(r2)
        dw_values.append(dw)
        if i == 0:
            first = b
        else:
            steps[i] = np.sqrt(np.mean((b - prev) ** 2))
        prev = b
    last = prev
    return r2_values, dw_values, steps, first, last

def _r2_array(
    algo: Callable[..., tuple[np.ndarray, dict]],
    baseline_fitter: Baseline,
    signal: np.ndarray, param_range: np.ndarray,
    param: str = "freq_cutoff", workers: int = 1,
    return_sensitivity: bool = False, return_dw: bool = False, **kwargs
) -> np.ndarray | tuple[np.ndarray, ...]:
    """
    Sweep `r2` over a range of values of one algorithm parameter.

    Evaluates `_r2` at every point of `param_range`, holding everything
    else fixed. `param` names the keyword that is varied; in production
    it is the BEADS cutoff frequency and the resulting curve is what
    the cutoff is selected from.

    The M evaluations are independent and the sweep dominates the
    runtime of anything built on it, so they can be distributed over a
    pool of worker processes. The fits hold the GIL, so the pool is of
    processes. The parameter range is split into contiguous chunks,
    eight per worker, keeping the inter-process overhead small next to
    the fits.

    The baseline-sensitivity curve (`_sensitivity_curve`) is computed
    alongside r2 from the same fits, at no extra baseline fit; it is
    returned only when `return_sensitivity` is set.

    Parameters
    ----------
    algo : Callable
        The baseline algorithm to sweep, ``_beads`` or
        ``_custom_beads``.
    baseline_fitter : `Baseline` object
        Contains the x-values of the signal to baseline correct and all
        available baseline correction algorithms in pybaselines.
    signal : array-like, shape (N,)
        The y-values of the signal.
    param_range : array-like, shape (M,)
        Range of values taken by `param` and at which r2 is evaluated.
    param : str, optional
        Label of the parameter to correlate with the value of r2. Default is
        "freq_cutoff".
    workers : int, optional
        Number of worker processes used to parallelize the sweep.
        Default is 1, which keeps the evaluation serial in the current
        process.
    return_sensitivity : bool, optional
        If True, append the baseline-sensitivity curve to the result.
        Default False.
    return_dw : bool, optional
        If True, append the Durbin-Watson array to the result. Default
        False.
    **kwargs
        Forwarded to `algo` at every point of the sweep.

    Returns
    -------
    result : numpy.ndarray or tuple of numpy.ndarray
        The array of r2 alone when both flags are False, otherwise a
        tuple holding it followed by the Durbin-Watson array if
        `return_dw` and the sensitivity curve if `return_sensitivity`,
        in that order. All have shape (M,).

    Notes
    -----
    Chunks are contiguous slices, so every step inside a chunk is exact
    and only the seams are stitched, from the edge baselines each
    worker returns. The result is independent of `workers`.

    Each worker receives the signal and the fitter by pickling, so
    memory grows with the pool size while the work per point stays the
    same. The eight chunks per worker balance fits whose cost varies
    across the range; the number itself is a convention.

    `signal_range` is the peak-to-peak of `signal` and is floored at
    1e-12 inside `_sensitivity_curve`, so a constant signal yields a
    sensitivity curve of zeros.

    """
    signal_range = float(np.max(signal) - np.min(signal))
    vdw = np.empty(len(param_range))
    if workers is None or workers <= 1:
        vr2 = np.empty(len(param_range))
        steps = np.zeros(len(param_range))
        prev = None
        for i, p in enumerate(param_range):
            vr2[i], vdw[i], b = _r2_and_baseline(
                algo, baseline_fitter, signal, p, param=param, **kwargs)
            if prev is not None:
                steps[i] = np.sqrt(np.mean((b - prev) ** 2))
            prev = b
    else:
        # Several chunks per worker to balance the varying cost of the fits.
        # Chunks are contiguous slices, so the step within a chunk is exact
        # and only the chunk seams need stitching from the edge baselines.
        n_chunks = min(len(param_range), workers * 8)
        chunks = [c for c in np.array_split(param_range, n_chunks) if len(c)]
        payloads = [
            (algo, baseline_fitter, signal, chunk, param, kwargs)
            for chunk in chunks
        ]
        with ProcessPoolExecutor(max_workers=workers) as executor:
            results = list(executor.map(_r2_chunk, payloads))
        vr2 = np.array([r2 for r2s, _, _, _, _ in results for r2 in r2s])
        vdw = np.array([dw for _, dws, _, _, _ in results for dw in dws])
        steps = np.zeros(len(param_range))
        i = 0
        prev_last = None
        for r2s, _, chunk_steps, first, last in results:
            m = len(r2s)
            if prev_last is not None:            # seam to previous chunk
                steps[i] = np.sqrt(np.mean((first - prev_last) ** 2))
            steps[i + 1:i + m] = chunk_steps[1:]
            prev_last = last
            i += m
    out = (vr2,)
    if return_dw:
        out += (vdw,)
    if return_sensitivity:
        out += (_sensitivity_curve(steps, param_range, signal_range),)
    return out[0] if len(out) == 1 else out

def _r2_cache_key(algo: Callable[..., tuple[np.ndarray, dict]],
                  signal: np.ndarray, param_range: np.ndarray,
                  param: str, kwargs: dict) -> str:
    """
    Compute the cache key identifying an autocorrelation curve.

    The key is a hash of every input that determines the curve: the
    (log-transformed, truncated) signal values, the parameter range,
    the baseline algorithm, the correlated parameter and the keyword
    arguments passed to the algorithm. Array-valued keyword arguments
    (e.g. `regions` and `sampling` for ``_custom_beads``) are hashed
    from their raw bytes.

    Parameters
    ----------
    algo : Callable
        The callable method used for the baseline correction.
    signal : array-like, shape (N,)
        The y-values of the signal.
    param_range : array-like, shape (M,)
        Range of values taken by `param`.
    param : str
        Label of the parameter to correlate with the value of r2.
    kwargs : dict
        Additional keyword arguments passed to `algo`.

    Returns
    -------
    key : str
        The hexadecimal digest identifying the curve.

    Notes
    -----
    Two hand-bumped tokens are hashed alongside the inputs so that a
    change in what the curve *means* invalidates it: `_R2_CHANNEL` for
    the quantity `_r2` correlates, and `_SENSITIVITY_VERSION` for the
    sensitivity array stored beside it.

    **No library version enters the key.** The curve depends on the
    pybaselines build that fits the baselines and on the numpy and
    scipy beneath it, none of which is hashed, so an entry computed
    under one build is served unchanged under another.

    A key is a statement that two curves are the same, so it can only
    be as trustworthy as the inputs it names. Anything that changes the
    curve without changing a hashed input is invisible to it.

    """
    sha = hashlib.sha1()
    # Identifies the quantity `_r2` correlates, not just its inputs.
    # Changing the channel changes every curve while leaving the inputs
    # untouched, so without this token the cache would keep serving
    # curves computed on the previous definition. Bump it whenever the
    # definition of `y_corr` in `_r2` changes.
    sha.update(_R2_CHANNEL.encode())
    sha.update(_SENSITIVITY_VERSION.encode())
    # Both float arrays are hashed at reduced precision, NOT from their
    # float64 bytes, because neither is bit-reproducible across numpy
    # versions and platforms:
    #
    # - `np.geomspace`: between this machine and the cluster, 48 of the
    #   1000 grid values differed in their last bit (max relative
    #   difference 2.2e-16, one ulp);
    # - the signal, which reaches this function as
    #   `log10(s - min(s) + eps)`. The subtraction is exact, but
    #   `np.log10` is not identical across libm implementations.
    #
    # Either was enough to change the digest completely, so a cache
    # filled on one machine was never reused on the other and the
    # sweep, which is 99.9% of the cost of the selection, was silently paid
    # twice. Quantising only the grid (the first attempt) left the
    # signal free to break the key on its own.
    #
    # float32 has ~7 significant digits, far coarser than the ulp noise
    # and far finer than any distinction that matters here: adjacent
    # points of the production grid differ by ~1.1%, and two
    # chromatograms identical to 7 significant digits at every point
    # are the same measurement. The lengths are hashed explicitly so a
    # different `scut` can never collide. The residual risk is a value
    # sitting within 1 ulp of a float32 rounding boundary (~4e-9 per
    # value), and its consequence is a cache miss and a recomputation,
    # never a wrong curve.
    sha.update(str(len(signal)).encode())
    sha.update(np.ascontiguousarray(signal, dtype=np.float32).tobytes())
    sha.update(str(len(param_range)).encode())
    sha.update(np.ascontiguousarray(param_range, dtype=np.float32).tobytes())
    sha.update(algo.__name__.encode())
    sha.update(param.encode())
    for name in sorted(kwargs):
        value = kwargs[name]
        sha.update(name.encode())
        if isinstance(value, np.ndarray):
            sha.update(str(value.shape).encode())
            sha.update(np.ascontiguousarray(value).tobytes())
        else:
            sha.update(repr(value).encode())
    key = sha.hexdigest()[:12]
    return key

def _r2_array_cached(
    algo: Callable[..., tuple[np.ndarray, dict]],
    baseline_fitter: Baseline,
    signal: np.ndarray, param_range: np.ndarray,
    param: str = "freq_cutoff", cache_dir: str | None = None,
    path: str = "./file.txt", workers: int = 1,
    return_sensitivity: bool = False, return_dw: bool = False, **kwargs
) -> np.ndarray | tuple[np.ndarray, ...]:
    """
    Compute the array of `r2` with an optional on-disk cache.

    The sweep is by far the most expensive step of anything built on
    the curve (seconds to minutes per signal), while the downstream
    plateau detection runs in milliseconds. Caching the curve to a
    ``.npz`` file therefore allows iterating on the plateau detection
    over a whole dataset in seconds instead of recomputing every BEADS
    sweep. The cache file name
    combines the stem of `path` with a hash of every input that
    determines the curve, so modified inputs miss.

    **A miss deletes every existing entry of the same stem before the
    new curve is written.** That keeps the directory at one ``.npz`` of
    roughly 16 kB per signal, and it means a run pointed at an existing
    cache destroys the curves it is replacing before the replacements
    are known good. Regeneration writes to a new directory.

    Parameters
    ----------
    algo : Callable
        The baseline algorithm to sweep, ``_beads`` or
        ``_custom_beads``.
    baseline_fitter : `Baseline` object
        Contains the x-values of the signal to baseline correct and all
        available baseline correction algorithms in pybaselines.
    signal : array-like, shape (N,)
        The y-values of the signal.
    param_range : array-like, shape (M,)
        Range of values taken by `param` and at which r2 is evaluated.
    param : str, optional
        Label of the parameter to correlate with the value of r2.
        Default is "freq_cutoff".
    cache_dir : str, optional
        Directory where the curves are cached. Default is None, which
        skips the cache and sweeps every call.
    path : str, optional
        Path of the data file, used to name the cache file. Default is
        "./file.txt". Two signals sharing a stem share a cache slot and
        evict one another.
    workers : int, optional
        Number of worker processes used to parallelize the sweep on a
        cache miss (see ``_r2_array``). Does not affect the cache key,
        since it changes who computes the curve, not the curve itself.
        Default is 1 (serial).
    return_sensitivity : bool, optional
        If True, append the baseline-sensitivity curve to the result.
        Default False.
    return_dw : bool, optional
        If True, append the Durbin-Watson array to the result. A cached
        entry written before ``dw_val`` existed cannot satisfy this and
        is recomputed. Default False.
    **kwargs
        Forwarded to `algo` through ``_r2_array``, and hashed into the
        cache key, so changing any of them misses.

    Returns
    -------
    result : numpy.ndarray or tuple of numpy.ndarray
        The array of r2 alone when both flags are False, otherwise a
        tuple holding it followed by the Durbin-Watson array if
        `return_dw` and the sensitivity curve if `return_sensitivity`,
        in that order. All have shape (M,).

    """
    def _out(vr2, vdw, stab):
        """Shape the result according to the two return flags."""
        out = (vr2,)
        if return_dw:
            out += (vdw,)
        if return_sensitivity:
            out += (stab,)
        return out[0] if len(out) == 1 else out

    if cache_dir is None:
        vr2, vdw, stab = _r2_array(algo, baseline_fitter, signal,
                                   param_range, param=param,
                                   workers=workers, return_dw=True,
                                   return_sensitivity=True, **kwargs)
        return _out(vr2, vdw, stab)

    key = _r2_cache_key(algo, signal, param_range, param, kwargs)
    stem = os.path.splitext(os.path.basename(path))[0]
    cache_file = os.path.join(cache_dir, f"{stem}__r2__{key}.npz")

    if os.path.isfile(cache_file):
        with np.load(cache_file) as data:
            vr2 = data["r2_val"]
            stab = data["sensitivity"]
            # `dw_val` was added after the first caches were written.
            # The channel token below makes those entries miss, so a
            # file without it can only come from a cache written by
            # hand; recompute rather than guess a sign.
            vdw = data["dw_val"] if "dw_val" in data.files else None
        if vdw is not None or not return_dw:
            logger.info(f"{'r2 cache:':<20}loaded {cache_file}")
            return _out(vr2, vdw, stab)

    vr2, vdw, stab = _r2_array(algo, baseline_fitter, signal, param_range,
                               param=param, workers=workers, return_dw=True,
                               return_sensitivity=True, **kwargs)
    os.makedirs(cache_dir, exist_ok=True)
    # Keep at most one cached curve per data file: a new write replaces
    # any entry of the same stem computed from other inputs, so stale
    # files cannot accumulate in the cache directory.
    prefix = f"{stem}__r2__"
    for name in os.listdir(cache_dir):
        if name.startswith(prefix) and name.endswith(".npz"):
            os.remove(os.path.join(cache_dir, name))
    np.savez(cache_file, fcut_range=param_range, r2_val=vr2, dw_val=vdw,
             sensitivity=stab)
    logger.info(f"{'r2 cache:':<20}saved {cache_file}")
    return _out(vr2, vdw, stab)

def _fcutoff(s: np.ndarray, x: np.ndarray, scut: int,
            num: int = 1000,
            method: str = "custom_beads", param: str = "freq_cutoff",
            cache_dir: str | None = None, path: str = "./file.txt",
            workers: int = 1, **kwargs
            ) -> tuple[float, dict]:
    """
    Find the optimal cutoff frequency.

    Sweeps the autocorrelation of the baseline-corrected signal over a
    geometric grid of cutoff frequencies, detects the plateaus of that
    curve, removes the ones that cannot hold the answer, and returns a
    point on what survives. The method, its parameters and what remains
    open are documented in ``tools/fcut/segmentation.md``.

    Parameters
    ----------
    s : array-like, shape (N,)
        The y-values of the signal.
    x : array-like, shape (N,)
        The x-values of the signal.
    scut : int
        Exclusive bound of the useful extent: the sweep runs on
        ``s[:scut]``. See `_relevant_regions`, which produces it.
    num : int, optional
        Number of grid points spanning the frequency range. The grid is
        geometric from 1e-5 up to but excluding the Nyquist limit of
        0.5, outside which pybaselines raises. Default is 1000.
    method : str, optional
        The method name passed to ``_beads`` or ``_custom_beads``.
        Default is "custom_beads".
    param : str, optional
        Label of the parameter to correlate with the value of r2. Default is
        "freq_cutoff".
    cache_dir : str, optional
        Directory where the autocorrelation curves are cached. Default is
        None, which disables caching.
    path : str, optional
        Path of the data file, used to name the cache file. Default is
        "./file.txt".
    workers : int, optional
        Number of worker processes used to parallelize the r2 sweep.
        Default is 1 (serial).
    **kwargs
        Forwarded to the sweep and on to the fitting method, and hashed
        into the cache key.

    Returns
    -------
    fcut : float
        The cutoff frequency of the high pass filter, normalized such that
        0 < `freq_cutoff` < 0.5.
    plot_data : dict
        The internal variables the r2 diagnostic plot is drawn from.

    Raises
    ------
    ValueError
        If `method` is not one of the allowed methods.
    NoSurvivingRegionError
        If stage-2 trimming removes every candidate, leaving no plateau
        to select from. Failing is deliberate: substituting a cutoff
        would bias every area derived from it. The error carries
        `plot_data`, with ``fcut`` and ``fi_r2_val`` set to None, so the
        diagnostic can still be drawn.

    """
    tic = time.perf_counter()

    # Make sure that the method being passed is allowed
    allowed_methods = {"beads": _beads, "custom_beads": _custom_beads}
    if method not in allowed_methods:
        raise ValueError(f"method '{method}' is not implemented")

    algo = allowed_methods[method]

    baseline_fitter = Baseline(x_data=x[:scut])

    # log transform of the signal
    z = _log_transform(s[:scut])
    logger.info(f"{'Used points:':<20}{len(z):d}")

    fcut_range = np.geomspace(0.00001, 0.5, num=num, endpoint=False)

    # y-data
    r2_val, dw_val, sensitivity_val = _r2_array_cached(
        algo, baseline_fitter, z, fcut_range, param=param,
        cache_dir=cache_dir, path=path, workers=workers, return_dw=True,
        return_sensitivity=True, **kwargs)
    #####
    # Changepoint-based prototype (issue #4), for diagnostics only: the
    # detected plateaus/proto-plateaus and the stage-1 trimming are
    # overlaid on the r2 diagnostic plot. The selected fcut is unaffected.
    cp_segments = classify_segments(
        segment_features(fcut_range, r2_val, pelt_linear(r2_val)))
    # Full flat set and proto-plateaus; their union is the detected
    # plateau selection (strong and initial plateaus, plus the relative
    # flattenings the absolute flat test misses, detected as dips of the
    # rolling standard deviation).
    cp_flat = np.zeros(len(fcut_range), dtype=bool)
    for seg in cp_segments:
        if seg['flat']:
            cp_flat[seg['start']:seg['end']] = True
    cp_detected_dips = detect_dips(fcut_range, r2_val)
    cp_dips = dips_to_mask(fcut_range, cp_detected_dips)
    # Stage-1 trimming (single source: segmentation.trim_plateaus). The
    # sub-fundamental clip (#1) gives `cp_removed` (drawn red). The
    # past-drop exclusion (#2) gives `cp_snr_removed` (dark red) and is
    # applied to the selection, unless applying it would leave nothing
    # surviving.
    cp_trim = trim_plateaus(fcut_range, cp_segments, cp_detected_dips,
                            len(z), exclude_past_drop=True,
                            sensitivity=sensitivity_val)
    cp_surviving = cp_trim['surviving']
    cp_removed = cp_trim['removed']
    cp_snr_removed = cp_trim['snr_removed']
    cp_instab_removed = cp_trim['instab_removed']

    # Stage 3, PRELIMINARY: the cutoff is the centre of the surviving
    # plateau. `None` means stage 2 left nothing to select from.
    fcut = select_center(fcut_range, cp_surviving)
    #####

    plot_data = {
        "fcut_range": fcut_range,
        "r2_val": r2_val,
        "sensitivity_val": sensitivity_val,
        "dip_curve": dip_curve(r2_val),
        "fcut": fcut,
        "fi_r2_val": None,
        "cp_flat": cp_flat,
        "cp_dips": cp_dips,
        "cp_surviving": cp_surviving,
        "cp_removed": cp_removed,
        "cp_snr_removed": cp_snr_removed,
        "cp_instab_removed": cp_instab_removed,
        # Number of points the sweep actually used; its reciprocal is
        # the signal's fundamental frequency, the slowest baseline the
        # data can constrain.
        "n_used": len(z),
    }
    if fcut is None:
        raise NoSurvivingRegionError(
            "no surviving plateau: stage-2 trimming removed every "
            "detected region, so there is no cutoff frequency to "
            "select. Pass an explicit cutoff with freq_cutoff=... to "
            "bypass the automatic selection.", plot_data)
    logger.info(f"{'fcut route:':<20}centre of the surviving plateau")

    toc = time.perf_counter()
    logger.info(f"Autocorrelation in {toc-tic:0.4f} seconds")
    # `select_center` returns a grid point, so the r2 there is already
    # in the swept curve: reading it saves a full baseline fit on every
    # run, and reports exactly the value the diagnostic draws rather
    # than a re-fit that can differ at low frequencies.
    fi_r2_val = float(r2_val[int(np.argmin(np.abs(fcut_range - fcut)))])
    logger.info(f"{'r2 value:':<20}{fi_r2_val:0.4f}")
    plot_data["fi_r2_val"] = fi_r2_val
    return fcut, plot_data

def _draw_r2(plot_data: dict, show_plot: bool, print_plot: bool,
             path: str, output_dir: str) -> None:
    """
    Draw the r2 diagnostic from the dictionary `_fcutoff` produces.

    Parameters
    ----------
    plot_data : dict
        As returned by `_fcutoff`, or carried by a
        `NoSurvivingRegionError`, in which case ``fcut`` is None and no
        cutoff is drawn.
    show_plot, print_plot, path, output_dir
        As in `auto_beads`.

    """
    r2_plots(
        plot_data["fcut_range"], plot_data["r2_val"],
        plot_data["dip_curve"],
        plot_data["fcut"], plot_data["fi_r2_val"],
        cp_flat=plot_data["cp_flat"],
        cp_dips=plot_data["cp_dips"],
        cp_removed=plot_data["cp_removed"],
        cp_snr_removed=plot_data["cp_snr_removed"],
        cp_instab_removed=plot_data["cp_instab_removed"],
        sensitivity=plot_data["sensitivity_val"],
        n_used=plot_data["n_used"],
        show_plot=show_plot, print_plot=print_plot,
        path=path, output_dir=output_dir,
    )

###############################################################################
#BEADS baseline correction
def auto_beads(s: np.ndarray, x: np.ndarray,
               freq_cutoff: float | None = None, show_plot: bool = False,
               print_plot: bool = False, path: str = "./file.txt",
               output_dir: str = "results",
               method: str = "custom_beads", asymmetry: float = 1.0,
               fit_parabola: bool = True, alpha: float | None = None,
               parabola_len: int | None = 3,
               cache_dir: str | None = None,
               workers: int = 1
               ) -> tuple[np.ndarray, dict]:
    """
    Baseline-correct a chromatogram with BEADS.

    Automatic implementation of Baseline Estimation And Denoising with
    Sparsity [1], choosing the cutoff frequency when none is given.

    Decomposes the input data into baseline and pure, noise-free signal by
    modelling the baseline as a low pass filter and by considering the signal
    and its derivatives as sparse [1].

    Parameters
    ----------
    s : array-like, shape (N,)
        The y-values of the signal.
    x : array-like, shape (N,)
        The x-values of the signal.
    show_plot : bool, optional
        If True, the plot will be shown to the screen. Default is False.
    print_plot : bool, optional
        If True, the plot will be exported as an image. Default is False.
    path : str, optional
        Path of the data file.
    output_dir : str, optional
        Directory the plots are written to. Default is "results".
    method : str, optional
        Which fitting path to use, "beads" or "custom_beads". Default is
        "custom_beads", which decimates the points under each detected
        peak in proportion to that peak's width before fitting, making
        the baseline stiffer under the broad late peaks. "beads" fits
        the whole signal at one stiffness. Peak detection is needed for
        the regions, so it runs even when `freq_cutoff` is given.

        The two paths return the identical baseline whenever every peak
        is within about 1.18 times the width of the narrowest, since the
        decimation factor is then 1 and no point is dropped. They differ
        once the widths spread.
    freq_cutoff : float, optional
        The cutoff frequency of the high pass filter, normalized such that
        0 < `freq_cutoff` < 0.5. Default is None, which will calculate its
        value based on the autocorrelation plot of the log-transform of
        Navarro-Huerta et al. [2]_ §3.4.
    asymmetry : float, optional
        A number greater than 0 that determines the weighting of negative
        values compared to positive values in the cost function. For example,
        if is 6.0, it will give negative values six times more impact on the
        cost function that positive values. If set to 1 (default), the cost
        function is symmetric, and a value less than 1 will weigh positive
        values more.

        Default is 1, a symmetric cost, because a chromatogram carries
        a genuine negative peak at the dead time that an asymmetric cost
        would absorb into the baseline. BEADS and pybaselines default to
        6.0, which assumes positive-only peaks.
    fit_parabola : bool, optional
        If True (default), fit a parabola to the data and subtract it
        before the BEADS fit, as suggested in [2] §3.3.1. BEADS requires
        the endpoints to be close to 0, and the correction is a no-op on
        data that already satisfies that.
    alpha : float, optional
        Proportionality constant of the sparsity penalties. ``lam_0``,
        ``lam_1`` and ``lam_2`` are left to pybaselines, which follows
        Ning et al. [1]_ §5.1 in taking ``lam_d = alpha / ||D^d z||_1``,
        so `alpha` scales all three at once and a larger value gives a
        sparser peak component. Default is None, which selects 1.0.
        The cutoff frequency is always selected at 1.0; `alpha` applies
        to the final fit only.

        Ning et al. §5.1 set this constant "according to the noise
        variance" and tuned it by hand; 1.0 is a starting value, not an
        optimum. It is left alone because the cutoff frequency is the
        parameter to settle first: Navarro-Huerta et al. [2]_ §3.2 find
        it "has a major influence in the returned baseline" while "the
        other working parameters exhibit milder variations". Raising
        `alpha` is mostly useful at low signal-to-noise ratio, where it
        suppresses noise.
    parabola_len : int, optional
        Window at each end of the data used to reject an outlying
        endpoint before the parabola is fitted. Default is 3,
        pybaselines' own. `None` instead takes `end_window`, one percent
        of the signal length clamped to ``[3, 20]``, which is a different
        configuration and gives a different baseline.
    cache_dir : str, optional
        Directory where the autocorrelation curves used to select
        `freq_cutoff` are cached as ``.npz`` files. At most one cached curve
        is kept per data file (a new write replaces stale entries). Default
        is None, which disables caching. Only relevant when `freq_cutoff` is
        None.
    workers : int, optional
        Number of worker processes used to parallelize the autocorrelation
        sweep that selects `freq_cutoff`. Default is 1 (serial). Only
        relevant when `freq_cutoff` is None.

    Returns
    -------
    baseline : numpy.ndarray, shape (N,)
        The calculated baseline.
    p : dict
        The BEADS parameter dictionary. Its ``signal`` key is the
        denoised component, which the two fitting paths build
        differently; see `_custom_beads`.

    Raises
    ------
    ValueError
        Raised if `asymmetry` is not greater than 0, if `method` is not
        one of the allowed methods, or if `freq_cutoff` is not in
        (0, 0.5). Also if no window of the signal is free of
        peaks, see `utils.noise_level`.
    NoSurvivingRegionError
        Raised when the cutoff is being selected and stage-2 trimming
        leaves no plateau. A subclass of `ValueError`. When
        `show_plot` or `print_plot` is set, the r2 diagnostic and the input
        signal are drawn first, with no cutoff and no baseline.

    References
    ----------
    .. [1] Ning, X., et al. Chromatogram baseline estimation and denoising
        using sparsity (BEADS). Chemometrics and Intelligent Laboratory
        Systems, 2014, 139, 156-167.
    .. [2] Navarro-Huerta, J.A., et al. Assisted baseline subtraction in
        complex chromatograms using the BEADS algorithm. Journal of
        Chromatography A, 2017, 1507, 1-10.

    """
    if asymmetry <= 0:
        raise ValueError('asymmetry must be greater than 0')

    # Make sure that the method being passed is allowed
    allowed_methods = {"beads": _beads, "custom_beads": _custom_beads}
    if method not in allowed_methods:
        raise ValueError(f"method '{method}' is not implemented")
    algo = allowed_methods[method]

    # Limits the range and splits the signal.
    # Only needed when freq_cutoff is auto-selected (needs scut) or when
    # using custom_beads (needs regions/sampling).
    if method == "custom_beads" or freq_cutoff is None:
        peak_regions, sampling, scut = _relevant_regions(s)
    else:
        peak_regions = None
        sampling = None
        scut = None

    # NOTE: The value of `alpha` doesn't need to change when looking for the
    #       best r**2 because of the log transform
    # NOTE: The default setting of `parabola_len=3` is suitable to determine
    #       `fcut` since the signal is log-transformed beforehand.
    #       regions and sampling are only relevant for custom_beads.
    method_kwargs = {
            "asymmetry": asymmetry,
            "fit_parabola": fit_parabola,
            "alpha": 1.0,
            "parabola_len": 3,
            }
    if method == "custom_beads":
        method_kwargs.update(regions=peak_regions, sampling=sampling)

    logger.info(f"{'Data points:':<20}{len(s):d}")

    # Cutoff frequency
    if freq_cutoff is None:
        try:
            fcut, plot_data = _fcutoff(
                s, x, scut, method=method, cache_dir=cache_dir, path=path,
                workers=workers, **method_kwargs)
        except NoSurvivingRegionError as err:
            # No cutoff, hence no baseline, but the sweep did run: draw
            # its diagnostic and the input signal, so the signal
            # that failed has its figures like every other one.
            if show_plot or print_plot:
                _draw_r2(err.plot_data, show_plot, print_plot, path,
                         output_dir)
                plot_chromatogram(x, s, show_plot=show_plot,
                                  print_plot=print_plot,
                     path=path, output_dir=output_dir)
            raise
    else:
        if ((freq_cutoff <= 0) or (freq_cutoff >= 0.5)):
            raise ValueError("cutoff frequency must be 0 < freq_cutoff < 0.5")
        fcut = freq_cutoff
        plot_data = {}
    # plot_data is empty when freq_cutoff is user-provided: there is no
    # autocorrelation sweep, hence no r2 diagnostic plot to draw.
    if (show_plot or print_plot) and plot_data:
        _draw_r2(plot_data, show_plot, print_plot, path, output_dir)
    method_kwargs = {**method_kwargs, "freq_cutoff": fcut}

    # Change alpha for the final baseline correction
    if alpha is None:
        alpha=1.0  # placeholder until a method optimizes alpha
    method_kwargs["alpha"] = alpha

    # Change parabola_len for the final baseline correction
    if parabola_len is None:
        parabola_len=end_window(s)
    method_kwargs["parabola_len"] = parabola_len

    logger.info(f"{'Cutoff frequency:':<20}{fcut:0.4E}")
    logger.info(f"{'Asymmetry:':<20}{asymmetry:0.1f}")
    logger.info(f"{'Fit parabola:':<20}{str(fit_parabola):s}")
    logger.info(f"{'alpha:':<20}{alpha:0.2f}")
    logger.info(f"{'parabola_len:':<20}{parabola_len:d}")

    # Final baseline correction
    tic = time.perf_counter()

    baseline_fitter = Baseline(x_data=x)
    baseline, params = algo(baseline_fitter, s, **method_kwargs)

    toc = time.perf_counter()

    logger.info(f"Baseline correction in {toc-tic:0.4f} seconds")
    return baseline, params

