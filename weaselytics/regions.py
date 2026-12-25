# coding: utf-8
"""
Peaks of a raw chromatogram and their widths.

``locate_peaks`` is the entry point. It finds the peaks that define the
regions of ``weaselytics.baseline._relevant_regions``, on the raw signal,
before any baseline is known:

1. the quiet windows, free of peaks, give the noise (`_quiet_windows`);
2. shuffled copies of that noise give the prominence that noise alone can
   reach (`_noise_limit`), and the maxima above it are the peaks;
3. a Gaussian and a straight line fitted around each peak give its width
   (`_fit_width`);
4. the dip that follows the injection is looked for at the feet of the
   first peak with a good fit (`_find_dip`), and the bumps it makes are
   dropped;
5. a peak that the signal beside it reaches on both sides is dropped
   (`_stands_out`).

References
----------
.. [1] Dombi, G. et al. A modular R workflow for high-throughput
   extraction and quality control of chromatographic retention data.
   J. Chromatogr. A 1793, 467597 (2027).
   doi:10.1016/j.chroma.2026.467597
"""
from typing import NamedTuple

import numpy as np
from scipy.optimize import least_squares
from scipy.signal import find_peaks, peak_prominences, peak_widths
from scipy.stats import norm

from weaselytics.utils import l1_trend_filter, noise_level

# Smallest width of a peak, in samples. Chosen.
_MIN_WIDTH = 3

# Strength of the l1 trend filter that smooths the signal, in units of
# the noise. Chosen.
_TREND_LAM_NOISE = 6.

# Number of windows the signal is cut into to find the noise. Chosen:
# Dombi et al. [1], §3.5.4, take 201 samples, at most 1/20 of the signal.
_N_WINDOWS = 25

# Shortest window, in samples, the one of `noise_level`. Chosen.
_MIN_WINDOW = 20

# A window is quiet when its spread is at most this many times the noise.
# Dombi et al. [1], §3.5.4.
_QUIET_SPREAD = 1.5

# Number of shuffled copies of the noise, and chance that noise alone
# passes the limit anywhere in the signal. Dombi et al. [1], §3.5.4.
_N_SURROGATES = 25
_FWER = 0.05

# Half-width of the window a peak is fitted on, in standard deviations.
# Chosen: a Gaussian holds 99.7% of its area within 3.
_FIT_REACH = 3.

# The fit is repeated until the width changes by less than `_FIT_TOL`,
# at most `_FIT_ROUNDS` times. Chosen.
_FIT_TOL = 0.01
_FIT_ROUNDS = 20

# Largest number of evaluations in one fit. Chosen: more only slows down
# the fits that do not converge.
_FIT_EVALS = 50

# Smallest corrected R² of a fit whose width is used, and half-width of
# the part of the peak it is measured on, in standard deviations. Chosen.
_MIN_R2 = 0.95
_R2_REACH = 2.

# Distance from the local baseline, in units of the noise, that noise
# exceeds 5% of the time at one sample, both sides counted. The 5% is
# chosen.
_DIP_LIMIT = float(norm.ppf(0.975))

# FWHM of a Gaussian, in standard deviations.
_FWHM_PER_SIGMA = 2. * np.sqrt(2. * np.log(2.))

# Half-width of a peak's bar, in FWHM. For a Gaussian, FWHM ≈ 2.355σ,
# and ±2σ around the apex holds about 95% of the area: 4σ in all,
# 4 / 2.355 ≈ 1.7 FWHM, so 0.85 FWHM on each side.
_FWHM_TO_HALF_PEAK = 0.85

# Reach of another peak, in bars, left out of the sides a peak is
# compared with. Chosen: two bars are 4 standard deviations, where a
# Gaussian is under 0.1% of its height.
_NEIGHBOUR_BARS = 2


class _Fit(NamedTuple):
    """Width of one peak, as `_fit_width` returns it."""

    fwhm: float
    trusted: bool
    reach: int
    apex: float


def _detrended_windows(s: np.ndarray, width: int) -> np.ndarray:
    """
    Cut a curve into windows and remove a straight line from each.

    Parameters
    ----------
    s : numpy.ndarray, shape (N,)
        The curve.
    width : int
        Length of a window. The samples left over at the end are not
        used.

    Returns
    -------
    rest : numpy.ndarray, shape (N // width, width)
        What is left of the curve in each window.

    """
    n = len(s) // width
    rest = s[:n * width].reshape(n, width)
    # Offset removed first: the mean of equal samples is not exact.
    rest = rest - rest[:, :1]
    t = np.arange(width) - (width - 1) / 2.
    slopes = rest @ t / (t @ t)
    return rest - rest.mean(axis=1, keepdims=True) - np.outer(slopes, t)


def _quiet_windows(s: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """
    Find the windows free of peaks, and the noise in them.

    The signal is cut into windows of ``N // _N_WINDOWS`` samples, at
    least `_MIN_WINDOW`, from the first sample. A straight line is
    removed from each. The noise is the lower quartile of their standard
    deviations, and a window is quiet when its own is at most
    `_QUIET_SPREAD` times the noise, Dombi et al. [1]_, §3.5.4.

    Parameters
    ----------
    s : numpy.ndarray, shape (N,)
        The signal.

    Returns
    -------
    sigma : float
        The noise, in the units of `s`.
    quiet : numpy.ndarray of int, shape (K, 2)
        Start and stop of each quiet window, sorted.
    pool : numpy.ndarray
        What is left of the signal in the quiet windows, end to end.

    Notes
    -----
    Dombi et al. measure the noise after the baseline is removed. Here
    the baseline is still there, so its curve inside a window counts as
    noise.

    Fails when peaks fill more than three quarters of the windows: the
    lower quartile is then the spread of a peak. A baseline bump wider
    than a window looks straight inside it, and its windows are quiet.

    """
    width = max(len(s) // _N_WINDOWS, _MIN_WINDOW)
    rest = _detrended_windows(s, width)
    spread = rest.std(axis=1, ddof=1)
    sigma = float(np.percentile(spread, 25))
    keep = spread <= _QUIET_SPREAD * sigma
    starts = np.flatnonzero(keep) * width
    return sigma, np.array([starts, starts + width]).T, rest[keep].ravel()


def _block_length(pool: np.ndarray) -> int:
    """
    Length of the blocks that keep the memory of the noise.

    Three times the first lag at which the autocorrelation of the noise
    falls below 1/e, Dombi et al. [1]_, §3.5.4, and at least 3.

    Parameters
    ----------
    pool : numpy.ndarray
        The noise, as `_quiet_windows` returns it.

    Returns
    -------
    int
        The length, in samples.

    """
    p = pool - pool.mean()
    power = p @ p
    if power == 0.:
        return 3
    f = np.fft.rfft(p, 2 * len(p))
    acf = np.fft.irfft(f * f.conj(), 2 * len(p))[:len(p)] / power
    return 3 * max(int(np.argmax(acf < 1. / np.e)), 1)


def _noise_limit(pool: np.ndarray, n: int) -> float:
    """
    Prominence that noise alone seldom reaches in a whole signal.

    Copies of the length of the signal are made from blocks of the
    noise, drawn at random and joined. The limit is the ``1 - _FWER``
    quantile of the largest prominence of each copy, Dombi et al. [1]_,
    §2.3, Eq. (6).

    Parameters
    ----------
    pool : numpy.ndarray
        The noise, as `_quiet_windows` returns it.
    n : int
        Length of the signal.

    Returns
    -------
    float
        The limit, in the units of the signal.

    Notes
    -----
    The random generator has a fixed seed, so a signal always gets the
    same limit.

    Dombi et al. also ask for a signal-to-noise ratio of 20, on the
    height above the baseline. The baseline is not known here, so that
    test is left out.

    The limit is too low for short signals: on white noise alone, it was
    passed in 44%, 29%, 19% and 9% of 400 signals of 600, 1000, 3000 and
    10,000 samples, where `_FWER` asks for 5%. It is also too low when
    the noise is not the same along the signal, since the pool comes
    from the quietest windows: the bumps of the louder parts pass.

    Fails when the quiet windows hold small peaks: the limit is then too
    high, and low peaks are missed.

    """
    rng = np.random.default_rng(0)
    length = _block_length(pool)
    steps = np.arange(length)
    largest = np.zeros(_N_SURROGATES)
    for k in range(_N_SURROGATES):
        starts = rng.integers(0, len(pool), -(-n // length))
        copy = pool[(starts[:, None] + steps) % len(pool)].ravel()[:n]
        tops = find_peaks(copy)[0]
        if len(tops):
            largest[k] = peak_prominences(copy, tops)[0].max()
    return float(np.quantile(largest, 1. - _FWER))


def _find_tops(s: np.ndarray, limit: float) -> np.ndarray:
    """
    Find the maxima whose prominence reaches a limit.

    Parameters
    ----------
    s : numpy.ndarray, shape (N,)
        The signal.
    limit : float
        Smallest prominence, in the units of `s`.

    Returns
    -------
    numpy.ndarray of int
        Index of each maximum, sorted.

    Notes
    -----
    A digitized signal can hold several maxima of exactly the same
    height on one peak. Each has the prominence of the whole peak, since
    none is higher than the others. The first one is kept, unless the
    signal falls by `limit` between them.

    """
    tops = find_peaks(s, prominence=limit)[0]
    kept = []
    for top in tops.tolist():
        if (kept and s[kept[-1]] == s[top]
                and s[top] - s[kept[-1]:top].min() < limit):
            continue
        kept.append(top)
    return np.array(kept, dtype=int)


def _fit_window(s: np.ndarray, z: np.ndarray, quiet: np.ndarray, top: int,
                sigma: float, before: int, after: int, dip_end: int
                ) -> tuple[int, int, int]:
    """
    Choose the samples a peak is fitted on.

    Starts from ``top +- _FIT_REACH * sigma`` and cuts it, on each side:

    1. at the nearest quiet window, entering it only while the smoothed
       signal still goes down and stays above the line through that
       window;
    2. at the next peak;
    3. on the left, at the end of the injection dip;
    4. at the lowest sample left.

    Parameters
    ----------
    s, z : numpy.ndarray, shape (N,)
        The signal, and its smoothed copy.
    quiet : numpy.ndarray of int, shape (K, 2)
        The quiet windows.
    top : int
        Index of the peak.
    sigma : float
        Its current standard deviation, in samples.
    before, after : int
        Index of the peaks on each side, 0 and ``N - 1`` without one.
    dip_end : int
        Last sample of the injection dip, -1 without one.

    Returns
    -------
    lo, hi : int
        The window, as ``s[lo:hi]``.
    reach : int
        Its first sample before the cuts at the dip and at the lowest
        sample.

    """
    first = max(0, int(top - _FIT_REACH * sigma))
    last = min(len(s), int(top + _FIT_REACH * sigma) + 1)
    lo, hi = first, last
    k = np.searchsorted(quiet[:, 1], top, side='right') - 1
    if k >= 0 and quiet[k, 1] > lo:
        a, lo = quiet[k]
        line = np.polyfit(np.arange(a, lo), s[a:lo], 1)
        while (lo > first and z[lo - 1] < z[lo]
               and z[lo - 1] > line[0] * (lo - 1) + line[1]):
            lo -= 1
    k = np.searchsorted(quiet[:, 0], top, side='right')
    if k < len(quiet) and quiet[k, 0] < hi:
        hi, b = quiet[k]
        line = np.polyfit(np.arange(hi, b), s[hi:b], 1)
        while (hi < last and z[hi] < z[hi - 1]
               and z[hi] > line[0] * hi + line[1]):
            hi += 1
    lo, hi = max(int(lo), before), min(int(hi), after + 1)
    reach = lo
    if top > dip_end:
        lo = max(lo, dip_end + 1)
    if top > lo:
        lo += int(np.argmin(s[lo:top]))
    if hi - 1 > top:
        hi = top + 2 + int(np.argmin(s[top + 1:hi]))
    return lo, hi, reach


def _bell(t: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Gaussian of height, centre and sigma `p`, plus offset and slope."""
    return (p[0] * np.exp(-0.5 * ((t - p[1]) / p[2])**2)
            + p[3] + p[4] * t)


def _bell_jac(t: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Derivatives of `_bell` along each parameter, one per column."""
    u = (t - p[1]) / p[2]
    g = np.exp(-0.5 * u**2)
    dc = p[0] * g * u / p[2]
    return np.array([g, dc, dc * u, np.ones(len(t)), t]).T


def _fit_width(s: np.ndarray, z: np.ndarray, quiet: np.ndarray,
               noise: float, top: int, start: float, before: int,
               after: int, dip_end: int = -1) -> _Fit:
    """
    Fit a Gaussian and a straight line around a peak.

    Least squares, repeated with the window of the new width until the
    width settles, or `_FIT_ROUNDS` times. The centre stays within one
    standard deviation of the top, a chosen limit.

    Parameters
    ----------
    s, z : numpy.ndarray, shape (N,)
        The signal, and its smoothed copy.
    quiet : numpy.ndarray of int, shape (K, 2)
        The quiet windows.
    noise : float
        The noise, in the units of `s`.
    top : int
        Index of the peak.
    start : float
        FWHM the fit starts from, in samples.
    before, after, dip_end : int
        Limits of the window, see `_fit_window`.

    Returns
    -------
    fwhm : float
        The fitted FWHM, in samples. NaN when the fit failed.
    trusted : bool
        True if the width can be used.
    reach : int
        First sample any window reached before its last two cuts.
    apex : float
        Highest level of the fitted Gaussian and line over the samples
        of the window, in the units of `s`. NaN when the fit failed.

    Notes
    -----
    A width is trusted when it is at least `_MIN_WIDTH`, no wider than
    the window, and when the corrected R² is at least `_MIN_R2`. The
    corrected R² is measured within `_R2_REACH` standard deviations of
    the centre, with the share of the noise taken out of both sums of
    squares. Without that, a good fit of a low peak would score badly
    because of its noise alone.

    Fails on two peaks under one bell, which get one width. A window of
    fewer than 6 samples cannot be fitted.

    """
    sigma = max(start / _FWHM_PER_SIGMA, 1.)
    reach = top
    for _ in range(_FIT_ROUNDS):
        lo, hi, first = _fit_window(s, z, quiet, top, sigma, before, after,
                                    dip_end)
        reach = min(reach, first)
        v = s[lo:hi] - s[lo]
        scale = np.ptp(v)
        if hi - lo < 6 or scale == 0.:
            return _Fit(np.nan, False, reach, np.nan)
        # Fitted in units of the peak, so that the unit and the length of
        # the signal do not matter.
        t, v = (np.arange(lo, hi) - top) / sigma, v / scale
        slope = v[-1] / (t[-1] - t[0])
        height = (s[top] - s[lo]) / scale + slope * t[0]
        p = least_squares(
            lambda q: _bell(t, q) - v,
            [max(height, 1e-9), 0., 1., -slope * t[0], slope],
            jac=lambda q: _bell_jac(t, q), max_nfev=_FIT_EVALS,
            bounds=([0., max(t[0], -1.), 0.5 / sigma, -np.inf, -np.inf],
                    [np.inf, min(t[-1], 1.), 10 * len(s) / sigma, np.inf,
                     np.inf])).x
        previous, sigma = sigma, sigma * p[2]
        if abs(sigma - previous) < _FIT_TOL * previous:
            break

    fwhm = _FWHM_PER_SIGMA * sigma
    core = np.abs(t - p[1]) <= _R2_REACH * p[2]
    m, n = int(core.sum()), len(t)
    var = (noise / scale)**2
    left = np.sum((v - _bell(t, p))[core]**2) - m * (n - 5) / n * var
    total = np.sum((v[core] - v[core].mean())**2) - (m - 1) * var
    # Nothing above the noise to explain when `total` is not positive.
    trusted = (total > 0. and 1. - left / total >= _MIN_R2
               and _MIN_WIDTH <= fwhm <= n)
    apex = float(np.max(_bell(t, p)) * scale + s[lo])
    return _Fit(fwhm, bool(trusted), reach, apex)


def _local_baseline(s: np.ndarray, quiet: np.ndarray, i: int
                    ) -> np.polynomial.Polynomial | None:
    """
    Parabola through the nearest quiet window on each side of a sample.

    Parameters
    ----------
    s : numpy.ndarray, shape (N,)
        The signal.
    quiet : numpy.ndarray of int, shape (K, 2)
        The quiet windows.
    i : int
        The sample. A quiet window holding it is not used.

    Returns
    -------
    numpy.polynomial.Polynomial or None
        The parabola, a function of the sample. None without a window on
        each side: it would be an extrapolation, which drifts away from
        the baseline.

    Notes
    -----
    Fails where the windows are far apart and the baseline bends between
    them in another way than a parabola.

    """
    near = [w[k] for w, k in ((quiet[quiet[:, 1] <= i], -1),
                              (quiet[quiet[:, 0] > i], 0)) if len(w)]
    if len(near) < 2:
        return None
    t = np.concatenate([np.arange(a, b) for a, b in near])
    return np.polynomial.Polynomial.fit(t, s[t], 2)


def _find_dip(s: np.ndarray, z: np.ndarray, quiet: np.ndarray,
              noise: float, top: int) -> tuple[int, int] | None:
    """
    Look for the injection dip at the feet of the first peak.

    From the top of the peak, each flank of the smoothed signal is
    followed down to its foot, stopping before a quiet window. A foot is
    a dip when it lies more than `_DIP_LIMIT` times the noise below the
    local baseline. The deeper foot is kept.

    Parameters
    ----------
    s, z : numpy.ndarray, shape (N,)
        The signal, and its smoothed copy.
    quiet : numpy.ndarray of int, shape (K, 2)
        The quiet windows.
    noise : float
        The noise, in the units of `s`.
    top : int
        Index of the first peak.

    Returns
    -------
    foot : int
        Index of the dip.
    end : int
        Last sample where the smoothed signal is below the local
        baseline. The function returns None when there is no dip.

    Notes
    -----
    Fails when the peak given is not the one of the injection, such as a
    bump of noise with a trusted fit: the dip is then missed, and so is
    a dip that does not touch that peak. A dip with no quiet window
    before it cannot be measured, and is missed too.

    """
    n = len(z)
    in_quiet = np.zeros(n, bool)
    for a, b in quiet:
        in_quiet[a:b] = True
    while True:
        up = [j for j in (top - 1, top + 1) if 0 <= j < n and z[j] > z[top]]
        if not up:
            break
        top = max(up, key=lambda j: z[j])
    best = None
    for step in (-1, 1):
        foot = top
        while (0 <= foot + step < n and z[foot + step] < z[foot]
               and not in_quiet[foot + step]):
            foot += step
        base = _local_baseline(s, quiet, foot)
        if base is None:
            continue
        depth = base(foot) - z[foot]
        if depth > _DIP_LIMIT * noise and (best is None or depth > best[0]):
            best = depth, foot, base
    if best is None:
        return None
    _, foot, base = best
    end = foot
    while end < n - 1 and z[end + 1] < base(end + 1):
        end += 1
    return foot, end


def _beside_dip(s: np.ndarray, z: np.ndarray, quiet: np.ndarray,
                noise: float, tops: np.ndarray, foot: int) -> np.ndarray:
    """
    Tell the peaks beside the dip from the bumps the dip makes.

    The climb into or out of a dip looks like a peak. Between the quiet
    windows around the dip, a peak stays if the smoothed signal rises
    more than `_DIP_LIMIT` times the noise above the local baseline.

    Parameters
    ----------
    s, z : numpy.ndarray, shape (N,)
        The signal, and its smoothed copy.
    quiet : numpy.ndarray of int, shape (K, 2)
        The quiet windows.
    noise : float
        The noise, in the units of `s`.
    tops : numpy.ndarray of int, shape (M,)
        The peaks.
    foot : int
        Index of the dip.

    Returns
    -------
    numpy.ndarray of bool, shape (M,)
        True for the peaks to keep.

    Notes
    -----
    Fails on a real peak hidden in the dip, which does not rise above
    the baseline and is dropped.

    """
    start = max(quiet[quiet[:, 1] <= foot, 1], default=0)
    stop = min(quiet[quiet[:, 0] > foot, 0], default=len(s))
    keep = np.ones(len(tops), bool)
    for k, top in enumerate(tops):
        if start < top < stop:
            base = _local_baseline(s, quiet, top)
            keep[k] = (base is None
                       or z[top] - base(top) > _DIP_LIMIT * noise)
    return keep


def _stands_out(s: np.ndarray, tops: np.ndarray, fits: list[_Fit],
                size: int) -> np.ndarray:
    """
    Tell the peaks that rise above the signal beside them.

    On each side of the bar of a peak, over `size` samples, the highest
    sample of the signal is compared with the highest value of the
    fitted Gaussian and line over the samples of its window. A peak
    whose two sides both reach that value does not stand out of the
    signal around it. The samples within `_NEIGHBOUR_BARS`
    bars of another peak are left out of the sides. A side left with no
    sample, at an end of the signal or between other peaks, is not
    reached.

    Parameters
    ----------
    s : numpy.ndarray, shape (N,)
        The signal.
    tops : numpy.ndarray of int, shape (M,)
        Index of each peak.
    fits : list of _Fit, length M
        Their fits, with a width and an apex.
    size : int
        Length of each side, in samples.

    Returns
    -------
    numpy.ndarray of bool, shape (M,)
        True for the peaks to keep.

    Notes
    -----
    The noise limit comes from the quietest windows. A bump of noise
    where the noise is louder passes it, and so does a bump inside the
    injection dip; the signal beside them reaches as high.

    Fails on a bump of noise whose sides stay just under its top, which
    is kept. Fails on a low peak beside a peak that was not found, whose
    flank reaches its top: it is dropped. The same happens beside a
    strongly tailing peak, or one thousands of times taller, whose flank
    still reaches that top past `_NEIGHBOUR_BARS` bars.

    """
    bars = np.ceil(_FWHM_TO_HALF_PEAK
                   * np.array([f.fwhm for f in fits])).astype(int)
    keep = np.ones(len(tops), bool)
    for k, (top, fit) in enumerate(zip(tops, fits)):
        busy = np.zeros(len(s), bool)
        for j in np.flatnonzero(np.arange(len(tops)) != k):
            reach = _NEIGHBOUR_BARS * bars[j]
            busy[max(tops[j] - reach, 0):tops[j] + reach + 1] = True
        reached = []
        for a, b in ((top - bars[k] - size, top - bars[k]),
                     (top + bars[k] + 1, top + bars[k] + 1 + size)):
            a, b = max(a, 0), min(max(b, 0), len(s))
            side = s[a:b][~busy[a:b]]
            reached.append(len(side) > 0 and side.max() >= fit.apex)
        keep[k] = not all(reached)
    return keep


def locate_peaks(s: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    """
    Find the peaks of a raw signal, their widths, and the injection dip.

    Parameters
    ----------
    s : array-like, shape (N,)
        The signal, with its baseline.

    Returns
    -------
    peaks : numpy.ndarray of int, shape (M,)
        Index of each peak, sorted.
    widths : numpy.ndarray of float, shape (M,)
        Their FWHM, in samples.
    dip_end : int
        Last sample of the injection dip, -1 without one.

    Raises
    ------
    ValueError
        If the signal is shorter than 20 samples, or if no window of it
        is free of peaks, see `noise_level`.

    Notes
    -----
    A peak is a maximum of the raw signal whose prominence passes
    `_noise_limit`. Dombi et al. [1]_ apply this test after the baseline
    is removed.

    The width is the one of the fitted Gaussian, see `_fit_width`. A
    peak whose width is not trusted is dropped: noise that is louder in
    one part of the signal passes the limit, but seldom looks like a
    Gaussian. They are dropped one by one, so that the maxima noise
    makes on a tall peak go before its top. In a quiet window, a peak
    wider than the window at half prominence is dropped too: it looks
    straight inside the window, so it is a bump of the baseline. Last, a
    peak is dropped when the signal on both sides of it, over one window,
    reaches the top of its fitted curve, see `_stands_out`.

    A negative peak is never returned.

    Fails where the noise grows with the signal: two maxima of one wide
    peak can both be trusted, and the peak then counts twice. Fails on a
    peak far from a Gaussian, such as a strongly tailing one or one of 3
    samples, which is dropped however tall it is. Fails on low peaks,
    under about 10 times the noise, which are often missed, and on a
    narrow hump of the baseline, which is found as a peak. A peak on the
    flank of a taller one has a small prominence and can be missed.
    Noise made of a few large steps leaves windows with no spread at
    all: the noise is then zero, and any bump is a peak.

    """
    s = np.asarray(s, dtype=float)
    level = noise_level(s, min_run=_MIN_WIDTH)
    z = l1_trend_filter(s, _TREND_LAM_NOISE * level, level)
    noise, quiet, pool = _quiet_windows(s)

    tops = _find_tops(s, _noise_limit(pool, len(s)))
    half = peak_widths(s, tops, rel_height=0.5)[0]
    size = quiet[0, 1] - quiet[0, 0]
    in_quiet = np.any((tops[:, None] >= quiet[:, 0])
                      & (tops[:, None] < quiet[:, 1]), axis=1)
    keep = ~in_quiet | (half <= size)
    tops, half, in_quiet = tops[keep], half[keep], in_quiet[keep]

    def fit(k, tops, dip_end=-1):
        return _fit_width(s, z, quiet, noise, tops[k], half[k],
                          tops[k - 1] if k else 0,
                          tops[k + 1] if k + 1 < len(tops) else len(s) - 1,
                          dip_end)

    fits = [fit(k, tops) for k in range(len(tops))]
    # Outside the quiet windows, a bad fit gets a second try once the dip
    # is known.
    keep = ~in_quiet | np.array([f.trusted for f in fits], bool)

    # The first top can be a bump of noise, dropped further down, so the
    # dip is looked for at the first one with a trusted fit. Without
    # noise there is no limit to tell a dip from rounding.
    good = [top for top, f in zip(tops, fits) if f.trusted]
    dip = (_find_dip(s, z, quiet, noise, good[0])
           if noise > 0. and good else None)
    dip_end = -1
    if dip is not None:
        dip_end = dip[1]
        keep[keep] = _beside_dip(s, z, quiet, noise, tops[keep], dip[0])

    # Fit again the peaks whose window reached the dip or a dropped peak.
    kept = np.flatnonzero(keep)
    changed = [bool((k and not keep[k - 1])
                    or (k + 1 < len(tops) and not keep[k + 1])
                    or fits[k].reach <= dip_end < tops[k]) for k in kept]
    tops, half = tops[keep], half[keep]
    fits = [fits[k] for k in kept]
    for j in np.flatnonzero(changed):
        second = fit(j, tops, dip_end)
        # Cut at the dip, the window can be too short for a good fit. The
        # first fit is then kept, if it was good.
        if second.trusted or not fits[j].trusted:
            fits[j] = second

    # Drop the bad fits one by one, the smallest prominence first. Each
    # leaves its samples to its neighbours, and an untrusted neighbour is
    # fitted again.
    prom = peak_prominences(s, tops)[0]
    while not all(f.trusted for f in fits):
        k = min((k for k, f in enumerate(fits) if not f.trusted),
                key=lambda k: prom[k])
        tops, half, prom = (np.delete(v, k) for v in (tops, half, prom))
        del fits[k]
        for j in (k - 1, k):
            if 0 <= j < len(tops) and not fits[j].trusted:
                fits[j] = fit(j, tops, dip_end)

    keep = _stands_out(s, tops, fits, size)
    tops, fits = tops[keep], [f for f, k in zip(fits, keep) if k]

    return tops, np.array([f.fwhm for f in fits], dtype=float), dip_end
