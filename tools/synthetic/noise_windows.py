"""
The quiet windows where `weaselytics.regions.locate_peaks` measures the
noise, one figure per signal.

The signal is cut into windows, a straight line is removed from each, and
the windows with a small spread are quiet: they are free of peaks. What
is left of the signal in them is the noise, which sets the smallest
prominence of a peak. The steps of `weaselytics.regions._quiet_windows`
are rebuilt here; the result must equal the package's, or the script
stops.

Three panels:

* the signal, with the quiet windows (green) and the others (grey);
* the signal minus the line of each window. The green band goes from the
  lowest to the highest point of the noise;
* the spread of each window, the noise (their lower quartile) and the
  limit under which a window is quiet. The dotted line is
  `weaselytics.utils.noise_level`, which only sets the strength of the
  smoothing.

On a synthetic set the truth file (``y = baseline + signal + noise``)
adds: a quiet window is pink instead of green when the noise-free peaks
rise above one true noise standard deviation in it (the one is chosen);
the true peaks; and the true noise standard deviation.

Usage
-----
python tools/synthetic/noise_windows.py synth --dataset DATASET --out DIR
python tools/synthetic/noise_windows.py prod --data DATA --out DIR
"""

import argparse
import glob
import json
import os
import warnings
from concurrent.futures import ProcessPoolExecutor

import matplotlib
import numpy as np

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from weaselytics.parsers import ParsedData  # noqa: E402
from weaselytics.regions import (  # noqa: E402
    _MIN_WIDTH,
    _MIN_WINDOW,
    _N_WINDOWS,
    _QUIET_SPREAD,
    _noise_limit,
    _quiet_windows,
)
from weaselytics.utils import noise_level  # noqa: E402

QUIET, ONPEAK, OTHER, LIMIT, LEVEL = ('#1b9e77', '#e7298a', '0.85',
                                      '#d95f02', '#7570b3')


def steps(s: np.ndarray) -> dict:
    """
    The steps of `_quiet_windows`, kept for the figure.

    Parameters
    ----------
    s : array-like, shape (N,)
        The signal.

    Returns
    -------
    dict
        ``window`` (length of a window), ``rest`` (the signal minus its
        line, one row per window), ``spread`` (per window), ``quiet``
        (bool per window), ``noise``, ``limit`` (smallest prominence of a
        peak) and ``level`` (`noise_level`, as `locate_peaks` calls it).

    Raises
    ------
    ValueError
        If the signal is too short or has no window free of peaks, as
        `noise_level`.
    AssertionError
        If the noise or the quiet windows differ from the package's.

    """
    s = np.asarray(s, float)
    level = noise_level(s, min_run=_MIN_WIDTH)
    window = max(len(s) // _N_WINDOWS, _MIN_WINDOW)
    n = len(s) // window
    seg = s[:n * window].reshape(n, window)
    seg = seg - seg[:, :1]
    t = np.arange(window) - (window - 1) / 2.
    rest = (seg - seg.mean(axis=1, keepdims=True)
            - np.outer(seg @ t / (t @ t), t))
    spread = rest.std(axis=1, ddof=1)
    noise = float(np.percentile(spread, 25))
    quiet = spread <= _QUIET_SPREAD * noise
    ref, where, pool = _quiet_windows(s)
    assert np.isclose(noise, ref), 'noise not rebuilt'
    starts = np.flatnonzero(quiet) * window
    assert np.array_equal(np.array([starts, starts + window]).T, where), \
        'quiet windows not rebuilt'
    return {'window': window, 'rest': rest, 'spread': spread,
            'quiet': quiet, 'noise': noise,
            'limit': _noise_limit(pool, len(s)), 'level': level}


def on_peak(signal: np.ndarray, sigma: float, n: int,
            window: int) -> np.ndarray:
    """
    Windows where the noise-free peaks rise above one noise SD.

    Parameters
    ----------
    signal : array-like, shape (N,)
        The noise-free peaks of the truth file.
    sigma : float
        The true noise standard deviation.
    n : int
        Number of whole windows.
    window : int
        Window length.

    Returns
    -------
    numpy.ndarray of bool, shape (n,)

    """
    a = np.abs(np.asarray(signal, float)[:n * window]).reshape(n, window)
    return a.max(axis=1) > sigma


def draw(path: str, title: str, x: np.ndarray, s: np.ndarray,
         truth=None) -> float:
    """
    Draw the figure of one signal.

    Parameters
    ----------
    path : str
        Where the PNG goes.
    title : str
        Figure title.
    x, s : array-like, shape (N,)
        Time axis and signal.
    truth : mapping, optional
        The contents of a synthetic ``<stem>__truth.npz``. Default None,
        a real signal.

    Returns
    -------
    float
        The noise.

    """
    s = np.asarray(s, float)
    st = steps(s)
    window, rest, spread = st['window'], st['rest'], st['spread']
    quiet, noise = st['quiet'], st['noise']
    n = len(spread)
    synth = truth is not None
    peak = np.zeros(n, bool)
    if synth:
        sigma = float(np.std(truth['noise']))
        peak = quiet & on_peak(truth['signal'], sigma, n, window)
    clean = quiet & ~peak

    fig, axs = plt.subplots(3, 1, figsize=(16, 11), sharex=True,
                            gridspec_kw={'height_ratios': [3, 1.5, 1.6]})
    ax = axs[0]
    for k in range(n):
        a, b = x[k * window], x[min((k + 1) * window, len(x) - 1)]
        col = QUIET if clean[k] else ONPEAK if peak[k] else OTHER
        ax.axvspan(a, b, color=col, alpha=0.35, lw=0)
    for k in range(n + 1):
        ax.axvline(x[min(k * window, len(x) - 1)], color='white', lw=1)
    ax.plot(x, s, color='0.25', lw=0.8)
    h = [Patch(color=QUIET, alpha=0.5), Patch(color=OTHER)]
    lab = ['quiet', 'not quiet']
    if synth:
        lo = float(np.min(s))
        for q in json.loads(str(truth['peaks'])):
            if q['t0_disturbance'] and q['height'] < 0:
                continue
            a = q['tc'] if q['t0_disturbance'] else q['apex']
            ax.plot(x[int(round(a))], lo, '^', color='k', ms=7)
        h.insert(1, Patch(color=ONPEAK, alpha=0.5))
        h.append(plt.Line2D([], [], marker='^', color='k', ls=''))
        lab = ['quiet', 'quiet, on a true peak', 'not quiet', 'true peak']
    ax.legend(h, lab, fontsize=11, loc='lower right',
              bbox_to_anchor=(1, 1), ncol=len(h), frameon=False)
    ax.set_title(f'{quiet.sum()} of {n} windows of {window} samples are '
                 'quiet', fontsize=13, loc='left')
    ax.set_ylabel('signal', fontsize=12)

    ax = axs[1]
    for k in range(n):
        col = QUIET if clean[k] else ONPEAK if peak[k] else '0.75'
        ax.plot(x[k * window:(k + 1) * window], rest[k], color=col, lw=0.7)
    lo, hi = float(rest[quiet].min()), float(rest[quiet].max())
    ax.axhspan(lo, hi, color=QUIET, alpha=0.12, lw=0)
    if hi > lo:
        top = 1.3 * max(hi, -lo)
        ax.set_ylim(-top, top)
    ax.set_ylabel('signal minus\nits line', fontsize=11)
    ax.set_title('noise in the quiet windows: from its lowest to its '
                 f'highest point {hi - lo:.3g}; smallest prominence of a '
                 f'peak {st["limit"]:.3g}', fontsize=12, loc='left')

    ax = axs[2]
    xc = x[np.arange(n) * window + window // 2]
    ax.plot(xc[clean], spread[clean], 'o', color=QUIET, ms=5, label='quiet')
    if synth:
        ax.plot(xc[peak], spread[peak], 'o', color=ONPEAK, ms=5,
                label='quiet, on a true peak')
    ax.plot(xc[~quiet], spread[~quiet], 'o', color='0.6', ms=5,
            label='not quiet')
    ax.axhline(noise, color='k', lw=1.2, label=f'noise = {noise:.3g}')
    ax.axhline(_QUIET_SPREAD * noise, color=LIMIT, lw=1.2,
               label=f'quiet below {_QUIET_SPREAD} x noise')
    if synth:
        ax.axhline(sigma, color='k', lw=1.2, ls='--',
                   label=f'true noise = {sigma:.3g}')
    ax.axhline(st['level'], color=LEVEL, lw=1.6, ls=':',
               label=f'noise_level, for the smoothing = {st["level"]:.3g}')
    ax.set_ylabel('spread of\neach window', fontsize=11)
    ax.set_xlabel('time', fontsize=12)
    ax.legend(fontsize=10, loc='upper center', bbox_to_anchor=(0.5, -0.28),
              ncol=7, frameon=False)
    ax.set_yscale('log')
    fig.suptitle(title, fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)
    return noise


def _one(args):
    f, name, truth_path, out = args
    warnings.simplefilter('ignore')
    x, s = ParsedData(f).data
    try:
        if truth_path is None:
            return name, draw(os.path.join(out, f'{name}.png'), name, x, s)
        with np.load(truth_path) as t:
            return name, draw(os.path.join(out, f'{name}.png'), name, x, s,
                              dict(t))
    except ValueError as e:
        return name, str(e)


def main() -> None:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('kind', choices=('prod', 'synth'))
    ap.add_argument('--dataset', help='synthetic set (synth)')
    ap.add_argument('--data', help='folder of real signals (prod)')
    ap.add_argument('--out', required=True)
    ap.add_argument('--workers', type=int, default=8)
    a = ap.parse_args()
    if a.kind == 'synth' and not a.dataset:
        ap.error('synth needs --dataset')
    if a.kind == 'prod' and not a.data:
        ap.error('prod needs --data')
    os.makedirs(a.out, exist_ok=True)
    if a.kind == 'synth':
        jobs = []
        for f in sorted(glob.glob(os.path.join(a.dataset, 'signals',
                                               '*.txt'))):
            stem = os.path.basename(f)[:-4]
            jobs.append((f, stem, os.path.join(
                a.dataset, 'truth', f'{stem}__truth.npz'), a.out))
    else:
        jobs = [(f, os.path.relpath(f, a.data)[:-4].replace(os.sep, '__'),
                 None, a.out)
                for f in sorted(glob.glob(os.path.join(a.data, '*',
                                                       '*.txt')))]
    if not jobs:
        raise SystemExit('no signal found')
    with ProcessPoolExecutor(a.workers) as ex:
        res = list(ex.map(_one, jobs, chunksize=4))
    bad = [r for r in res if isinstance(r[1], str)]
    print(f'{len(res) - len(bad)} figures -> {a.out}; failed: {bad}')


if __name__ == '__main__':
    main()
