"""
Where `weaselytics.utils.noise_level` measures the noise, one figure per
signal.

`noise_level` cuts the signal into windows, flags the samples that stand
out from a rolling mean, and takes the median, over the windows with no
flagged sample, of the standard deviation about a straight line. Its
steps are rebuilt here with the window `noise_level` uses by default and
the ``min_run`` that `_relevant_regions` passes; the result must equal
the package's, or the script stops.

Three panels: the signal with the windows used (green) and rejected
(grey) and the flagged samples; the flagging, the signal minus its
rolling mean against its limit; the standard deviation of each window
and their median.

On a synthetic set the truth file (``y = baseline + signal + noise``)
adds: a used window is pink instead of green when the noise-free peaks
rise above one true noise standard deviation in it (the one is chosen);
the true peaks; and, in the last panel, the same measure on the true
noise alone and the true noise standard deviation.

Usage
-----
python tools/synthetic/noise_windows.py synth --dataset DATASET --out DIR
python tools/synthetic/noise_windows.py prod --data DATA --out DIR
"""

import argparse
import glob
import inspect
import json
import os
import warnings
from concurrent.futures import ProcessPoolExecutor

import matplotlib
import numpy as np

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from scipy.ndimage import convolve1d  # noqa: E402

import weaselytics.baseline as B  # noqa: E402
from weaselytics.parsers import ParsedData  # noqa: E402
from weaselytics.utils import _runs, noise_level  # noqa: E402

USED, ONPEAK, REJECTED, FLAG = '#1b9e77', '#e7298a', '0.85', '#d95f02'
WINDOW = inspect.signature(noise_level).parameters['window'].default
MIN_RUN = B._MIN_WIDTH


def window_sd(s: np.ndarray, window: int = WINDOW) -> np.ndarray:
    """
    Standard deviation about a straight line in each window.

    Parameters
    ----------
    s : array-like, shape (N,)
        The signal.
    window : int, optional
        Window length. Default that of `noise_level`.

    Returns
    -------
    numpy.ndarray, shape (N // window,)
        One value per whole window, as `noise_level` computes it.

    """
    s = np.asarray(s, float)
    n = len(s) // window
    seg = s[:n * window].reshape(n, window)
    seg = seg - seg[:, :1]
    t = np.arange(window) - (window - 1) / 2.
    slopes = seg @ t / (t @ t)
    rest = seg - seg.mean(axis=1, keepdims=True) - np.outer(slopes, t)
    return np.sqrt(np.sum(rest ** 2, axis=1) / (window - 2))


def steps(s: np.ndarray, window: int = WINDOW, min_run: int = MIN_RUN
          ) -> dict:
    """
    The steps of `noise_level`, kept for the figure.

    Parameters
    ----------
    s : array-like, shape (N,)
        The signal.
    window : int, optional
        Window length. Default that of `noise_level`.
    min_run : int, optional
        Shortest run of flagged samples. Default that of
        `_relevant_regions`.

    Returns
    -------
    dict
        ``diff`` (signal minus rolling mean), ``limit`` (the last flag
        limit), ``flagged`` (bool per sample), ``free`` (bool per
        window), ``sd`` (per window) and ``noise`` (the estimate).

    Raises
    ------
    ValueError
        If no window is free of flagged samples, as `noise_level`.
    AssertionError
        If the estimate differs from `noise_level`'s.

    """
    s = np.asarray(s, float)
    w = np.ones(window)
    if window % 2 == 0:
        w = np.concatenate(([0.5], np.ones(window - 1), [0.5]))
    diff = s - convolve1d(s, w / window)
    flagged = np.zeros(len(s), bool)
    for _ in range(100):
        limit = 3. * np.sqrt(np.mean(diff[~flagged] ** 2))
        new = _runs(diff > limit, min_run) | _runs(diff < -limit, min_run)
        if np.array_equal(new, flagged):
            break
        flagged = new
    n = len(s) // window
    free = ~flagged[:n * window].reshape(n, window).any(axis=1)
    if not free.any():
        raise ValueError('no window is free of peaks')
    sd = window_sd(s, window)
    noise = float(np.median(sd[free]))
    assert np.isclose(noise, noise_level(s, window=window,
                                         min_run=min_run)), 'mismatch'
    return {'diff': diff, 'limit': float(limit), 'flagged': flagged,
            'free': free, 'sd': sd, 'noise': noise}


def on_peak(signal: np.ndarray, sigma: float, n: int,
            window: int = WINDOW) -> np.ndarray:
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
    window : int, optional
        Window length. Default that of `noise_level`.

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
        The noise estimate.

    """
    s = np.asarray(s, float)
    st = steps(s)
    free, sd, noise = st['free'], st['sd'], st['noise']
    n = len(sd)
    synth = truth is not None
    if synth:
        sigma = float(np.std(truth['noise']))
        peak = free & on_peak(truth['signal'], sigma, n)
        sd_true = window_sd(truth['noise'])
    else:
        peak = np.zeros(n, bool)
    clean = free & ~peak

    fig, axs = plt.subplots(3, 1, figsize=(16, 11), sharex=True,
                            gridspec_kw={'height_ratios': [3, 1.3, 1.6]})
    ax = axs[0]
    for k in range(n):
        a, b = x[k * WINDOW], x[min((k + 1) * WINDOW, len(x) - 1)]
        col = USED if clean[k] else ONPEAK if peak[k] else REJECTED
        ax.axvspan(a, b, color=col, alpha=0.35, lw=0)
    for k in range(n + 1):
        ax.axvline(x[min(k * WINDOW, len(x) - 1)], color='white', lw=1)
    ax.plot(x, s, color='0.25', lw=0.8)
    ax.plot(x[st['flagged']], s[st['flagged']], '.', color=FLAG, ms=4)
    h = [Patch(color=USED, alpha=0.5), Patch(color=REJECTED),
         plt.Line2D([], [], marker='.', color=FLAG, ls='')]
    lab = ['window used', 'window rejected', 'flagged as peak']
    head = (f'{free.sum()} of {n} windows of {WINDOW} samples used '
            f'(green); grey windows hold a flagged sample (orange)')
    if synth:
        lo = float(np.min(s))
        for q in json.loads(str(truth['peaks'])):
            if q['t0_disturbance'] and q['height'] < 0:
                continue
            a = q['tc'] if q['t0_disturbance'] else q['apex']
            ax.plot(x[int(round(a))], lo, '^', color='k', ms=7)
        h[0:1] = [Patch(color=USED, alpha=0.5),
                  Patch(color=ONPEAK, alpha=0.5)]
        h.append(plt.Line2D([], [], marker='^', color='k', ls=''))
        lab = ['used, clean', 'used, on a true peak', 'rejected',
               'flagged as peak', 'true peak']
        head = (f'{free.sum()} of {n} windows used: {clean.sum()} clean '
                f'(green), {peak.sum()} on a true peak (pink); grey: '
                f'rejected')
    ax.legend(h, lab, fontsize=11, loc='upper right')
    ax.set_title(head, fontsize=13, loc='left')
    ax.set_ylabel('signal', fontsize=12)
    ax = axs[1]
    ax.plot(x, st['diff'], color='0.4', lw=0.6)
    ax.axhline(st['limit'], color=FLAG, lw=1)
    ax.axhline(-st['limit'], color=FLAG, lw=1)
    ax.set_ylabel('signal minus\nrolling mean', fontsize=11)
    ax.set_title(f'flagging: runs of {MIN_RUN}+ samples beyond +-3 rms = '
                 f'+-{st["limit"]:.3g}', fontsize=12, loc='left')
    ax = axs[2]
    xc = x[np.arange(n) * WINDOW + WINDOW // 2]
    ax.plot(xc[clean], sd[clean], 'o', color=USED, ms=4,
            label='used, clean' if synth else 'used')
    if synth:
        ax.plot(xc[peak], sd[peak], 'o', color=ONPEAK, ms=4,
                label='used, on a true peak')
    ax.plot(xc[~free], sd[~free], 'o', color='0.6', ms=4, label='rejected')
    ax.axhline(noise, color='k', lw=1.2, label=f'estimate = {noise:.4g}')
    if synth:
        ax.plot(xc, sd_true, 'x', color='k', ms=4,
                label='true noise alone, same window')
        ax.axhline(sigma, color='k', lw=1.2, ls='--',
                   label=f'true noise SD = {sigma:.4g}')
        ax.set_title(f'estimate / true = {noise / sigma:.2f}', fontsize=12,
                     loc='left')
    ax.set_ylabel('SD about a line\nin each window', fontsize=11)
    ax.set_xlabel('time', fontsize=12)
    ax.legend(fontsize=10, loc='upper right', ncol=2 if synth else 1)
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
