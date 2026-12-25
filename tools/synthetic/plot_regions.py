"""
Peaks and relevant regions of every signal of a set.

One figure per signal, two panels:

* the peaks, one bar per peak of `weaselytics.regions.locate_peaks`, the
  bracket ``apex +- ceil(0.85 w)``, without the peaks whose bar starts
  within the first `_MIN_WINDOW` samples, which `_relevant_regions`
  drops; the narrowest peak left gets no region and its bar is drawn
  empty;
* the regions `weaselytics.baseline._relevant_regions` returns, with
  their decimation. Giving each sample to the narrowest bar that holds it
  must give them back exactly, or the script stops.

On a synthetic set the truth file adds:

* the theoretical region of each true peak, the bracket the code aims
  for, ``apex +- ceil(0.85 FWHM)`` on the true apex and FWHM, drawn in
  black;
* each bar coloured sample by sample, green inside a theoretical region
  and orange outside;
* copies of the figures in ``hump/`` (a kept bar entirely outside the
  theoretical regions), ``too_wide/`` (a kept bar partly inside them but
  more than half outside, the half chosen) and ``missed_peak/`` (a true
  peak with no detected apex within its own FWHM). A signal can be in
  several.

The true peaks are the drawn peaks (``apex``, ``fwhm_true_points``) and
the positive lobe of the t0 disturbance (``tc``, ``fwhm_points``). The dip is
not a peak.

Usage
-----
python tools/synthetic/plot_regions.py synth --dataset DATASET --out DIR
python tools/synthetic/plot_regions.py prod --data DATA --out DIR

``DATASET`` holds ``signals/`` and ``truth/`` (synth_dataset.py);
``DATA`` holds one folder of ``.txt`` files per compound.
"""

import argparse
import glob
import json
import os
import shutil
import warnings
from concurrent.futures import ProcessPoolExecutor

import matplotlib
import numpy as np

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402

import weaselytics.baseline as B  # noqa: E402
from weaselytics.parsers import ParsedData  # noqa: E402
from weaselytics.regions import _MIN_WINDOW, locate_peaks  # noqa: E402
from weaselytics.utils import merge_intervals  # noqa: E402

REAL, FAKE, PLAIN = '#1b9e77', '#d95f02', '#386cb0'
LEFT_OUT = '#e7298a'
# Half-width of a region, in FWHM, as `_relevant_regions` sets it.
_HALF = B._FWHM_TO_HALF_PEAK
FOLDERS = ('hump', 'too_wide', 'missed_peak')


def true_peaks(peaks: list[dict]) -> list[tuple[float, float]]:
    """
    Position and FWHM of the true peaks of a truth file.

    Parameters
    ----------
    peaks : list of dict
        The ``peaks`` entry of a ``<stem>__truth.npz``.

    Returns
    -------
    list of (float, float)
        Apex and FWHM in samples, of the peaks and of the positive lobe
        of the t0 disturbance; the negative lobe is left out.

    """
    out = []
    for q in peaks:
        if q['t0_disturbance']:
            if q['height'] > 0:
                out.append((q['tc'], q['fwhm_points']))
        else:
            out.append((q['apex'], q['fwhm_true_points']))
    return out


def brackets(y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray,
                                     np.ndarray, np.ndarray, np.ndarray,
                                     int]:
    """
    The bars `_relevant_regions` splits, and the regions it returns.

    Parameters
    ----------
    y : array-like, shape (N,)
        The signal.

    Returns
    -------
    peaks : numpy.ndarray of int
        Detected apexes.
    widths : numpy.ndarray
        Their FWHM, in samples.
    br : numpy.ndarray of int, shape (M, 2)
        One bracket per peak, unclipped.
    keep : numpy.ndarray of bool
        False for the narrowest peak, which gets no region.
    regions : numpy.ndarray of int, shape (R, 2)
        The regions `_relevant_regions` returns (empty for None).
    sampling : numpy.ndarray of int, shape (R,)
        Their decimation (empty without regions).
    scut : int
        Its signal cutoff.

    Raises
    ------
    AssertionError
        If splitting the brackets does not give back the regions.

    """
    regions, sampling, scut = B._relevant_regions(y)
    if regions is None:
        regions, sampling = np.zeros((0, 2), int), np.zeros(0, int)
    p, w, _ = locate_peaks(y)
    buf = np.ceil(_HALF * w).astype(int)
    # `_relevant_regions` drops these before it takes the narrowest.
    early = p - buf < _MIN_WINDOW
    p, w, buf = p[~early], w[~early], buf[~early]
    br = np.array([p - buf, p + buf]).T.reshape(-1, 2)
    keep = (w > np.min(w)) if len(w) else np.zeros(0, bool)
    rebuilt, steps = [], []
    if len(p):
        # Each sample goes to the narrowest bar that holds it.
        i = np.arange(scut - 1)[:, None]
        held = (i >= br[:, 0]) & (i < br[:, 1])
        cost = np.where(held, w, np.inf)
        of = np.where(held.any(axis=1), cost.argmin(axis=1), -1)
        cuts = np.r_[0, np.flatnonzero(np.diff(of)) + 1, len(of)]
        for a, b in zip(cuts[:-1], cuts[1:]):
            if a < b and of[a] >= 0 and keep[of[a]]:
                rebuilt.append((a, b))
                steps.append(np.ceil(buf[of[a]] / np.min(w)))
    assert np.array_equal(np.array(rebuilt, int).reshape(-1, 2), regions), \
        'regions not rebuilt'
    assert np.array_equal(steps, sampling), 'decimation not rebuilt'
    return p, w, br, keep, regions, sampling, int(scut)


def theory_mask(tp: list[tuple[float, float]], n: int
                ) -> tuple[np.ndarray, np.ndarray]:
    """
    Theoretical regions of the true peaks.

    Parameters
    ----------
    tp : list of (float, float)
        Apex and FWHM of each true peak, as `true_peaks`.
    n : int
        Length of the signal.

    Returns
    -------
    tb : numpy.ndarray of int, shape (K, 2)
        ``apex +- ceil(0.85 FWHM)`` per true peak, clipped to the signal.
    mask : numpy.ndarray of bool, shape (N,)
        True inside any of them.

    """
    tb = np.array([[int(round(a)) - int(np.ceil(_HALF * fw)),
                    int(round(a)) + int(np.ceil(_HALF * fw))]
                   for a, fw in tp], dtype=int).reshape(-1, 2)
    tb = np.clip(tb, 0, n - 1)
    mask = np.zeros(n, bool)
    for a, b in tb:
        mask[a:b + 1] = True
    return tb, mask


def classify(p: np.ndarray, br: np.ndarray, keep: np.ndarray,
             tp: list[tuple[float, float]], mask: np.ndarray) -> dict:
    """
    The folders a synthetic signal goes into.

    Parameters
    ----------
    p, br, keep : numpy.ndarray
        As `brackets` returns them.
    tp : list of (float, float)
        The true peaks, as `true_peaks`.
    mask : numpy.ndarray of bool
        The theoretical regions, as `theory_mask`.

    Returns
    -------
    dict
        ``hump``, ``too_wide`` and ``missed_peak``, each a bool.

    """
    cb = np.clip(br, 0, len(mask) - 1)
    out = [1. - mask[a:b + 1].mean() for (a, b), k in zip(cb, keep) if k]
    return {'hump': any(f == 1. for f in out),
            'too_wide': any(0.5 < f < 1. for f in out),
            'missed_peak': any(not any(abs(a - q) <= fw for q in p)
                               for a, fw in tp)}


def _lanes(br: np.ndarray) -> np.ndarray:
    """Row of each interval, so that overlapping ones do not share it."""
    order = np.argsort(br[:, 0])
    ends, rows = [], np.empty(len(br), int)
    for i in order:
        a, b = br[i]
        for k, e in enumerate(ends):
            if a > e:
                ends[k] = b
                rows[i] = k
                break
        else:
            ends.append(b)
            rows[i] = len(ends) - 1
    return rows


def _runs(a: int, b: int, mask: np.ndarray) -> list[tuple[int, int, bool]]:
    """Runs of `mask` over samples a to b inclusive."""
    m = mask[a:b + 1]
    edges = np.flatnonzero(np.diff(m.astype(int))) + 1
    starts = np.r_[0, edges]
    ends = np.r_[edges, len(m)] - 1
    return [(a + s, a + e, bool(m[s])) for s, e in zip(starts, ends)]


def draw(path: str, title: str, x: np.ndarray, y: np.ndarray,
         tp: list[tuple[float, float]] | None = None) -> dict | None:
    """
    Draw the figure of one signal.

    Parameters
    ----------
    path : str
        Where the PNG goes.
    title : str
        Figure title.
    x, y : array-like, shape (N,)
        Time axis and signal.
    tp : list of (float, float), optional
        The true peaks of a synthetic signal. Default None, a real one.

    Returns
    -------
    dict or None
        The folders of a synthetic signal (`classify`), None otherwise.

    """
    y = np.asarray(y, float)
    n = len(y)
    p, w, br, keep, regions, sampling, scut = brackets(y)
    cb = np.clip(br, 0, n - 1)
    synth = tp is not None
    if synth:
        tb, mask = theory_mask(tp, n)
    else:
        tb, mask = np.zeros((0, 2), int), np.ones(n, bool)

    def xi(i):
        return x[int(np.clip(i, 0, n - 1))]

    lo, hi = float(np.min(y)), float(np.max(y))
    span = hi - lo if hi > lo else 1.
    step = 0.07 * span
    rows = _lanes(br) if len(br) else np.zeros(0, int)
    trows = _lanes(tb) if len(tb) else np.zeros(0, int)
    n_t = int(trows.max()) + 1 if len(tb) else 0
    n_b = int(rows.max()) + 1 if len(br) else 1

    fig, (ax0, ax1) = plt.subplots(2, 1, figsize=(16, 9), sharex=True)
    for ax in (ax0, ax1):
        ax.plot(x, y, color='0.35', lw=0.9, zorder=2)
        if scut < n:
            ax.axvline(x[scut - 1], color='0.2', ls=':', lw=1.2)
        if synth:
            for a, _ in tp:
                ax.plot(xi(a), lo - 0.06 * span, '^', color='k', ms=7,
                        zorder=4)
        ax.set_ylabel('signal', fontsize=12)
    for j, (a, b) in enumerate(tb):
        yy = hi + (trows[j] + 1) * step
        ax0.plot([xi(a), xi(b)], [yy, yy], color='k', lw=2,
                 solid_capstyle='butt')
    hb = 0.55 * step
    for i, (a, b) in enumerate(cb):
        yy = hi + (n_t + rows[i] + 1) * step
        for s0, e0, inside in _runs(a, b, mask):
            col = (REAL if inside else FAKE) if synth else PLAIN
            # A piece ends where the next starts, so a bar has no gap.
            x0, x1 = xi(s0), xi(min(e0 + 1, b))
            face = col if keep[i] else 'white'
            ax0.add_patch(Rectangle((x0, yy - hb / 2), x1 - x0, hb,
                                    facecolor=face, edgecolor=col,
                                    lw=0 if keep[i] else 1.5, zorder=3))
        ax0.plot([x[p[i]]] * 2, [y[p[i]], yy], color='0.5', lw=0.8,
                 ls=':')
    ax0.set_ylim(lo - 0.12 * span, hi + (n_t + n_b + 1.5) * step)
    ax0.set_title(f'{len(br)} detected '
                  f'peak{"s" if len(br) != 1 else ""}', fontsize=13,
                  loc='left')
    for (a, b), k in zip(regions, sampling):
        ax1.axvspan(xi(a), xi(b), facecolor=PLAIN, alpha=0.3, zorder=1,
                    edgecolor='white', lw=1.5)
        ax1.text((xi(a) + xi(b)) / 2, hi + 0.04 * span, str(k),
                 ha='center', fontsize=9, clip_on=True)
    for a, b in cb[~keep]:
        ax1.axvspan(xi(a), xi(b), color=LEFT_OUT, alpha=0.3, zorder=1,
                    lw=0)
    if len(tb):
        for a, b in merge_intervals(tb):
            ax1.plot([xi(a), xi(b)], [lo - 0.10 * span] * 2, color='k',
                     lw=2, solid_capstyle='butt')
    ax1.set_ylim(lo - 0.14 * span, hi + 0.1 * span)
    ax1.set_title(f'{len(regions)} '
                  f'region{"s" if len(regions) != 1 else ""}, with the '
                  'decimation on top',
                  fontsize=13, loc='left')
    ax1.set_xlabel('time', fontsize=12)
    empty = Patch(facecolor='white', edgecolor='0.3' if synth else PLAIN,
                  lw=1.5)
    if synth:
        h = [Line2D([], [], color='k', lw=2), Patch(color=REAL),
             Patch(color=FAKE), empty, Patch(color=PLAIN, alpha=0.4),
             Patch(color=LEFT_OUT, alpha=0.4),
             Line2D([], [], marker='^', color='k', ls=''),
             Line2D([], [], color='0.2', ls=':')]
        lab = ['theoretical region', 'bar inside it', 'bar outside it',
               'empty bar: narrowest, no region', 'region',
               'narrowest, left out', 'true peak', 'scut']
    else:
        h = [Patch(color=PLAIN), empty, Patch(color=PLAIN, alpha=0.4),
             Patch(color=LEFT_OUT, alpha=0.4),
             Line2D([], [], color='0.2', ls=':')]
        lab = ['bar', 'empty bar: narrowest, no region', 'region',
               'narrowest, left out', 'scut']
    fig.legend(h, lab, fontsize=11, loc='lower center', ncol=len(h),
               frameon=False)
    fig.suptitle(title, fontsize=13)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path, dpi=100)
    plt.close(fig)
    return classify(p, br, keep, tp, mask) if synth else None


def _prod_one(args):
    f, data, out = args
    warnings.simplefilter('ignore')
    name = os.path.relpath(f, data)[:-4].replace(os.sep, '__')
    x, y = ParsedData(f).data
    draw(os.path.join(out, f'{name}.png'), name, x, y)
    return name, None


def _synth_one(args):
    f, dataset, out = args
    warnings.simplefilter('ignore')
    stem = os.path.basename(f)[:-4]
    x, y = ParsedData(f).data
    with np.load(os.path.join(dataset, 'truth',
                              f'{stem}__truth.npz')) as t:
        tp = true_peaks(json.loads(str(t['peaks'])))
    return stem, draw(os.path.join(out, f'{stem}.png'), stem, x, y, tp)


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
        files = sorted(glob.glob(os.path.join(a.dataset, 'signals',
                                              '*.txt')))
        jobs = [(f, a.dataset, a.out) for f in files]
        fn = _synth_one
    else:
        files = sorted(glob.glob(os.path.join(a.data, '*', '*.txt')))
        jobs = [(f, a.data, a.out) for f in files]
        fn = _prod_one
    if not files:
        raise SystemExit('no signal found')
    with ProcessPoolExecutor(a.workers) as ex:
        res = list(ex.map(fn, jobs, chunksize=4))
    print(f'{len(res)} figures -> {a.out}')
    if a.kind == 'synth':
        for sub in FOLDERS:
            d = os.path.join(a.out, sub)
            shutil.rmtree(d, ignore_errors=True)
            os.makedirs(d)
            for stem, flags in res:
                if flags[sub]:
                    shutil.copy2(os.path.join(a.out, f'{stem}.png'), d)
            print(f'{sub}: {sum(f[sub] for _, f in res)} signals')


if __name__ == '__main__':
    main()
