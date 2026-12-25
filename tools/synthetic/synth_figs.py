#!/usr/bin/python3
"""
Render the per-signal review figures of a synthetic dataset.

Two figures for every signal:

``r2_plots/<stem>_r2.png``
    The production autocorrelation figure of ``plot.r2_plots``, with the
    true optimum added as a green dashed line across every panel, and
    the best cutoff in the kept region as a gold one.

``images/<stem>.png``
    The chromatogram with the known baseline, the baseline the pipeline
    selected, the baseline at the best cutoff in the kept region, and
    the baseline at the true optimum, over the corresponding corrected
    traces and the baseline error of each. The title gives the error
    lost by the region (gold against green) and by the pick (red against
    gold). When the selection raises, the selected baseline is absent
    and the figure says so; the true optimum is still drawn. The gold
    curve needs a surviving region and a diagnostic file.

Both are rebuilt from ``<stem>__diag.npz`` in the diagnostics directory
and from the r2 cache, by default ``DATASET/diag`` and
``DATASET/r2_cache``, so neither the autocorrelation sweep nor the error
curve is recomputed. Only the two final BEADS corrections are run per
signal, which are milliseconds. Signals with no diagnostic file have
their curve read from the cache and their error curve recomputed, which
is the expensive path.

The cache directory is used as given and is expected to be the one
`synth_diag` filled: on a miss ``_r2_array_cached`` deletes every entry
sharing the stem before writing.

Usage
-----
python tools/synthetic/synth_figs.py DATASET_DIR [--workers 8] [--pattern GLOB]
    [--diag-dir DIR] [--cache-dir DIR] [--out-dir DIR]
"""

import argparse
import contextlib
import fnmatch
import io
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from glob import glob

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patheffects import withStroke  # noqa: E402
from pybaselines import Baseline  # noqa: E402
from synth_diag import best_kept, error_curve, true_optimum  # noqa: E402

from weaselytics.baseline import (  # noqa: E402
    _custom_beads,
    _log_transform,
    _r2_array_cached,
    _relevant_regions,
)
from weaselytics.parsers import ParsedData  # noqa: E402
from weaselytics.plot import r2_plots  # noqa: E402
from weaselytics.segmentation import (  # noqa: E402
    classify_segments,
    detect_dips,
    dip_curve,
    dips_to_mask,
    pelt_linear,
    segment_features,
    select_center,
    trim_plateaus,
)

# Stride of the error-curve grid, matching `synth_diag` so a recomputed
# optimum is the one that function would have recorded.
STRIDE = 4
_TRUE = 'tab:green'
_SEL = 'tab:red'
_KEPT = '#E0A000'
# Drawing style per curve, so curves that coincide stay visible. The
# true optimum is wide and solid at the back, the selection thin on top.
_BEST_STYLE = dict(ls='-', lw=4.0, alpha=.45, zorder=1)
_KEPT_STYLE = dict(ls='-.', lw=1.8, zorder=3.5)
_SEL_STYLE = dict(ls='--', lw=1.4, zorder=4)
# Height of `plot.r2_plots`, 9.6 in at 100 dpi, so the chromatogram
# beside it in the merged figure is as tall as it.
_R2_HEIGHT_PX = 960
_DPI = 115


def _beads_at(x, s, fcut, regions, sampling, parabola_len):
    """Fit one baseline at a given cutoff, or None when it fails."""
    if not np.isfinite(fcut):
        return None
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            bl, _ = _custom_beads(
                Baseline(x_data=x), s, freq_cutoff=float(fcut),
                regions=(((None, None),) if regions is None else regions),
                sampling=(1 if regions is None else sampling),
                asymmetry=1.0, fit_parabola=True, alpha=1.0,
                parabola_len=parabola_len)
        return bl
    except Exception:
        return None


def _curve(stem, path, diag_dir, cache_dir, x, s, b_true, regions,
           sampling, scut):
    """
    Autocorrelation curve, sensitivity, grid and true optimum.

    Read from the stored diagnostic when there is one; otherwise
    recomputed.
    """
    z = _log_transform(s[:scut])
    npz = os.path.join(diag_dir, f'{stem}__diag.npz')
    if os.path.isfile(npz):
        d = np.load(npz)
        if {'fcuts', 'err'} <= set(d.files):
            fc_best, _ = true_optimum(d['fcuts'], d['err'], len(z))
        else:
            fc_best = np.nan
    else:
        grid = np.geomspace(0.00001, 0.5, num=1000, endpoint=False)[::STRIDE]
        with contextlib.redirect_stdout(io.StringIO()):
            err = error_curve(x, s, b_true, grid)
        fc_best, _ = true_optimum(grid, err, len(z))

    fcut_range = np.geomspace(0.00001, 0.5, num=1000, endpoint=False)
    kwargs = {'asymmetry': 1.0, 'fit_parabola': True, 'alpha': 1.0,
              'parabola_len': 3, 'regions': regions, 'sampling': sampling}
    with contextlib.redirect_stdout(io.StringIO()):
        r2_val, sens = _r2_array_cached(
            _custom_beads, Baseline(x_data=x[:scut]), z, fcut_range,
            param='freq_cutoff', cache_dir=cache_dir, path=path, workers=1,
            return_sensitivity=True, **kwargs)
    return fcut_range, r2_val, sens, len(z), fc_best


def _label_sides(labelled, obstacles, width):
    """
    Side of its line on which each vertical label is written.

    A label goes on the left. When a line, an edge of the panel or a
    label already placed is closer than its width there, it goes on the
    right if the right has more room.

    When neither side is wide enough the label still overlaps something.

    Parameters
    ----------
    labelled : sequence of float
        Positions of the lines to label, in pixels.
    obstacles : sequence of float
        Positions of every line and of the panel edges, in pixels.
    width : float
        Width of a label, in pixels.

    Returns
    -------
    sides : list of {'left', 'right'}
        One side per labelled line.

    """
    taken, sides = list(obstacles), []
    for x in labelled:
        left = min((x - o for o in taken if o < x), default=np.inf)
        right = min((o - x for o in taken if o > x), default=np.inf)
        side = 'left' if left >= width or left >= right else 'right'
        sides.append(side)
        taken.append(x - width if side == 'left' else x + width)
    return sides


def _mark_cutoffs(axes, cutoffs, selected):
    """Draw a line at each cutoff on every panel, labelled on the top."""
    top = axes[0]
    for fc, color, ls, _ in cutoffs:
        for axis in axes:
            axis.axvline(x=fc, c=color, ls=ls, lw=1.6, zorder=5)
    # Two cutoffs on the same grid point share the first label.
    named = list({fc: (fc, color, label)
                  for fc, color, _, label in reversed(cutoffs)}.values())
    texts = [top.annotate(f'{label} {fc:.3e}', xy=(fc, 0.06),
                          xycoords=('data', 'axes fraction'),
                          xytext=(-2, 0), textcoords='offset points',
                          color=color, fontsize=8, rotation=90,
                          ha='right', va='bottom', zorder=6,
                          path_effects=[withStroke(linewidth=2.5,
                                                   foreground='white')])
             for fc, color, label in named]
    if not texts:
        return
    renderer = top.figure.canvas.get_renderer()
    pad = 2 * top.figure.dpi / 72
    width = pad + max(t.get_window_extent(renderer).width for t in texts)

    def _px(fc):
        """Horizontal position of a cutoff, in pixels."""
        return float(top.transData.transform((fc, 0.))[0])

    lines = [_px(fc) for fc, *_ in cutoffs]
    if np.isfinite(selected):
        lines.append(_px(selected))
    box = top.get_window_extent(renderer)
    sides = _label_sides([_px(fc) for fc, *_ in named],
                         [*lines, box.x0, box.x1], width)
    for text, side in zip(texts, sides):
        if side == 'right':
            text.set_ha('left')
            text.set_position((2, 0))


def _loss_line(b_true, bl_best, bl_kept, bl_sel, sigma):
    """Title line of the error lost by the region and by the pick."""
    if bl_best is None or bl_kept is None or bl_sel is None:
        return ''
    best, kept, sel = (float(np.sqrt(np.mean((bl - b_true) ** 2)))
                       for bl in (bl_best, bl_kept, bl_sel))

    def _loss(v):
        """One loss, with its size in units of the noise."""
        if np.isfinite(sigma) and sigma > 0:
            return f'{v:.4f} ({v / sigma:.1f} sigma)'
        return f'{v:.4f}'

    return (f'lost by the region: {_loss(kept - best)} | '
            f'lost by the pick: {_loss(sel - kept)}')


def _chromatogram(x, s, b_true, bl_sel, bl_best, fcut, fc_best, scut,
                  stem, out_dir, stats, sigma, sig_true=None,
                  bl_kept=None, fc_kept=np.nan):
    """Signal with the known, selected and best-achievable baselines."""
    fig, ax = plt.subplots(3, 1, figsize=(11, _R2_HEIGHT_PX / _DPI),
                           sharex=True)
    ax[0].plot(x, s, lw=.7, color='0.35', label='signal')
    ax[0].plot(x, b_true, lw=1.6, color='tab:blue', zorder=3,
               label='true baseline')
    if bl_best is not None:
        ax[0].plot(x, bl_best, color=_TRUE, **_BEST_STYLE,
                   label=f'at the true optimum {fc_best:.3e}')
    if bl_kept is not None:
        ax[0].plot(x, bl_kept, color=_KEPT, **_KEPT_STYLE,
                   label=f'best in the kept region {fc_kept:.3e}')
    if bl_sel is not None:
        ax[0].plot(x, bl_sel, color=_SEL, **_SEL_STYLE,
                   label=f'as selected {fcut:.3e}')
    ax[0].axvline(x[min(scut, len(x) - 1)], color='k', ls='dotted', lw=1.1,
                  label=f'scut ({scut})')
    ax[0].set_ylabel('signal')
    ax[0].legend(fontsize=8)
    # Departures in units of the record's noise, as the rms over the
    # whole record, which dilutes a local defect by the record length,
    # and as the max, which is what the eye reads off the plot.
    def _pair(rms, mx):
        """The rms and max departures, in units of the noise."""
        if not (np.isfinite(rms) and np.isfinite(mx)):
            return 'n/a'
        return f'rms {rms:.1f}, max {mx:.1f} sigma'

    def _stats(bl):
        """Every reported departure of a fitted curve from the truth."""
        nan = float('nan')
        out = {'rms': nan, 'max': nan, 'rmse': nan, 'snr': nan,
               'area': nan}
        if bl is None:
            return out
        d = bl - b_true
        out['rmse'] = float(np.sqrt(np.mean(d ** 2)))
        peak = float(np.abs(d).max())
        if np.isfinite(sigma) and sigma > 0:
            out['rms'] = out['rmse'] / sigma
            out['max'] = peak / sigma
        e_diff, e_true = float(np.sum(d ** 2)), float(np.sum(b_true ** 2))
        if e_diff > 0 and e_true > 0:
            out['snr'] = 10. * np.log10(e_true / e_diff)
        if sig_true is not None:
            a_true = float(np.trapezoid(sig_true, x))
            a_fit = float(np.trapezoid(s - bl, x))
            if abs(a_true) > 1e-9 * (abs(a_fit) + 1.):
                out['area'] = 100. * (a_fit - a_true) / a_true
        return out

    # A signal that selects nothing has no row in the summary, but its
    # optimum does not depend on the selection: fill green from the
    # curve already fitted here.
    if not np.isfinite(stats['t_rms']):
        stats = dict(stats)
        for k, v in _stats(bl_best).items():
            stats['t_' + k] = v

    def _line(tag, pre, drawn):
        """Title line comparing one fitted baseline with the true one."""
        if drawn is None:
            return f'{tag}: nothing selected'
        rms, mx = stats[pre + '_rms'], stats[pre + '_max']
        out = f'{tag} vs true: {_pair(rms, mx)}'
        rmse, snr, area = (stats[pre + '_rmse'], stats[pre + '_snr'],
                           stats[pre + '_area'])
        if np.isfinite(rmse):
            out += f' | rmse {rmse:.4f}'
        if np.isfinite(snr):
            out += f' | SNR {snr:.1f} dB'
        if np.isfinite(area):
            out += f' | area {area:+.2f}%'
        return out

    title = (f'{stem}\n{_line("green", "t", bl_best)}\n'
             f'{_line("red", "s", bl_sel)}')
    lost = _loss_line(b_true, bl_best, bl_kept, bl_sel, sigma)
    ax[0].set_title(f'{title}\n{lost}' if lost else title, fontsize=8.5)

    ax[1].plot(x, s - b_true, lw=1.2, color='tab:blue', zorder=3,
               label='corrected with the true baseline')
    if bl_best is not None:
        ax[1].plot(x, s - bl_best, color=_TRUE, **_BEST_STYLE,
                   label='corrected at the true optimum')
    if bl_kept is not None:
        ax[1].plot(x, s - bl_kept, color=_KEPT, **_KEPT_STYLE,
                   label='corrected at the best in the kept region')
    if bl_sel is not None:
        ax[1].plot(x, s - bl_sel, color=_SEL, **_SEL_STYLE,
                   label='corrected as selected')
    ax[1].axhline(0, color='k', lw=.6)
    ax[1].set_ylabel('corrected')
    ax[1].legend(fontsize=8)

    # The baseline error carries no noise, so curves that differ by less
    # than the noise come apart here; the grey band is +-sigma of it.
    if np.isfinite(sigma):
        ax[2].axhspan(-sigma, sigma, color='0.85', zorder=0,
                      label=f'noise, +-{sigma:.3f}')
    ax[2].axhline(0, color='tab:blue', lw=1.2, zorder=3,
                  label='true baseline')
    if bl_best is not None:
        ax[2].plot(x, bl_best - b_true, color=_TRUE, **_BEST_STYLE,
                   label='at the true optimum')
    if bl_kept is not None:
        ax[2].plot(x, bl_kept - b_true, color=_KEPT, **_KEPT_STYLE,
                   label='at the best in the kept region')
    if bl_sel is not None:
        ax[2].plot(x, bl_sel - b_true, color=_SEL, **_SEL_STYLE,
                   label='as selected')
    ax[2].set_xlabel('sample')
    ax[2].set_ylabel('error')
    ax[2].legend(fontsize=8)
    fig.tight_layout(pad=0.4, h_pad=0.3)
    outdir = os.path.join(out_dir, 'images')
    os.makedirs(outdir, exist_ok=True)
    fig.savefig(os.path.join(outdir, f'{stem}.png'), dpi=_DPI)
    plt.close(fig)


def one(job):
    """Render both figures for a single signal."""
    stem, path, dataset, diag_dir, cache_dir, out_dir, stats = job
    try:
        x, s = ParsedData(path).data
        b_true = np.load(os.path.join(dataset, 'truth',
                                      f'{stem}__truth.npz'))['baseline']
        regions, sampling, scut = _relevant_regions(s)
        fcut_range, r2_val, sens, n_used, fc_best = _curve(
            stem, path, diag_dir, cache_dir, x, s, b_true, regions,
            sampling, scut)

        segments = classify_segments(
            segment_features(fcut_range, r2_val, pelt_linear(r2_val)))
        flat = np.zeros(len(fcut_range), dtype=bool)
        for seg in segments:
            if seg['flat']:
                flat[seg['start']:seg['end']] = True
        dips = detect_dips(fcut_range, r2_val)
        trim = trim_plateaus(fcut_range, segments, dips, n_used,
                             exclude_past_drop=True,
                             sensitivity=sens)
        fcut = select_center(fcut_range, trim['surviving'])
        selected = np.nan if fcut is None else float(fcut)
        r2_at = (np.nan if fcut is None
                 else float(r2_val[int(np.argmin(
                     np.abs(fcut_range - selected)))]))

        fc_kept = np.nan
        npz = os.path.join(diag_dir, f'{stem}__diag.npz')
        if os.path.isfile(npz):
            with np.load(npz) as d:
                if {'fcuts', 'err'} <= set(d.files):
                    fc_kept, _ = best_kept(fcut_range, trim['surviving'],
                                           d['fcuts'], d['err'], n_used)

        real_savefig = plt.savefig

        def savefig(*a, **k):
            """
            Mark the true optimum and the best cutoff in the kept region
            on every panel, then save as production does.
            """
            _mark_cutoffs(plt.gcf().axes, [c for c in (
                (fc_best, _TRUE, (0, (6, 3)), 'true optimum'),
                (fc_kept, _KEPT, '-.', 'best in the kept region'))
                if np.isfinite(c[0])], selected)
            return real_savefig(*a, **k)

        plt.savefig = savefig
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                r2_plots(fcut_range, r2_val, dip_curve(r2_val), selected,
                         r2_at, cp_flat=flat,
                         cp_dips=dips_to_mask(fcut_range, dips),
                         cp_removed=trim['removed'],
                         cp_snr_removed=trim['snr_removed'],
                         cp_instab_removed=trim['instab_removed'],
                         sensitivity=sens, n_used=n_used,
                         print_plot=True, path=path, output_dir=out_dir)
        finally:
            plt.savefig = real_savefig

        # Production's final correction, see synth_diag.error_curve
        plen = 3
        # Fitted with the configuration the title's numbers come from.
        truth = np.load(os.path.join(dataset, 'truth',
                                     f'{stem}__truth.npz'))
        _chromatogram(x, s, b_true,
                      _beads_at(x, s, selected, regions, sampling, plen),
                      _beads_at(x, s, fc_best, regions, sampling, plen),
                      selected, fc_best, scut, stem, out_dir, stats,
                      float(np.std(truth['noise'])), truth['signal'],
                      _beads_at(x, s, fc_kept, regions, sampling, plen),
                      fc_kept)
        return stem, (fcut is None), ''
    except Exception as exc:
        return stem, None, repr(exc)


def main() -> None:
    """CLI entry point of the figure rendering."""
    p = argparse.ArgumentParser(
        prog='synth_figs',
        description='per-signal review figures of a synthetic dataset')
    p.add_argument('dataset')
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--pattern', default='*', help='glob on the stem')
    p.add_argument('--diag-dir', default=None,
                   help='diagnostics written by synth_diag (default: '
                        'DATASET/diag)')
    p.add_argument('--cache-dir', default=None,
                   help='r2 cache filled by synth_diag (default: '
                        'DATASET/r2_cache)')
    p.add_argument('--out-dir', default=None,
                   help='where r2_plots/ and images/ go (default: DATASET)')
    a = p.parse_args()
    diag_dir = a.diag_dir or os.path.join(a.dataset, 'diag')
    cache_dir = a.cache_dir or os.path.join(a.dataset, 'r2_cache')
    out_dir = a.out_dir or a.dataset

    # The title's numbers are read from the summary.
    summary = {}
    spath = os.path.join(diag_dir, 'diag_summary.csv')
    if os.path.isfile(spath):
        import csv
        summary = {r['stem']: r for r in csv.DictReader(open(spath))}

    def _num(stem, key):
        """One summary value of a signal, NaN when it has none."""
        r = summary.get(stem)
        try:
            return float(r[key])
        except (TypeError, KeyError, ValueError):
            return float('nan')

    jobs = []
    for q in sorted(glob(os.path.join(a.dataset, 'signals', '*.txt'))):
        stem = os.path.splitext(os.path.basename(q))[0]
        if fnmatch.fnmatch(stem, a.pattern):
            jobs.append((stem, q, a.dataset, diag_dir, cache_dir, out_dir, {
                't_rms': _num(stem, 'target_rms_noise'),
                't_max': _num(stem, 'target_max_noise'),
                't_rmse': _num(stem, 'target_rmse'),
                't_snr': _num(stem, 'target_snr_db'),
                't_area': _num(stem, 'target_area_pct'),
                's_rms': _num(stem, 'selected_rms_noise'),
                's_max': _num(stem, 'selected_max_noise'),
                's_rmse': _num(stem, 'selected_rmse'),
                's_snr': _num(stem, 'selected_snr_db'),
                's_area': _num(stem, 'selected_area_pct')}))
    print(f'{len(jobs)} signals')

    crashed, errs = [], []
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        futs = [pool.submit(one, j) for j in jobs]
        for k, f in enumerate(as_completed(futs), 1):
            stem, no_plateau, err = f.result()
            if err:
                errs.append((stem, err))
                print(f'[{k}/{len(jobs)}] {stem}: ERROR {err}', flush=True)
                continue
            if no_plateau:
                crashed.append(stem)
            print(f'[{k}/{len(jobs)}] {stem}'
                  f'{"   no plateau" if no_plateau else ""}', flush=True)

    print(f'\n{len(jobs) - len(errs)} rendered, {len(crashed)} of them with '
          f'no surviving plateau, {len(errs)} errored')
    for stem, err in errs:
        print(f'  {stem}: {err}')
    print(f'figures -> {out_dir}/r2_plots and {out_dir}/images')


if __name__ == '__main__':
    main()
