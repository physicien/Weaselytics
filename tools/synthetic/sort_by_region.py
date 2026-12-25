"""
File the merged figures of a synthetic run by what happened to the
region holding the true optimum.

The selected cutoff is not used. The merged figure of each signal,
``MERGED_DIR/<stem>.png`` (from ``tools/merger.sh``), is copied into one
folder of ``MERGED_DIR/by_region/``:

``01_never_detected/``
    The true optimum is in no detected region.
``02_discarded/<class>/``
    It is in a detected region that was then removed. The subfolder is
    the class of `synth_diag.optimum_location`, which names the rule.
``03_kept/``
    It is in a region that was kept.

In the first two, ``<rank>__<stem>.png`` puts first the signals with no
kept region, then those where the best kept cutoff is the furthest in
error from the true optimum. That cutoff is often at the edge of the
wrong region, so the rank is an order to look at the figures in, and
does not say how wrong the region is.

Writes ``by_region/classification.csv`` and ``by_region/counts.png``.

Usage
-----
python tools/synthetic/sort_by_region.py --run RUN --merged MERGED_DIR
"""

import argparse
import csv
import glob
import os
import shutil

import matplotlib
import numpy as np

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from synth_diag import (  # noqa: E402
    best_kept,
    optimum_location,
    true_optimum,
)

STATUSES = ('never_detected', 'discarded', 'kept')
FOLDER = {s: f'{k:02d}_{s}' for k, s in enumerate(STATUSES, 1)}
# Classes of a discarded region, in the order they are stacked in
# counts.png, near the colours `plot.r2_plots` gives the same rules.
RULE_COLOURS = {
    'unstable': '#8a84bd',
    'trimmed_proto_plateau': 'tab:orange',
    'past_drop': 'darkred',
    'past_collapse_floor': '#f2a0a0',
    'trimmed_other': '0.6',
}


def region_status(d) -> str:
    """
    What happened to the region holding the true optimum.

    Parameters
    ----------
    d : mapping
        The contents of a ``<stem>__diag.npz`` written by `synth_diag`.

    Returns
    -------
    status : {'never_detected', 'discarded', 'kept'}
        ``'never_detected'`` also when the error curve has no finite
        value in range.

    """
    fc_best, _ = true_optimum(d['fcuts'], d['err'], int(d['n_used']))
    if not np.isfinite(fc_best):
        return 'never_detected'
    k = int(np.argmin(np.abs(d['fcut_range'] - fc_best)))
    if d['surviving'][k]:
        return 'kept'
    if d['flat_mask'][k] or d['dip_mask'][k]:
        return 'discarded'
    return 'never_detected'


def _draw_counts(counts: dict, rules: dict, path: str) -> None:
    """
    One bar per folder, the discarded one split by rule.

    Parameters
    ----------
    counts : dict
        Number of signals by status.
    rules : dict
        Number of discarded signals by class.
    path : str
        The figure to write.

    """
    fig, ax = plt.subplots(figsize=(11, 4))
    for y, s in enumerate(STATUSES):
        if s == 'discarded':
            left = 0
            for c, n in rules.items():
                if n:
                    ax.barh(y, n, left=left, color=RULE_COLOURS[c],
                            edgecolor='white', lw=.8, label=f'{c} ({n})')
                left += n
        else:
            ax.barh(y, counts[s], color='#1f6fb4')
        ax.text(counts[s], y, f' {counts[s]}', va='center', fontsize=12)
    ax.set_yticks(range(len(STATUSES)))
    ax.set_yticklabels([FOLDER[s] for s in STATUSES], fontsize=12)
    ax.invert_yaxis()
    ax.set_xlabel('signals', fontsize=12)
    ax.set_title('The region holding the true optimum '
                 f'({sum(counts.values())} signals)', fontsize=13)
    if any(rules.values()):
        ax.legend(title=FOLDER['discarded'], loc='upper right')
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main() -> None:
    """CLI entry point."""
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--run', required=True,
                   help='synthetic run directory, holding diag/')
    p.add_argument('--merged', required=True,
                   help='directory of the merged figures of that run')
    args = p.parse_args()

    files = sorted(glob.glob(os.path.join(args.run, 'diag',
                                          '*__diag.npz')))
    if not files:
        raise SystemExit(f'no diag file in {args.run}/diag')
    rows = []
    for f in files:
        with np.load(f) as z:
            d = dict(z)
        fc_best, e_min = true_optimum(d['fcuts'], d['err'],
                                      int(d['n_used']))
        fc_kept, e_kept = best_kept(d['fcut_range'], d['surviving'],
                                    d['fcuts'], d['err'],
                                    int(d['n_used']))
        rows.append({'stem': os.path.basename(f)[:-len('__diag.npz')],
                     'status': region_status(d), 'rank': '',
                     'class': optimum_location(d)[0],
                     'fc_best': fc_best, 'fc_kept': fc_kept,
                     'region_loss': e_kept - e_min})

    def _folder(r):
        """Folder of a signal, relative to ``by_region/``."""
        if r['status'] == 'discarded':
            return os.path.join(FOLDER['discarded'], r['class'])
        return FOLDER[r['status']]

    for sub in {_folder(r) for r in rows if r['status'] != 'kept'}:
        ranked = sorted((r for r in rows if _folder(r) == sub),
                        key=lambda r: -np.nan_to_num(r['region_loss'],
                                                     nan=np.inf))
        for k, r in enumerate(ranked, 1):
            r['rank'] = k

    out = os.path.join(args.merged, 'by_region')
    shutil.rmtree(out, ignore_errors=True)
    os.makedirs(out)
    missing = []
    for r in rows:
        img = os.path.join(args.merged, f'{r["stem"]}.png')
        if not os.path.isfile(img):
            missing.append(r['stem'])
            continue
        d_out = os.path.join(out, _folder(r))
        os.makedirs(d_out, exist_ok=True)
        name = f'{r["rank"]:03d}__{r["stem"]}' if r['rank'] else r['stem']
        shutil.copy2(img, os.path.join(d_out, f'{name}.png'))

    with open(os.path.join(out, 'classification.csv'), 'w',
              newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    counts = {s: sum(r['status'] == s for r in rows) for s in STATUSES}
    rules = {c: sum(r['status'] == 'discarded' and r['class'] == c
                    for r in rows) for c in RULE_COLOURS}
    _draw_counts(counts, rules, os.path.join(out, 'counts.png'))
    for s in STATUSES:
        print(f'  {FOLDER[s]:30s} {counts[s]:4d}')
        if s == 'discarded':
            for c, n in rules.items():
                if n:
                    print(f'    {c:28s} {n:4d}')
    print(f'  {len(rows)} signals -> {out}')
    if missing:
        print(f'  no merged figure for {len(missing)}: {missing}')


if __name__ == '__main__':
    main()
