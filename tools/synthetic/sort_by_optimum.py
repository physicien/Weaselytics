"""
File the merged figures of a synthetic run by where the true optimum
falls among the regions of the selection.

Every signal with a ``<stem>__diag.npz`` in ``RUN/diag`` is classified by
`synth_diag.optimum_location`, and its merged figure
``MERGED_DIR/<stem>.png`` (from ``tools/merger.sh``) is copied into
``MERGED_DIR/by_optimum/<class>/``. A signal for which no plateau
survived is also copied into ``by_optimum/no_surviving_plateau/``, so
that folder overlaps the others.

Writes ``by_optimum/classification.csv`` and ``by_optimum/counts.png``.

Usage
-----
python tools/synthetic/sort_by_optimum.py --run RUN --merged MERGED_DIR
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
from synth_diag import OPTIMUM_CLASSES, optimum_location  # noqa: E402


def main() -> None:
    """CLI entry point."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', required=True,
                   help='synthetic run directory, holding diag/')
    p.add_argument('--merged', required=True,
                   help='directory of the merged figures of that run')
    args = p.parse_args()

    files = sorted(glob.glob(os.path.join(args.run, 'diag',
                                          '*__diag.npz')))
    if not files:
        raise SystemExit(f'no diag file in {args.run}/diag')
    out = os.path.join(args.merged, 'by_optimum')
    shutil.rmtree(out, ignore_errors=True)
    os.makedirs(out)
    rows, missing = [], []
    for f in files:
        stem = os.path.basename(f)[:-len('__diag.npz')]
        with np.load(f) as d:
            where, no_sel, fc_best = optimum_location(d)
            f_sel = float(d['fcut_selected'])
        rows.append({'stem': stem, 'class': where,
                     'no_surviving_plateau': no_sel,
                     'fcut_selected': f_sel, 'fc_best': fc_best})
        img = os.path.join(args.merged, f'{stem}.png')
        if not os.path.isfile(img):
            missing.append(stem)
            continue
        for sub in [where] + (['no_surviving_plateau'] if no_sel else []):
            d_out = os.path.join(out, sub)
            os.makedirs(d_out, exist_ok=True)
            shutil.copy2(img, os.path.join(d_out, f'{stem}.png'))

    with open(os.path.join(out, 'classification.csv'), 'w',
              newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    counts = [sum(r['class'] == c for r in rows) for c in OPTIMUM_CLASSES]
    n_none = sum(r['no_surviving_plateau'] for r in rows)
    fig, ax = plt.subplots(figsize=(11, 6))
    y = np.arange(len(OPTIMUM_CLASSES))
    ax.barh(y, counts, color='#1f6fb4')
    for yi, c in zip(y, counts):
        ax.text(c, yi, f' {c}', va='center', fontsize=11)
    ax.set_yticks(y)
    ax.set_yticklabels(OPTIMUM_CLASSES, fontsize=11)
    ax.invert_yaxis()
    ax.set_xlabel('signals', fontsize=12)
    ax.set_title(f'Where the true optimum falls ({len(rows)} signals; '
                 f'{n_none} with no surviving plateau)', fontsize=13)
    fig.tight_layout()
    fig.savefig(os.path.join(out, 'counts.png'), dpi=110)

    for c, n in zip(OPTIMUM_CLASSES, counts):
        print(f'  {c:28s} {n:4d}')
    print(f'  {"no_surviving_plateau (extra)":28s} {n_none:4d}')
    print(f'  {len(rows)} signals classified -> {out}')
    if missing:
        print(f'  no merged figure for {len(missing)}: {missing}')


if __name__ == '__main__':
    main()
