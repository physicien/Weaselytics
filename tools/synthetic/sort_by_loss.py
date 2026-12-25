"""
File the merged figures of a synthetic run by the step of the selection
that loses the most.

`synth_diag` splits the error of the selected cutoff into what is lost
by the kept regions and what is lost by the cutoff picked inside them.
The merged figure of each signal, ``MERGED_DIR/<stem>.png`` (from
``tools/merger.sh``), is copied into one folder of
``MERGED_DIR/by_loss/``:

``01_pick/``
    The pick loses at least as much as the region.
``02_region/<class>/``
    The region loses more. The subfolder is the class of the true
    optimum, from `synth_diag.optimum_location`, which names the rule
    that removed it.
``03_nothing_lost/``
    Neither step loses anything.
``04_no_selected_cutoff/``
    No plateau survived.

In the first three, ``<rank>__<stem>.png`` ranks the signals of the
folder from the largest total loss, in units of the noise, to the
smallest. A signal whose losses are missing from the summary is listed
and filed nowhere.

Writes ``by_loss/classification.csv`` and ``by_loss/counts.png``.

Usage
-----
python tools/synthetic/sort_by_loss.py --run RUN --merged MERGED_DIR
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
from synth_diag import optimum_location  # noqa: E402

STEPS = ('pick', 'region', 'nothing_lost', 'no_selected_cutoff')
FOLDER = {s: f'{k:02d}_{s}' for k, s in enumerate(STEPS, 1)}
# Columns of diag_summary.csv holding the two losses and their sum.
LOSSES = ('region_loss_noise', 'pick_loss_noise', 'excess_noise')


def costliest_step(region: float, pick: float) -> str | None:
    """
    Step of the selection that loses the most error.

    Parameters
    ----------
    region, pick : float
        Error lost by the kept regions and by the cutoff picked inside
        them, in the same units.

    Returns
    -------
    step : {'pick', 'region', 'nothing_lost'} or None
        ``'pick'`` when the two are equal, ``'nothing_lost'`` when
        neither is positive, None when one of them is not finite.

    """
    if not (np.isfinite(region) and np.isfinite(pick)):
        return None
    if region <= 0 and pick <= 0:
        return 'nothing_lost'
    return 'region' if region > pick else 'pick'


def read_losses(path: str) -> dict:
    """
    Losses of each signal, from the summary of `synth_diag`.

    Parameters
    ----------
    path : str
        The ``diag_summary.csv`` of the run.

    Returns
    -------
    losses : dict
        The values of `LOSSES` by stem.

    Raises
    ------
    SystemExit
        If the file is absent or was written before `synth_diag`
        reported the losses.

    """
    if not os.path.isfile(path):
        raise SystemExit(f'no {path}')
    with open(path, newline='') as fh:
        reader = csv.DictReader(fh)
        absent = [c for c in LOSSES if c not in (reader.fieldnames or ())]
        if absent:
            raise SystemExit(f'{path} has no column {", ".join(absent)}: '
                             'run synth_diag.py again on this run')
        return {r['stem']: tuple(float(r[c]) for c in LOSSES)
                for r in reader}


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
    losses = read_losses(os.path.join(args.run, 'diag',
                                      'diag_summary.csv'))

    rows, unscored = [], []
    for f in files:
        stem = os.path.basename(f)[:-len('__diag.npz')]
        with np.load(f) as d:
            where, no_sel, fc_best = optimum_location(d)
            f_sel = float(d['fcut_selected'])
        lost = losses.get(stem, (float('nan'),) * len(LOSSES))
        step = 'no_selected_cutoff' if no_sel else costliest_step(*lost[:2])
        if step is None:
            unscored.append(stem)
        rows.append({'stem': stem, 'step': step or '', 'rank': '',
                     **dict(zip(LOSSES, lost)), 'class': where,
                     'no_surviving_plateau': no_sel,
                     'fcut_selected': f_sel, 'fc_best': fc_best})
    for step in STEPS[:3]:
        ranked = sorted((r for r in rows if r['step'] == step),
                        key=lambda r: -r['excess_noise'])
        for k, r in enumerate(ranked, 1):
            r['rank'] = k

    out = os.path.join(args.merged, 'by_loss')
    shutil.rmtree(out, ignore_errors=True)
    os.makedirs(out)
    missing = []
    for r in rows:
        if not r['step']:
            continue
        img = os.path.join(args.merged, f'{r["stem"]}.png')
        if not os.path.isfile(img):
            missing.append(r['stem'])
            continue
        d_out = os.path.join(out, FOLDER[r['step']])
        if r['step'] == 'region':
            d_out = os.path.join(d_out, r['class'])
        os.makedirs(d_out, exist_ok=True)
        name = f'{r["rank"]:03d}__{r["stem"]}' if r['rank'] else r['stem']
        shutil.copy2(img, os.path.join(d_out, f'{name}.png'))

    with open(os.path.join(out, 'classification.csv'), 'w',
              newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    counts = [sum(r['step'] == s for r in rows) for s in STEPS]
    fig, ax = plt.subplots(figsize=(10, 3.6))
    y = np.arange(len(STEPS))
    ax.barh(y, counts, color='#1f6fb4')
    for yi, c in zip(y, counts):
        ax.text(c, yi, f' {c}', va='center', fontsize=11)
    ax.set_yticks(y)
    ax.set_yticklabels([FOLDER[s] for s in STEPS], fontsize=11)
    ax.invert_yaxis()
    ax.set_xlabel('signals', fontsize=12)
    ax.set_title(f'The step that loses the most ({len(rows)} signals)',
                 fontsize=13)
    fig.tight_layout()
    fig.savefig(os.path.join(out, 'counts.png'), dpi=110)
    plt.close(fig)

    for s, n in zip(STEPS, counts):
        print(f'  {FOLDER[s]:24s} {n:4d}')
    print(f'  {len(rows)} signals -> {out}')
    if unscored:
        print(f'  no loss for {len(unscored)}, not filed: {unscored}')
    if missing:
        print(f'  no merged figure for {len(missing)}: {missing}')


if __name__ == '__main__':
    main()
