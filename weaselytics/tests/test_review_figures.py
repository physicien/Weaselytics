"""Tests for the review figures in ``tools/synthetic/``.

The modules are loaded by path. The region and noise figures rebuild
steps of the package; these tests check that the rebuilt steps match
it, and the rules that sort the synthetic figures.
"""

import importlib.util
import os
import pathlib
import subprocess
import sys

import numpy as np
import pytest

from weaselytics.baseline import _relevant_regions
from weaselytics.regions import _quiet_windows, locate_peaks
from weaselytics.utils import noise_level

_ROOT = pathlib.Path(__file__).resolve().parents[2]
_TOOLS = _ROOT / "tools" / "synthetic"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, _TOOLS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


regions = _load("plot_regions")
noise = _load("noise_windows")
synth = _load("synth_dataset")

_GAUSSIAN = dict(synth.DEFAULT_SHAPES, model='gaussian')
_PLATE = dict(synth.DEFAULT_LAYOUT, plate_model=True)


def _signals(k=6):
    for s in range(k):
        yield synth.make_signal(900 + 300 * s, 1 + s % 2, None,
                                np.random.default_rng(s), shapes=_GAUSSIAN,
                                layout=_PLATE, snr=25.)


class TestRegions:
    def test_the_brackets_rebuild_the_package_regions(self):
        for d in _signals():
            p, w, br, keep, reg, k, scut = regions.brackets(d['y'])
            ref, _, ref_scut = _relevant_regions(d['y'])
            ref = np.zeros((0, 2), int) if ref is None else ref
            assert np.array_equal(reg, ref) and scut == ref_scut
            assert len(k) == len(reg)
            assert len(p) == len(w) == len(br) == len(keep)
            assert keep.sum() == max(len(p) - 1, 0) or len(p) == 0

    def test_a_peak_near_the_start_is_left_out(self):
        i = np.arange(2000)
        y = np.random.default_rng(0).normal(0., 0.1, 2000)
        for apex, fwhm in ((12, 8.), (600, 20.), (1200, 30.)):
            y += 20. * np.exp(-4. * np.log(2.) * ((i - apex) / fwhm) ** 2)
        found = locate_peaks(y)[0]
        p, w, br, keep, reg, k, scut = regions.brackets(y)
        assert found[0] < 20 and np.array_equal(p, found[1:])
        # The narrowest of the peaks left, the one at 600, has no region.
        assert keep.tolist() == [False, True] and len(reg) == 1

    def test_theory_mask_is_the_bracket_the_code_aims_for(self):
        tb, mask = regions.theory_mask([(50., 10.), (5., 20.)], 100)
        assert tb.tolist() == [[41, 59], [0, 22]]
        assert mask.sum() == len(set(range(41, 60)) | set(range(0, 23)))

    def test_classify(self):
        tp = [(50., 10.)]
        _, mask = regions.theory_mask(tp, 200)
        p = np.array([50, 120])
        keep = np.array([True, True])
        # A bar on the true peak, and one far from it.
        br = np.array([[42, 58], [110, 130]])
        f = regions.classify(p, br, keep, tp, mask)
        assert f == {'hump': True, 'too_wide': False, 'missed_peak': False}
        # One bar, mostly outside the true peak.
        f = regions.classify(p[:1], np.array([[40, 120]]), keep[:1], tp,
                             mask)
        assert f['too_wide'] and not f['hump']
        # No detected apex within the true FWHM.
        f = regions.classify(np.array([70]), np.array([[65, 75]]),
                             keep[:1], tp, mask)
        assert f['missed_peak']

    def test_the_narrowest_bar_is_left_out_of_the_folders(self):
        tp = [(50., 10.)]
        _, mask = regions.theory_mask(tp, 200)
        f = regions.classify(np.array([50, 150]),
                             np.array([[42, 58], [148, 152]]),
                             np.array([True, False]), tp, mask)
        assert not f['hump']


class TestNoise:
    def test_the_steps_rebuild_the_package_windows(self):
        for d in _signals():
            st = noise.steps(d['y'])
            sigma, quiet, pool = _quiet_windows(d['y'])
            assert st['noise'] == pytest.approx(sigma)
            assert st['quiet'].sum() == len(quiet)
            assert np.allclose(st['rest'][st['quiet']].ravel(), pool)

    def test_the_level_is_the_one_of_the_smoothing(self):
        for d in _signals():
            assert noise.steps(d['y'])['level'] == noise_level(
                d['y'], min_run=3)

    def test_the_limit_is_the_smallest_prominence_of_a_peak(self):
        rng = np.random.default_rng(1)
        y = 0.3 * np.arange(20000) + rng.normal(0., 2., 20000)
        st = noise.steps(y)
        assert st['noise'] == pytest.approx(2., rel=0.05)
        assert st['noise'] < st['limit'] <= np.ptp(st['rest'][st['quiet']])

    def test_on_peak(self):
        sig = np.zeros(60)
        sig[25] = 3.
        assert noise.on_peak(sig, 1., 3, 20).tolist() == [False, True,
                                                         False]


class TestCommandLine:
    def test_both_scripts_run_on_a_small_set(self, tmp_path):
        ds = tmp_path / 'ds'
        env = dict(os.environ, PYTHONPATH=str(_ROOT), OMP_NUM_THREADS='1')
        subprocess.run([sys.executable, str(_TOOLS / 'synth_dataset.py'),
                        str(ds), '--replicates', '1', '--plate-model',
                        '--peak-model', 'gaussian', '--length', '1500',
                        '--no-plot'], check=True, env=env,
                       capture_output=True)
        n = len(list((ds / 'signals').glob('*.txt')))
        for name in ('plot_regions', 'noise_windows'):
            out = tmp_path / name
            subprocess.run([sys.executable, str(_TOOLS / f'{name}.py'),
                            'synth', '--dataset', str(ds), '--out',
                            str(out), '--workers', '1'], check=True,
                           env=env, capture_output=True)
            assert len(list(out.glob('*.png'))) == n
        for sub in regions.FOLDERS:
            assert (tmp_path / 'plot_regions' / sub).is_dir()
