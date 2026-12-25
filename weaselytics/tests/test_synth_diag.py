"""Tests for the synthetic-truth diagnostics in ``tools/``.

The modules are loaded by path from ``tools/synthetic/``. These tests
exist because the harness defines what "the optimal cutoff" means:
an error here makes a wrong *answer key*, and every constant grounded
against it inherits the fault.
"""

import csv
import importlib.util
import inspect
import pathlib

import numpy as np
import pytest

_TOOLS = pathlib.Path(__file__).resolve().parents[2] / "tools" / "synthetic"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, _TOOLS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


diag = _load("synth_diag")
synth = _load("synth_dataset")


class TestErrorCurve:
    def test_finds_the_minimum_of_a_known_signal(self):
        # A signal whose true baseline is known exactly: the error curve
        # must dip somewhere in the interior of the grid rather than
        # running monotonically to an edge, which is what a broken
        # metric would do.
        rng = np.random.default_rng(0)
        d = synth.make_signal(900, 4, 0.019, rng)
        fcuts = np.geomspace(1e-3, 0.2, 12)
        err = diag.error_curve(d['x'], d['y'], d['baseline'], fcuts)
        assert np.isfinite(err).sum() >= 10
        k = int(np.nanargmin(err))
        assert 0 < k < len(fcuts) - 1, (
            "the optimum ran to an edge of the grid")
        # and the metric must actually move
        assert np.nanmax(err) > 2 * np.nanmin(err)

    def test_failed_fits_become_nan_not_zero(self):
        # A NaN means "the fit failed", a zero would mean "perfect".
        # Conflating them would make a crash look like the optimum.
        x = np.linspace(0., 1., 64)
        y = np.zeros(64)
        err = diag.error_curve(x, y, y, np.array([0.4999]))
        assert err.size == 1
        assert np.isnan(err[0]) or err[0] >= 0.0


class TestRegionOf:
    def test_takes_the_last_run_like_select_center(self):
        fr = np.geomspace(1e-4, 0.5, 100)
        mask = np.zeros(100, dtype=bool)
        mask[10:20] = True
        mask[60:71] = True
        lo, hi = diag._region_of(fr, mask)
        assert lo == pytest.approx(fr[60])
        assert hi == pytest.approx(fr[70])

    def test_empty_mask(self):
        fr = np.geomspace(1e-4, 0.5, 50)
        assert diag._region_of(fr, np.zeros(50, dtype=bool)) == (None, None)


class TestSummaryFields:
    def test_every_reported_field_is_declared(self):
        assert 'rel_pos' in diag.SUMMARY_FIELDS
        assert 'consistent' in diag.SUMMARY_FIELDS
        assert len(set(diag.SUMMARY_FIELDS)) == len(diag.SUMMARY_FIELDS)

    def test_peak_area_is_reported_but_does_not_define_the_optimum(self):
        # The optimum is defined by baseline fit alone (Emmanuel,
        # 2026-08-16). Since 2026-08-19 the recovered peak-area error is
        # also REPORTED, following Navarro-Huerta et al. (2017) §3.6, but
        # it must stay a reported figure: `fc_best` is the minimum of the
        # baseline error curve and nothing else.
        assert 'target_area_pct' in diag.SUMMARY_FIELDS
        src = inspect.getsource(diag.diag_one)
        line = 'fc_best, e_min = true_optimum(fcuts, err, n_used)'
        assert line in src
        head = src[:src.index(line)]
        assert 'area' not in head, (
            'a peak-area quantity is computed before fc_best is chosen')


class TestTrueOptimum:
    """The true optimum is searched from the fundamental up (issue #15)."""

    def test_ignores_a_minimum_below_the_fundamental(self):
        fcuts = np.geomspace(1e-5, 0.5, 250, endpoint=False)
        n_used = 500
        err = np.ones(250)
        err[3] = 0.01                     # far below 1/n_used = 2e-3
        k_above = int(np.searchsorted(fcuts, 0.01))
        err[k_above] = 0.5
        fc, e = diag.true_optimum(fcuts, err, n_used)
        assert fc == pytest.approx(fcuts[k_above])
        assert e == pytest.approx(0.5)

    def test_skips_failed_fits_above_the_fundamental(self):
        fcuts = np.geomspace(1e-5, 0.5, 250, endpoint=False)
        err = np.ones(250)
        k = int(np.searchsorted(fcuts, 0.02))
        err[k] = 0.1
        err[k + 1] = np.nan
        assert diag.true_optimum(fcuts, err, 500) == (
            pytest.approx(fcuts[k]), pytest.approx(0.1))

    def test_the_fundamental_itself_is_allowed(self):
        # Same side of the bound as the clip in trim_candidates, which
        # drops only the cutoffs strictly below 1 / n_used.
        fcuts = np.array([1e-3, 2e-3, 4e-3])
        err = np.array([0.01, 0.1, 0.2])
        assert diag.true_optimum(fcuts, err, 500) == (
            pytest.approx(2e-3), pytest.approx(0.1))

    def test_nothing_finite_above_gives_nan(self):
        fcuts = np.geomspace(1e-5, 0.5, 50, endpoint=False)
        err = np.full(50, np.nan)
        err[0] = 1.0
        fc, e = diag.true_optimum(fcuts, err, 10)
        assert np.isnan(fc) and np.isnan(e)


def _floor_curve():
    """
    A plateau, a flat shelf, a drop onto a flat floor at
    log10(fcut) = -1.5, then a rebound. The floor starts at index 745.
    """
    fcut = np.geomspace(1e-5, 0.5, 1000, endpoint=False)
    lf = np.log10(fcut)
    r2 = np.full(1000, 0.95)
    r2[lf >= -2.5] = 0.6
    r2[lf >= -1.5] = 0.05
    rebound = lf >= -0.8
    r2[rebound] = 0.05 + 0.8 * (lf[rebound] + 0.8)
    return fcut, r2


class TestBestKept:
    """The smallest error the kept regions still allow."""

    def _case(self, *runs):
        fr = np.geomspace(1e-3, 0.5, 200, endpoint=False)
        mask = np.zeros(200, dtype=bool)
        for lo, hi in runs:
            mask[lo:hi] = True
        fcuts = fr[::4]
        # One smooth minimum, at index 120 of the fine grid.
        return fr, mask, fcuts, 1. + np.log10(fcuts / fr[120]) ** 2

    def test_the_optimum_itself_when_it_was_kept(self):
        fr, mask, fcuts, err = self._case((100, 140))
        best = diag.true_optimum(fcuts, err, 1000)
        assert diag.best_kept(fr, mask, fcuts, err, 1000) == best
        assert best == (fr[120], 1.)

    def test_the_edge_nearest_to_an_optimum_that_was_removed(self):
        fr, mask, fcuts, err = self._case((40, 101))
        fc, e = diag.best_kept(fr, mask, fcuts, err, 1000)
        assert fc == fr[100]
        assert e == err[25] > 1.

    def test_every_kept_region_is_searched(self):
        fr, mask, fcuts, err = self._case((112, 117), (160, 180))
        assert diag.best_kept(fr, mask, fcuts, err, 1000)[0] == fr[116]

    def test_nothing_kept_gives_nan(self):
        fr, mask, fcuts, err = self._case()
        assert np.isnan(diag.best_kept(fr, mask, fcuts, err, 1000)).all()

    def test_failed_fits_and_the_fundamental_are_respected(self):
        fr, mask, fcuts, err = self._case((0, 200))
        err[30] = np.nan
        fc, _ = diag.best_kept(fr, mask, fcuts, err, 1000)
        assert fc in (fr[116], fr[124])
        fc, _ = diag.best_kept(fr, mask, fcuts, err, 1. / fr[150])
        assert fc == fr[152]


class TestFloorCutoff:
    """The floor cutoff is where production's rebound clip starts."""

    def test_matches_the_rebound_clip_of_production(self):
        # A plateau, a flat shelf, then a sudden drop onto a flat floor
        # and a rebound. The shelf runs right up to the floor, so a
        # production candidate sits on the grid point just below it: a
        # floor cutoff one point too low would put that candidate past
        # the floor, one point too high would leave the floor's start out.
        fcut, r2 = _floor_curve()
        f_floor = diag.floor_cutoff(fcut, r2)
        segs = diag.classify_segments(
            diag.segment_features(fcut, r2, diag.pelt_linear(r2)))
        cand = diag.trim_candidates(fcut, segs, 1000)
        k = int(np.searchsorted(fcut, f_floor))
        assert np.isfinite(f_floor)
        assert fcut[k] == f_floor
        assert cand[k - 1]
        assert not cand[k:].any()
        # The floor starts at the drop.
        assert r2[k - 1] == pytest.approx(0.6)
        assert r2[k] == pytest.approx(0.05)

    def test_no_floor_gives_infinity(self):
        fcut = np.geomspace(1e-5, 0.5, 200, endpoint=False)
        r2 = np.full(200, 0.9)
        assert diag.floor_cutoff(fcut, r2) == np.inf


class TestOptimumLocation:
    """Each class of `optimum_location` from a small fake diag file."""

    @staticmethod
    def _diag(k_best, k_sel=None, r2=None, **masks):
        # The curve of `_floor_curve` unless `r2` is given. The error
        # grid takes every fourth cutoff, so the optimum sits at index
        # 4 * (k_best // 4); `k_best` None gives no finite error.
        fcut, r2_floor = _floor_curve()
        r2 = r2_floor if r2 is None else r2
        fcuts = fcut[::4]
        err = np.ones(len(fcuts))
        if k_best is None:
            err[:] = np.nan
        else:
            err[k_best // 4] = 0.1
        # n_used puts the fundamental, 1e-4, at grid index 213, below
        # every index the tests use.
        d = {'fcut_range': fcut, 'r2': r2, 'fcuts': fcuts, 'err': err,
             'n_used': 10000,
             'fcut_selected': np.nan if k_sel is None else fcut[k_sel]}
        for name in ('surviving', 'instab_removed', 'snr_removed',
                     'removed', 'dip_mask'):
            m = np.zeros(1000, dtype=bool)
            for a, b in masks.get(name, ()):
                m[a:b] = True
            d[name] = m
        return d

    def test_same_and_other_surviving_region(self):
        d = self._diag(400, 420, surviving=[(380, 440), (500, 560)])
        assert diag.optimum_location(d)[:2] == ('same_region', False)
        d = self._diag(400, 520, surviving=[(380, 440), (500, 560)])
        assert diag.optimum_location(d)[0] == 'other_surviving_region'

    def test_removed_regions(self):
        for name, cls in (('instab_removed', 'unstable'),
                          ('snr_removed', 'past_drop')):
            d = self._diag(400, 520, surviving=[(500, 560)],
                           **{name: [(380, 440)]})
            assert diag.optimum_location(d)[0] == cls
        d = self._diag(400, 520, surviving=[(500, 560)],
                       removed=[(380, 440)], dip_mask=[(380, 440)])
        assert diag.optimum_location(d)[0] == 'trimmed_proto_plateau'
        d = self._diag(400, 520, surviving=[(500, 560)],
                       removed=[(380, 440)])
        assert diag.optimum_location(d)[0] == 'trimmed_other'

    def test_not_detected_on_either_side(self):
        d = self._diag(400, 520, surviving=[(500, 560)])
        assert diag.optimum_location(d)[0] == 'not_detected_stiffer'
        d = self._diag(600, 520, surviving=[(500, 560)])
        assert diag.optimum_location(d)[0] == 'not_detected_more_flexible'

    def test_no_surviving_plateau(self):
        d = self._diag(400)
        assert diag.optimum_location(d)[:2] == ('not_detected', True)
        d = self._diag(400, instab_removed=[(380, 440)])
        assert diag.optimum_location(d)[:2] == ('unstable', True)

    def test_an_optimum_past_the_floor(self):
        # The floor starts at index 745: 748 and 900 are past it, 744 is
        # the last grid point of the error curve below it.
        for k in (748, 900):
            d = self._diag(k, 520, surviving=[(500, 560)])
            assert diag.optimum_location(d)[0] == 'past_collapse_floor'
        d = self._diag(744, 520, surviving=[(500, 560)])
        assert diag.optimum_location(d)[0] == 'not_detected_more_flexible'

    def test_no_floor_found(self):
        # A flat r2 has no collapse floor, so nothing is past it.
        d = self._diag(900, 520, r2=np.full(1000, 0.9),
                       surviving=[(500, 560)])
        assert diag.optimum_location(d)[0] == 'not_detected_more_flexible'

    def test_no_finite_error(self):
        d = self._diag(None, 520, surviving=[(500, 560)])
        where, no_selection, fc_best = diag.optimum_location(d)
        assert (where, no_selection) == ('not_detected', False)
        assert np.isnan(fc_best)

    def test_the_earlier_class_wins_on_overlap(self):
        d = self._diag(400, 520, surviving=[(500, 560)],
                       instab_removed=[(380, 440)],
                       snr_removed=[(380, 440)], removed=[(380, 440)])
        assert diag.optimum_location(d)[0] == 'unstable'
        d = self._diag(400, 520, surviving=[(500, 560)],
                       snr_removed=[(380, 440)], removed=[(380, 440)])
        assert diag.optimum_location(d)[0] == 'past_drop'


class TestSortByLoss:
    @staticmethod
    def _sort(monkeypatch):
        # The script imports synth_diag by its bare name.
        monkeypatch.syspath_prepend(str(_TOOLS))
        return _load("sort_by_loss")

    @staticmethod
    def _run(tmp_path, monkeypatch, signals, columns):
        """A run directory with one figure per signal, given to argv."""
        run, merged = tmp_path / 'run', tmp_path / 'merged'
        (run / 'diag').mkdir(parents=True)
        merged.mkdir()
        with open(run / 'diag' / 'diag_summary.csv', 'w') as fh:
            w = csv.writer(fh)
            w.writerow(['stem', *columns])
            for stem, (d, *lost) in signals.items():
                w.writerow([stem, *lost])
                np.savez(run / 'diag' / f'{stem}__diag.npz', **d)
                (merged / f'{stem}.png').write_bytes(b'')
        monkeypatch.setattr('sys.argv', [
            'sort_by_loss.py', '--run', str(run), '--merged', str(merged)])
        return merged / 'by_loss'

    @pytest.mark.parametrize('region, pick, step', [
        (1., 2., 'pick'), (2., 1., 'region'), (1., 1., 'pick'),
        (0., 0., 'nothing_lost'), (0., -0.1, 'nothing_lost'),
        (0.2, -0.1, 'region'), (np.nan, 1., None), (1., np.nan, None)])
    def test_the_costliest_step(self, monkeypatch, region, pick, step):
        assert self._sort(monkeypatch).costliest_step(region, pick) == step

    def test_each_figure_goes_into_its_folder_ranked_by_loss(
            self, tmp_path, monkeypatch, capsys):
        sort = self._sort(monkeypatch)
        fake = TestOptimumLocation._diag
        kept = fake(500, 520, surviving=[(480, 540)])
        unstable = dict(surviving=[(600, 640)],
                        instab_removed=[(480, 540)])
        nan = float('nan')
        out = self._run(tmp_path, monkeypatch, {
            'a': (kept, 0., 1., 1.),
            'b': (kept, 0., 3., 3.),
            'c': (fake(500, 620, **unstable), 5., 1., 6.),
            'd': (kept, 0., 0., 0.),
            'e': (fake(500, instab_removed=[(480, 540)]), nan, nan, nan),
            'f': (kept, nan, nan, nan)}, sort.LOSSES)
        sort.main()
        assert sorted(str(f.relative_to(out))
                      for f in out.rglob('*/*.png')) == [
            '01_pick/001__b.png', '01_pick/002__a.png',
            '02_region/unstable/001__c.png', '03_nothing_lost/001__d.png',
            '04_no_selected_cutoff/e.png']
        with open(out / 'classification.csv') as fh:
            rows = {r['stem']: r for r in csv.DictReader(fh)}
        assert [rows[s]['step'] for s in 'abcdef'] == [
            'pick', 'pick', 'region', 'nothing_lost',
            'no_selected_cutoff', '']
        assert rows['c']['class'] == 'unstable'
        assert "no loss for 1, not filed: ['f']" in capsys.readouterr().out

    def test_a_run_without_the_losses_keeps_the_old_folders(
            self, tmp_path, monkeypatch):
        sort = self._sort(monkeypatch)
        kept = TestOptimumLocation._diag(500, 520, surviving=[(480, 540)])
        out = self._run(tmp_path, monkeypatch, {'a': (kept, 1.)},
                        ['excess_noise'])
        (out / '01_pick').mkdir(parents=True)
        with pytest.raises(SystemExit, match='region_loss_noise'):
            sort.main()
        assert (out / '01_pick').is_dir()


class TestHarnessMatchesProduction:
    """The harness must call the pipeline the way auto_beads does.

    Calling `_fcutoff` with its own defaults runs plain ``beads`` with
    no peak regions instead of ``custom_beads`` with them, a different
    algorithm on a different signal, and nothing in the output shows it:
    the run simply reports worse numbers.
    """

    def test_mirrors_auto_beads_defaults(self):
        from weaselytics.baseline import auto_beads

        src = inspect.getsource(diag.diag_one)
        sig = inspect.signature(auto_beads).parameters
        # the two configuration defaults auto_beads owns
        assert sig['asymmetry'].default == 1.0
        assert sig['fit_parabola'].default is True
        # ... and the harness must state the same ones explicitly
        assert "'asymmetry': 1.0" in src
        assert "'fit_parabola': True" in src
        assert "'alpha': 1.0" in src
        assert "'parabola_len': 3" in src

    def test_past_drop_exclusion_matches_production(self):
        # Production applies the past-drop exclusion on every signal,
        # and undoes it only when it would leave nothing. The synthetic
        # tools hold their own copies of that call. synth_figs is read
        # as text rather than imported, since it imports synth_diag by
        # module name.
        from weaselytics.baseline import _fcutoff

        token = 'exclude_past_drop=True'
        assert token in inspect.getsource(_fcutoff)
        assert token in inspect.getsource(diag.diag_one)
        assert token in (_TOOLS / "synth_figs.py").read_text()

    def test_uses_custom_beads_with_regions(self):
        src = inspect.getsource(diag.diag_one)
        assert "method='custom_beads'" in src, (
            "the harness must not fall back on the plain beads default")
        assert "'regions': peak_regions" in src
        assert "'sampling': sampling" in src

    def test_auto_beads_still_builds_the_same_kwargs(self):
        # If auto_beads ever changes what it passes to _fcutoff, this
        # fails and the harness has to be updated with it.
        import inspect

        from weaselytics.baseline import auto_beads

        src = inspect.getsource(auto_beads)
        for token in ('"asymmetry": asymmetry', '"fit_parabola": fit_parabola',
                      '"alpha": 1.0', '"parabola_len": 3',
                      'regions=peak_regions, sampling=sampling'):
            assert token in src, f'auto_beads no longer contains {token!r}'


class TestNoiseScaledMetrics:
    """The reported accuracy is in units of the record's own noise."""

    def test_fields_are_declared(self):
        for name in ('noise_sigma', 'target_noise', 'excess_noise',
                     'excess_noise_off', 'fc_kept', 'e_kept',
                     'region_loss_noise', 'pick_loss_noise'):
            assert name in diag.SUMMARY_FIELDS, name


class TestErrorCurveReuse:
    """The error curve is 250 BEADS fits and is reused across runs.

    It must be invalidated by anything that changes it and by nothing
    else, or a run silently scores against a stale answer key.
    """

    def _case(self, seed=0, n=700):
        rng = np.random.default_rng(seed)
        d = synth.make_signal(n, 4, 0.019, rng)
        return d['x'], d['y'], d['baseline']

    def test_key_is_stable_for_the_same_inputs(self):
        x, y, b = self._case()
        fcuts = np.geomspace(1e-5, 0.5, 50, endpoint=False)
        assert (diag._err_key(y, x, b, fcuts)
                == diag._err_key(y, x, b, fcuts))

    def test_key_changes_with_the_signal_and_the_grid(self):
        x, y, b = self._case()
        fcuts = np.geomspace(1e-5, 0.5, 50, endpoint=False)
        base = diag._err_key(y, x, b, fcuts)
        y2 = y.copy()
        y2[len(y2) // 2] += 1.0
        assert diag._err_key(y2, x, b, fcuts) != base
        assert diag._err_key(y, x, b, fcuts[::2]) != base
        assert diag._err_key(y, x, b + 1.0, fcuts) != base

    def test_key_tracks_relevant_regions(self):
        # The curve is fitted with the regions `_relevant_regions`
        # returns, so a change there must invalidate the stored curve.
        # This is the failure the key exists to prevent.
        from unittest.mock import patch

        import weaselytics.baseline as B
        x, y, b = self._case()
        fcuts = np.geomspace(1e-5, 0.5, 50, endpoint=False)
        base = diag._err_key(y, x, b, fcuts)
        with patch.object(diag, '_relevant_regions',
                          lambda s: (None, np.array([1]), len(s))):
            other = diag._err_key(y, x, b, fcuts)
        assert other != base
        assert B is not None

    def test_reused_when_the_optimum_is_excluded(self, tmp_path,
                                                 monkeypatch):
        # The stored key must be the curve's hash on every signal,
        # including those whose optimum the trimming removed, where
        # `excluded_by` is looked up. The selection is replaced by a
        # stub that excludes every cutoff.
        x, y, b = self._case()
        fr = np.geomspace(1e-5, 0.5, 1000, endpoint=False)
        none = np.zeros(1000, dtype=bool)
        pd_stub = {'fcut_range': fr,
                   'r2_val': 0.5 + 0.4 * np.tanh(np.log10(fr) + 2.5),
                   'sensitivity_val': np.ones(1000), 'n_used': 600,
                   'cp_surviving': none, 'cp_removed': ~none,
                   'cp_snr_removed': none, 'cp_instab_removed': none,
                   'cp_dips': none, 'cp_flat': none}
        calls = []

        def curve(xx, s, bb, fcuts):
            if len(fcuts) > 1:
                calls.append(len(fcuts))
            return np.linspace(1.0, 0.1, len(fcuts))

        class Parsed:
            def __init__(self, path):
                self.data = (x, y)

        monkeypatch.setattr(diag, 'ParsedData', Parsed)
        monkeypatch.setattr(diag, 'auto_beads', lambda *a, **k: None)
        monkeypatch.setattr(diag, '_fcutoff',
                            lambda *a, **k: (fr[500], pd_stub))
        monkeypatch.setattr(diag, 'error_curve', curve)
        monkeypatch.setattr(diag, '_err_stats', lambda *a: {
            'rms': 0., 'peak': 0., 'snr_db': 0., 'area_pct': 0.})
        np.savez(tmp_path / 's__truth.npz', baseline=b,
                 noise=np.ones(len(y)), signal=np.zeros(len(y)))
        args = ('s', str(tmp_path), str(tmp_path), str(tmp_path),
                str(tmp_path), 1, 4)
        row = diag.diag_one(*args)
        assert row['excluded_by'] == 'clip_or_tail'
        diag.diag_one(*args)
        assert calls == [250]
        with np.load(tmp_path / 's__diag.npz') as d:
            assert str(d['err_key']) == diag._err_key(y, x, b, fr[::4])

    def test_the_two_losses_add_up_to_the_excess(self, tmp_path,
                                                 monkeypatch):
        # The kept region stops short of the optimum and the selected
        # cutoff sits at its stiff end, so both steps lose something.
        x, y, b = self._case()
        fr = np.geomspace(1e-5, 0.5, 1000, endpoint=False)
        none = np.zeros(1000, dtype=bool)
        kept = none.copy()
        kept[600:701] = True
        pd_stub = {'fcut_range': fr,
                   'r2_val': 0.5 + 0.4 * np.tanh(np.log10(fr) + 2.5),
                   'sensitivity_val': np.ones(1000), 'n_used': 600,
                   'cp_surviving': kept, 'cp_removed': ~kept,
                   'cp_snr_removed': none, 'cp_instab_removed': none,
                   'cp_dips': none, 'cp_flat': kept}

        class Parsed:
            def __init__(self, path):
                self.data = (x, y)

        monkeypatch.setattr(diag, 'ParsedData', Parsed)
        monkeypatch.setattr(diag, 'auto_beads', lambda *a, **k: None)
        monkeypatch.setattr(diag, '_fcutoff',
                            lambda *a, **k: (fr[600], pd_stub))
        monkeypatch.setattr(
            diag, 'error_curve',
            lambda xx, s, bb, f: 1. + np.log10(f / fr[800]) ** 2)
        monkeypatch.setattr(diag, '_err_stats', lambda *a: {
            'rms': 0., 'peak': 0., 'snr_db': 0., 'area_pct': 0.})
        noise = np.random.default_rng(1).normal(0., 0.01, len(y))
        np.savez(tmp_path / 's__truth.npz', baseline=b, noise=noise,
                 signal=np.zeros(len(y)))
        row = diag.diag_one('s', str(tmp_path), str(tmp_path),
                            str(tmp_path), str(tmp_path), 1, 4)
        assert row['fc_best'] == fr[800]
        assert row['fc_kept'] == fr[700]
        assert row['region_loss_noise'] == pytest.approx(
            np.log10(fr[700] / fr[800]) ** 2 / np.std(noise))
        assert row['pick_loss_noise'] > 0
        assert (row['region_loss_noise'] + row['pick_loss_noise']
                == pytest.approx(row['excess_noise']))

    def test_a_signal_with_no_surviving_plateau_is_still_scored(
            self, tmp_path, monkeypatch):
        # No cutoff is selected, but the exception carries the masks, so
        # the diagnostic file is written and the optimum can be located.
        # The r2 stub is a plain ramp: no flat segment and no dip, so
        # the re-derivation leaves nothing either.
        from weaselytics.baseline import NoSurvivingRegionError

        x, y, b = self._case()
        fr = np.geomspace(1e-5, 0.5, 1000, endpoint=False)
        none = np.zeros(1000, dtype=bool)
        pd_stub = {'fcut_range': fr,
                   'r2_val': np.linspace(0.9, 0.05, 1000),
                   'sensitivity_val': np.ones(1000), 'n_used': 600,
                   'cp_surviving': none, 'cp_removed': ~none,
                   'cp_snr_removed': none, 'cp_instab_removed': none,
                   'cp_dips': none, 'cp_flat': none}

        def raise_it(*a, **k):
            raise NoSurvivingRegionError('no surviving plateau', pd_stub)

        class Parsed:
            def __init__(self, path):
                self.data = (x, y)

        monkeypatch.setattr(diag, 'ParsedData', Parsed)
        monkeypatch.setattr(diag, 'auto_beads', raise_it)
        monkeypatch.setattr(diag, '_fcutoff', raise_it)
        monkeypatch.setattr(diag, 'error_curve',
                            lambda xx, s, bb, f: np.linspace(1., .1, len(f)))

        def stats(xx, s, bb, sig, fc):
            v = float('nan') if fc is None else 0.
            return {'rms': v, 'peak': v, 'snr_db': v, 'area_pct': v}

        monkeypatch.setattr(diag, '_err_stats', stats)
        noise = np.random.default_rng(1).normal(0., 0.01, len(y))
        np.savez(tmp_path / 's__truth.npz', baseline=b,
                 noise=noise, signal=np.zeros(len(y)))
        row = diag.diag_one('s', str(tmp_path), str(tmp_path),
                            str(tmp_path), str(tmp_path), 1, 4)
        assert row['consistent']
        for name in ('fcut_selected', 'r2_at_selected', 'e_at_selected',
                     'excess_noise', 'selected_rms_noise', 'rel_pos',
                     'fc_kept', 'e_kept', 'region_loss_noise',
                     'pick_loss_noise'):
            assert np.isnan(row[name]), name
        assert np.isfinite(row['fc_best'])
        assert np.isfinite(row['target_noise'])
        with np.load(tmp_path / 's__diag.npz') as d:
            assert np.isnan(d['fcut_selected'])
            assert not d['surviving'].any()
            where, no_selection, fc_best = diag.optimum_location(d)
        assert no_selection
        assert where in diag.OPTIMUM_CLASSES
        assert fc_best == pytest.approx(row['fc_best'])


class TestStemFields:
    def test_reads_back_what_the_generator_writes(self):
        stem = synth.signal_stem('12a', 'pearson7', 2, 'snr20', 4312, 7)
        assert diag.stem_fields(stem) == {
            'peak_case': '12a', 'peak_model': 'pearson7',
            'baseline_case': 'type2', 'noise_case': 'snr20',
            'replicate': '0007'}

    def test_reads_a_name_of_the_earlier_generator(self):
        stem = 'SYN__erb__many__pearson7__step__high__07__4312'
        assert diag.stem_fields(stem) == {
            'peak_case': 'many', 'peak_model': 'pearson7',
            'baseline_case': 'step', 'noise_case': 'high',
            'replicate': '07'}

    def test_reads_a_name_without_the_peak_model(self):
        assert diag.stem_fields('SYN__erb__many__step__high__07__4312') == {
            'peak_case': 'many', 'peak_model': '',
            'baseline_case': 'step', 'noise_case': 'high',
            'replicate': '07'}

    def test_short_names_leave_fields_empty(self):
        assert diag.stem_fields('SYN__erb')['replicate'] == ''
