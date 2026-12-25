"""Tests for the peaks that set the regions, ``weaselytics.regions``."""

import numpy as np
import pytest

from weaselytics import regions as rg
from weaselytics.regions import (
    _beside_dip,
    _block_length,
    _find_dip,
    _find_tops,
    _fit_width,
    _fit_window,
    _local_baseline,
    _noise_limit,
    _quiet_windows,
    _stands_out,
    locate_peaks,
)

FWHM = 2. * np.sqrt(2. * np.log(2.))


def _peaks(n, *peaks, noise=0.02, seed=0):
    """Sum of Gaussians (centre, sigma, height), plus white noise."""
    t = np.arange(n, dtype=float)
    s = sum((h * np.exp(-0.5 * ((t - c) / w)**2) for c, w, h in peaks),
            np.zeros(n))
    return s + noise * np.random.default_rng(seed).normal(size=n)


class TestQuietWindows:
    def test_noise_on_a_slope(self):
        s = _peaks(5000, noise=0.5) + 0.01 * np.arange(5000)
        sigma, quiet, pool = _quiet_windows(s)
        # Lower quartile of 25 spreads of 200 samples: a little under.
        assert sigma == pytest.approx(0.5, rel=0.07)
        assert len(quiet) == 25 and len(pool) == 5000
        assert np.all(quiet[:, 1] - quiet[:, 0] == 200)

    def test_a_window_with_a_peak_is_not_quiet(self):
        _, quiet, _ = _quiet_windows(_peaks(2500, (1250., 5., 10.)))
        assert not np.any((quiet[:, 0] <= 1250) & (1250 < quiet[:, 1]))

    def test_windows_of_a_short_signal(self):
        _, quiet, _ = _quiet_windows(_peaks(100))
        assert np.all(quiet[:, 1] - quiet[:, 0] == rg._MIN_WINDOW)

    @pytest.mark.parametrize("offset", [0., 0.1, 12.3])
    def test_a_flat_signal_has_no_noise(self, offset):
        assert _quiet_windows(np.full(500, offset))[0] == 0.


class TestNoiseLimit:
    def test_block_length_of_white_and_slow_noise(self):
        white = np.random.default_rng(1).normal(size=4000)
        assert _block_length(white) == 3
        # A rolling mean of 20 falls below 1/e after about 13 samples.
        slow = np.convolve(white, np.ones(20) / 20., mode='valid')
        assert 30 <= _block_length(slow) <= 48

    def test_block_length_of_no_noise(self):
        assert _block_length(np.zeros(50)) == 3

    def test_noise_alone_seldom_passes_in_a_long_signal(self):
        # 9% of 400 signals of this length do, see `_noise_limit`.
        hits = 0
        for seed in range(40):
            s = np.random.default_rng(seed).normal(size=10000)
            limit = _noise_limit(_quiet_windows(s)[2], len(s))
            hits += len(_find_tops(s, limit)) > 0
        assert hits <= 8

    def test_the_limit_is_repeatable(self):
        pool = np.random.default_rng(0).normal(size=900)
        assert _noise_limit(pool, 3000) == _noise_limit(pool, 3000)

    def test_a_pool_shorter_than_a_block(self):
        assert np.isfinite(_noise_limit(np.array([0., 1.]), 100))


class TestFindTops:
    def test_equal_heights_on_one_peak_count_once(self):
        s = np.array([0., 2., 5., 4., 5., 3., 5., 1., 0.])
        assert _find_tops(s, 3.).tolist() == [2]

    def test_equal_heights_of_two_peaks_count_twice(self):
        s = np.array([0., 5., 1., 5., 0.])
        assert _find_tops(s, 3.).tolist() == [1, 3]

    def test_a_digitized_signal(self):
        # Steps about as large as the noise, as on a real detector.
        s = _peaks(2500, (700., 8., 9.), (1500., 40., 6.), noise=0.1)
        peaks, _, _ = locate_peaks(0.15 * np.round(s / 0.15))
        assert len(peaks) == 2


class TestFitWindow:
    def _window(self, s, quiet, top, sigma, before=0, after=None,
                dip_end=-1):
        return _fit_window(s, s, np.array(quiet, int).reshape(-1, 2), top,
                           sigma, before, after or len(s) - 1, dip_end)

    def test_reaches_three_sigma(self):
        s = _peaks(200, (100., 10., 1.), noise=0.)
        assert self._window(s, [], 100, 10.) == (70, 131, 70)

    def test_stops_at_the_neighbours_and_at_the_dip(self):
        s = _peaks(200, (100., 10., 1.), noise=0.)
        assert self._window(s, [], 100, 10., 80, 115)[:2] == (80, 116)
        assert self._window(s, [], 100, 10., dip_end=85) == (86, 131, 70)

    def test_the_dip_does_not_cut_a_peak_before_it(self):
        s = _peaks(200, (100., 10., 1.), noise=0.)
        assert self._window(s, [], 100, 10., dip_end=150)[:2] == (70, 131)

    def test_stops_at_the_valley(self):
        s = _peaks(200, (100., 5., 1.), (125., 5., 1.), noise=0.)
        _, hi, _ = self._window(s, [], 100, 9.)
        assert hi in (113, 114)

    def test_enters_a_quiet_window_down_to_its_line(self):
        # The flank goes on inside the window, whose line is flat at 0.
        s = np.maximum(1. - np.abs(np.arange(200.) - 100.) / 20., 0.)
        _, hi, _ = self._window(s, [(110, 160)], 100, 15.)
        line = np.polyval(np.polyfit(np.arange(110, 160), s[110:160], 1),
                          np.arange(110, 160))
        below = 110 + int(np.argmax(s[110:160] <= line))
        assert hi == below > 110

    def test_a_peak_on_the_last_sample_of_a_quiet_window(self):
        s = _peaks(200, (99., 6., 1.), noise=0.)
        lo, hi, _ = self._window(s, [(60, 100)], 99, 6.)
        assert lo < 99 < hi


class TestFitWidth:
    _NONE = np.zeros((0, 2), int)

    @pytest.mark.parametrize("sigma", [2., 8., 40.])
    @pytest.mark.parametrize("scale", [1e-3, 1., 1e4])
    def test_a_gaussian_on_a_slope(self, sigma, scale):
        s = _peaks(600, (300., sigma, 5.)) + 0.01 * np.arange(600)
        s = s * scale
        fit = _fit_width(s, s, self._NONE, 0.02 * scale, 300, 1.5 * sigma,
                         0, 599)
        assert fit.trusted
        assert fit.fwhm == pytest.approx(FWHM * sigma, rel=0.05)

    def test_noise_is_not_trusted(self):
        # 4% of 1008 fits on white noise are, over 24 signals.
        s = _peaks(1200, noise=1., seed=3)
        tops = rg.find_peaks(s[50:-50])[0][::4] + 50
        fits = [_fit_width(s, s, self._NONE, 1., int(t), 10., 0, 1199)
                for t in tops]
        assert np.mean([f.trusted for f in fits]) < 0.15

    def test_a_flat_or_tiny_window_fails(self):
        flat = np.ones(100)
        fit = _fit_width(flat, flat, self._NONE, 0., 50, 5., 0, 99)
        assert np.isnan(fit.fwhm) and not fit.trusted
        s = _peaks(100, (50., 5., 1.))
        fit = _fit_width(s, s, self._NONE, 0.02, 50, 5., 48, 52)
        assert np.isnan(fit.fwhm) and not fit.trusted
        assert np.isnan(fit.apex)

    def test_the_apex_is_the_top_of_the_fitted_curve(self):
        # A Gaussian of 5 on a line that reaches 3 under its top.
        s = _peaks(600, (300., 8., 5.)) + 0.01 * np.arange(600)
        fit = _fit_width(s, s, self._NONE, 0.02, 300, 12., 0, 599)
        assert fit.apex == pytest.approx(8., abs=0.05)

    def test_the_jacobian(self):
        t = np.linspace(-3., 3., 30)
        p = np.array([2., 0.3, 1.2, 0.1, -0.2])
        num = np.array([(rg._bell(t, p + d) - rg._bell(t, p - d)) / 2e-6
                        for d in 1e-6 * np.eye(5)]).T
        assert np.allclose(rg._bell_jac(t, p), num, atol=1e-7)


class TestDip:
    _LOBES = ((300., 4., 5.), (312., 5., -3.))

    def _ingredients(self, s):
        noise, quiet, _ = _quiet_windows(s)
        level = rg.noise_level(s)
        return rg.l1_trend_filter(s, 6. * level, level), quiet, noise

    def test_the_local_baseline_is_a_parabola(self):
        t = np.arange(300.)
        s = 1e-3 * (t - 100.)**2
        base = _local_baseline(s, np.array([[0, 50], [200, 250]]), 120)
        assert base(120) == pytest.approx(0.4)

    @pytest.mark.parametrize("quiet", [[200, 250], [0, 50], [100, 150]])
    def test_no_local_baseline_without_a_window_on_each_side(self, quiet):
        assert _local_baseline(np.arange(300.), np.array([quiet]),
                               120) is None

    def test_no_dip_without_a_quiet_window_before_it(self):
        # Peaks near the start, as in a short dead time: nothing is
        # measured, and nothing is dropped.
        s = _peaks(2000, (40., 4., 5.), (52., 5., -3.), (90., 6., 4.))
        z, quiet, noise = self._ingredients(s)
        assert quiet[0, 0] > 52
        assert _find_dip(s, z, quiet, noise, 40) is None
        assert np.allclose(locate_peaks(s)[0], [40, 90], atol=2)

    def test_a_dip_beside_the_first_peak(self):
        s = _peaks(2000, *self._LOBES) + 1e-3 * np.arange(2000)
        z, quiet, noise = self._ingredients(s)
        foot, end = _find_dip(s, z, quiet, noise, 300)
        assert abs(foot - 313) <= 3 and 318 < end < 340

    def test_no_dip(self):
        s = _peaks(2000, (300., 4., 5.)) + 1e-3 * np.arange(2000)
        z, quiet, noise = self._ingredients(s)
        assert _find_dip(s, z, quiet, noise, 300) is None

    def test_a_bump_under_the_baseline_is_dropped(self):
        # Two dips: the top between them stays below the baseline.
        s = _peaks(2000, (300., 4., 5.), (330., 25., -3.), (330., 4., 2.))
        z, quiet, noise = self._ingredients(s)
        foot, _ = _find_dip(s, z, quiet, noise, 300)
        keep = _beside_dip(s, z, quiet, noise, np.array([300, 330, 900]),
                           foot)
        assert keep.tolist() == [True, False, True]


class TestStandsOut:
    """A peak is dropped when the signal on both sides reaches it."""

    @staticmethod
    def _fit(apex):
        # A bar of ceil(0.85 * 4) = 4 samples.
        return rg._Fit(4., True, 0, apex)

    def test_both_sides_reaching_the_top_drop_the_peak(self):
        s = np.zeros(300)
        s[[100, 150, 200]] = 1.
        assert not _stands_out(s, np.array([150]), [self._fit(1.)], 50)[0]

    def test_one_side_under_the_top_keeps_the_peak(self):
        s = np.zeros(300)
        s[[100, 150]], s[200] = 1., 0.9
        assert _stands_out(s, np.array([150]), [self._fit(1.)], 50)[0]

    def test_the_sides_start_past_the_bar(self):
        # Within the bar, the peak's own samples do not count.
        s = np.zeros(300)
        s[[147, 150, 153]] = 1.
        assert _stands_out(s, np.array([150]), [self._fit(1.)], 50)[0]

    def test_a_side_at_the_end_of_the_signal_is_not_reached(self):
        s = np.zeros(300)
        s[[3, 40]] = 1.
        assert _stands_out(s, np.array([3]), [self._fit(1.)], 50)[0]

    def test_another_peak_is_left_out_of_the_sides(self):
        # The taller peak at 190 is within the right side of the one at
        # 150, but its two bars are left out.
        s = np.zeros(300)
        s[[100, 150]], s[190] = 1., 5.
        keep = _stands_out(s, np.array([150, 190]),
                           [self._fit(1.), self._fit(5.)], 50)
        assert keep.tolist() == [True, True]


class TestLocatePeaks:
    def test_finds_the_peaks_and_their_widths(self):
        true = ((400., 5., 6.), (900., 10., 8.), (1500., 20., 4.))
        s = _peaks(2500, *true) + 2. * np.sin(np.arange(2500) / 900.)
        peaks, widths, _ = locate_peaks(s)
        assert np.allclose(peaks, [c for c, _, _ in true], atol=3)
        assert np.allclose(widths, [FWHM * w for _, w, _ in true],
                           rtol=0.05)

    def test_a_bump_wider_than_a_quiet_window_is_dropped(self):
        s = _peaks(2500, (400., 5., 6.), (1500., 250., 1.))
        assert locate_peaks(s)[0].tolist() == pytest.approx([400], abs=2)

    def test_a_spike_is_dropped(self):
        s = _peaks(2500, (400., 5., 6.))
        s[1500] += 3.
        assert locate_peaks(s)[0].tolist() == pytest.approx([400], abs=2)

    def test_louder_noise_in_one_part_gives_few_peaks(self):
        # The limit comes from the quiet part, so the loud part passes
        # it; the fits are not trusted there.
        found = passed = 0
        for seed in range(10):
            s = _peaks(2500, (400., 5., 6.), seed=seed)
            s[1000:1800] += 0.06 * np.random.default_rng(
                seed + 100).normal(size=800)
            limit = _noise_limit(_quiet_windows(s)[2], len(s))
            passed += len(_find_tops(s, limit)) - 1
            found += len(locate_peaks(s)[0]) - 1
        assert passed > 50 and found < 0.1 * passed

    @pytest.mark.parametrize("seed", range(4))
    def test_noise_that_grows_with_the_signal_keeps_the_peaks(self, seed):
        # Each peak carries several maxima above the limit.
        true = [600, 1400, 2200]
        s = _peaks(3000, *((c, 35., 10.) for c in true), noise=0.)
        rng = np.random.default_rng(seed)
        s = s * (1. + 0.03 * rng.normal(size=3000))
        s += 0.02 * rng.normal(size=3000)
        limit = _noise_limit(_quiet_windows(s)[2], len(s))
        assert len(_find_tops(s, limit)) > 10
        peaks, _, _ = locate_peaks(s)
        assert all(np.any(np.abs(peaks - c) < 35) for c in true)

    def test_a_negative_peak_is_not_returned(self):
        s = _peaks(2500, (400., 5., 6.), (1500., 10., -6.))
        assert not np.any(np.abs(locate_peaks(s)[0] - 1500) < 40)

    def test_the_bump_after_the_dip_is_not_a_peak(self):
        s = _peaks(2500, (300., 4., 5.), (325., 14., -3.), (326., 3., 2.),
                   (1200., 9., 6.))
        peaks, _, _ = locate_peaks(s)
        assert np.allclose(peaks, [300, 1200], atol=3)

    @pytest.mark.parametrize("seed", range(3))
    def test_the_dip_is_found_after_noise_bumps(self, seed):
        # The first tops are bumps of a louder start. None of them has a
        # trusted fit with these seeds.
        s = _peaks(2500, (700., 4., 5.), (712., 5., -3.), seed=seed)
        s[:200] += 0.1 * np.random.default_rng(seed + 100).normal(size=200)
        limit = _noise_limit(_quiet_windows(s)[2], len(s))
        assert _find_tops(s, limit)[0] < 200
        peaks, _, dip_end = locate_peaks(s)
        assert np.allclose(peaks, [700], atol=3)
        assert 715 < dip_end < 800

    def test_a_bad_second_fit_does_not_replace_a_good_first(
            self, monkeypatch):
        # The dip is before the peak, so the peak is fitted again.
        s = _peaks(2500, (700., 4., 6.), (690., 3., -3.), (1500., 10., 6.))
        fit_width = rg._fit_width

        def bad_near_the_dip(*args):
            fit = fit_width(*args)
            if args[4] < 1000 and args[8] >= 0:
                calls.append(fit)
                fit = fit._replace(trusted=False)
            return fit

        calls = []
        monkeypatch.setattr(rg, "_fit_width", bad_near_the_dip)
        peaks, _, _ = locate_peaks(s)
        assert calls
        assert np.allclose(peaks, [700, 1500], atol=3)

    def test_no_dip_gives_minus_one(self):
        assert locate_peaks(_peaks(2500, (400., 5., 6.)))[2] == -1

    @pytest.mark.parametrize("s", [
        np.zeros(500), np.full(500, 3.3), np.linspace(0., 1., 500),
        np.zeros(25)])
    def test_no_peak(self, s):
        peaks, widths, _ = locate_peaks(s)
        assert len(peaks) == len(widths) == 0

    def test_two_runs_give_the_same_result(self):
        s = _peaks(1500, (400., 5., 1.), (900., 10., 0.5), noise=0.05)
        a, b = locate_peaks(s), locate_peaks(s)
        assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
