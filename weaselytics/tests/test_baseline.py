from unittest import mock

import numpy as np
import pytest
from pybaselines import Baseline

from weaselytics import baseline as baseline_module
from weaselytics.baseline import (
    _R2_CHANNEL,
    _beads,
    _custom_beads,
    _r2,
    _r2_array,
    _r2_array_cached,
    _r2_cache_key,
    _relevant_regions,
    _split_regions,
    auto_beads,
)
from weaselytics.regions import _MIN_WINDOW, locate_peaks
from weaselytics.utils import r2_dw


class TestRelevantRegions:
    @staticmethod
    def _signal(n=2000, seed=8, noise=0.02):
        t = np.arange(n, dtype=float)
        s = 10. * np.exp(-0.5 * ((t - 700.) / 9.) ** 2)
        s += 8. * np.exp(-0.5 * ((t - 1200.) / 24.) ** 2)
        s += 0.3 * np.sin(2. * np.pi * t / 3. / n)
        return s + noise * np.random.default_rng(seed).normal(size=n)

    def test_peaked_signal_still_returns_regions(self):
        s = self._signal()
        peak_regions, sampling, scut = _relevant_regions(s)
        assert peak_regions is not None
        assert scut <= len(s)

    @pytest.mark.parametrize("scale", [1e-3, 0.1, 10., 1e4])
    def test_the_unit_of_the_signal_does_not_matter(self, scale):
        s = self._signal()
        ref = _relevant_regions(s)
        out = _relevant_regions(scale * s)
        assert np.array_equal(out[0], ref[0])
        assert np.array_equal(out[1], ref[1])
        assert out[2] == ref[2]

    def test_an_offset_does_not_matter(self):
        s = self._signal()
        ref = _relevant_regions(s)
        out = _relevant_regions(s - 50.)
        assert np.array_equal(out[0], ref[0])
        assert out[2] == ref[2]

    def test_a_wide_early_peak_is_kept(self):
        # A wide peak early in the record is kept whatever its width.
        t = np.arange(3000, dtype=float)
        s = 12. * np.exp(-0.5 * ((t - 420.) / 45.) ** 2)
        s += 6. * np.exp(-0.5 * ((t - 1500.) / 6.) ** 2)
        s += 0.02 * np.random.default_rng(3).normal(size=len(t))
        peak_regions, _, _ = _relevant_regions(s)
        assert any(a < 420 < b for a, b in peak_regions)

    def test_a_bump_below_the_bar_is_not_a_peak(self):
        n, noise = 2000, 0.05
        t = np.arange(n, dtype=float)
        s = 5. * np.exp(-0.5 * ((t - 700.) / 12.) ** 2)
        s += noise * np.random.default_rng(5).normal(size=n)
        without = _relevant_regions(s)[2]
        for height, moves in ((2., False), (12., True)):
            bump = height * noise * np.exp(-0.5 * ((t - 1500.) / 12.) ** 2)
            assert bool(_relevant_regions(s + bump)[2] > without) is moves

    def test_regions_stay_within_the_swept_part(self):
        # A bump at the start, whose region would begin at the first
        # sample, and a wide peak whose region would end after `scut`.
        n = 1500
        t = np.arange(n, dtype=float)
        s = 6. * np.exp(-0.5 * ((t - 8.) / 5.) ** 2)
        s += 9. * np.exp(-0.5 * ((t - 1440.) / 60.) ** 2)
        s += 7. * np.exp(-0.5 * ((t - 600.) / 3.) ** 2)
        s += 0.02 * np.random.default_rng(1).normal(size=n)
        peak_regions, sampling, scut = _relevant_regions(s)
        assert peak_regions[:, 0].min() > 0
        assert peak_regions.max() < scut <= n
        assert np.all(peak_regions[:, 1] > peak_regions[:, 0])
        assert len(sampling) == len(peak_regions)

    def test_a_blank_with_a_start_bump_has_no_region(self):
        # The bump at the start is the only region left once the t0
        # peak, the narrowest, is left out. It starts at the first
        # sample, so it is dropped too (#31).
        n = 1500
        t = np.arange(n, dtype=float)
        s = 4. * np.exp(-0.5 * ((t - 10.) / 6.) ** 2)
        s += 6. * np.exp(-0.5 * ((t - 550.) / 4.) ** 2)
        s += 0.02 * np.random.default_rng(2).normal(size=n)
        peak_regions, sampling, scut = _relevant_regions(s)
        assert peak_regions is None
        assert np.array_equal(sampling, [1])
        assert scut < n

    def test_a_hump_gives_way_to_the_peaks_on_it(self):
        # A hump of the baseline, taller than the two small peaks on
        # its flanks, gave one region over the whole hump.
        n = 3000
        t = np.arange(n, dtype=float)
        s = sum(h * np.exp(-0.5 * ((t - c) / w) ** 2)
                for c, w, h in ((1500., 250., 20.), (1300., 6., 3.),
                                (1700., 8., 3.), (600., 4., 8.)))
        s += 0.02 * np.random.default_rng(4).normal(size=n)
        peak_regions, _, _ = _relevant_regions(s)
        for apex in (1300, 1700):
            hit = [(a, b) for a, b in peak_regions if a <= apex <= b]
            assert len(hit) == 1 and hit[0][1] - hit[0][0] < 50
        assert np.all(peak_regions[:, 1] - peak_regions[:, 0] < 400)

    def test_featureless_signal_degrades_without_error(self):
        for s in (np.zeros(500), np.linspace(0., 1., 500)):
            peak_regions, sampling, scut = _relevant_regions(s)
            assert peak_regions is None
            assert np.array_equal(sampling, [1])
            assert scut == len(s)

    def test_a_peak_near_the_start_does_not_set_the_decimation(self):
        # A narrow bump at sample 12, as some detectors give, is the
        # narrowest peak found.
        t = np.arange(2000.)
        s = sum(h * np.exp(-0.5 * ((t - c) / w) ** 2)
                for c, w, h in ((12., 2., 3.), (600., 5., 10.),
                                (1300., 12., 8.)))
        s += 0.02 * np.random.default_rng(2).normal(size=len(t))
        peaks, widths, _ = locate_peaks(s)
        assert peaks[0] < _MIN_WINDOW and widths[0] == widths.min()
        peak_regions, sampling, scut = _relevant_regions(s)
        regions, k = _split_regions(peaks[1:], widths[1:], scut)
        assert np.array_equal(peak_regions, regions)
        assert np.array_equal(sampling, k)
        # With the bump, the peak at 600 would have had a region too.
        assert len(_split_regions(peaks, widths, scut)[0]) == 2

    def test_a_negative_peak_gives_no_region(self):
        t = np.arange(2000, dtype=float)
        s = sum(h * np.exp(-0.5 * ((t - c) / w) ** 2)
                for c, w, h in ((400., 5., 10.), (1400., 12., 8.)))
        s += 0.02 * np.random.default_rng(3).normal(size=len(t))
        dip = 5. * np.exp(-0.5 * ((t - 900.) / 9.) ** 2)
        with_dip = _relevant_regions(s - dip)[0]
        assert with_dip is not None
        assert not np.any((with_dip[:, 0] <= 900) & (with_dip[:, 1] >= 900))

    def test_scut_never_cuts_the_injection_dip(self):
        # The injection is the only peak, and its dip ends more than two
        # widths after it.
        t = np.arange(2500, dtype=float)
        s = (5. * np.exp(-0.5 * ((t - 700.) / 4.) ** 2)
             - 3. * np.exp(-0.5 * ((t - 720.) / 10.) ** 2)
             + np.random.default_rng(0).normal(scale=0.02, size=2500))
        peaks, widths, dip_end = locate_peaks(s)
        assert dip_end > peaks[-1] + 2. * widths[-1] + 1.
        assert _relevant_regions(s)[2] == dip_end + 1

    def test_a_wide_region_stops_at_scut(self):
        # A wide last peak whose region reaches past the end of the
        # signal.
        t = np.arange(2500, dtype=float)
        s = 20. * np.exp(-0.5 * ((t - 2400.) / 100.) ** 2)
        s += 9. * np.exp(-0.5 * ((t - 400.) / 8.) ** 2)
        s += 9. * np.exp(-0.5 * ((t - 1000.) / 4.) ** 2)
        s += 0.02 * np.random.default_rng(1).normal(size=len(t))
        peak_regions, _, scut = _relevant_regions(s)
        assert scut == len(t)
        assert peak_regions[:, 1].max() == scut - 1

    @pytest.mark.parametrize("offset", [0., 0.1, 1.008, 12.3])
    def test_a_noiseless_signal_ignores_an_offset(self, offset):
        t = np.arange(1500.)
        s = 5. * np.exp(-0.5 * ((t - 400.) / 8.) ** 2)
        s += 9. * np.exp(-0.5 * ((t - 900.) / 12.) ** 2)
        s = np.round(s / 0.144) * 0.144
        ref, out = _relevant_regions(s), _relevant_regions(s + offset)
        assert np.array_equal(out[0], ref[0])
        assert out[2] == ref[2]


class TestSplitRegions:
    """Each peak but the narrowest has its own region and decimation."""

    def test_separate_peaks(self):
        r, k = _split_regions(np.array([100, 300, 600]),
                              np.array([4., 10., 20.]), 1000)
        # The narrowest has none; the others reach 0.85 FWHM.
        assert r.tolist() == [[291, 309], [583, 617]]
        assert k.tolist() == [3, 5]

    def test_neighbours_touch_and_keep_their_own_decimation(self):
        r, k = _split_regions(np.array([50, 300, 325]),
                              np.array([4., 20., 24.]), 1000)
        # The narrower peak keeps the samples both bars hold.
        assert r.tolist() == [[283, 317], [317, 346]]
        assert k.tolist() == [5, 6]

    def test_a_narrow_peak_cuts_a_wide_one_in_two(self):
        r, k = _split_regions(np.array([50, 300, 310]),
                              np.array([4., 100., 10.]), 1000)
        assert r.tolist() == [[215, 301], [301, 319], [319, 385]]
        assert k.tolist() == [22, 3, 22]

    def test_the_narrowest_peak_leaves_a_hole(self):
        r, _ = _split_regions(np.array([300, 310]), np.array([100., 4.]),
                              1000)
        assert r.tolist() == [[215, 306], [314, 385]]

    def test_a_region_at_the_first_sample_is_dropped(self):
        r, _ = _split_regions(np.array([10, 300, 600]),
                              np.array([20., 4., 20.]), 1000)
        assert r.tolist() == [[583, 617]]

    def test_regions_end_before_scut(self):
        r, _ = _split_regions(np.array([100, 590]), np.array([4., 40.]),
                              600)
        assert r.tolist() == [[556, 599]]

    def test_one_peak_or_equal_peaks_give_no_region(self):
        for w in ([10.], [10., 10.]):
            r, k = _split_regions(np.arange(1, len(w) + 1) * 100,
                                  np.array(w), 1000)
            assert r.shape == (0, 2) and len(k) == 0

    def test_overlapping_regions_reach_the_fit(self):
        # `custom_bc` refuses regions that overlap.
        t = np.arange(1500.)
        s = sum(h * np.exp(-0.5 * ((t - c) / w)**2) for c, w, h in (
            (300., 4., 6.), (800., 15., 6.), (850., 15., 4.)))
        s += 0.02 * np.random.default_rng(0).normal(size=len(t))
        r, k, scut = _relevant_regions(s)
        assert len(r) == 2 and r[0, 1] == r[1, 0]
        bl, _ = _custom_beads(Baseline(t), s, regions=r, sampling=k)
        assert np.all(np.isfinite(bl))


class TestFcutoffSelection:
    """Stage 3 reduces the surviving plateau to a single cutoff.

    The record is deliberately long: the fundamental is `1 / n_used`,
    so a short one puts the sub-fundamental clip ABOVE the plateau of
    the test curve and stage 2 legitimately removes everything, which
    would test the wrong thing.
    """

    _N = 1000

    def _drive(self, r2):
        x = np.linspace(0, 10, 4000)
        s = np.exp(-0.5 * ((x - 5.0) / 0.5) ** 2)
        # _fcutoff requests the Durbin-Watson array and the sensitivity
        # curve too, so the mock returns the (r2, dw, sensitivity) tuple.
        # Neither extra is used by the assertions here; dw is filled with
        # 2.0, the value at which the residual is uncorrelated.
        with mock.patch.object(
                baseline_module, "_r2_array_cached",
                return_value=(np.ascontiguousarray(r2),
                              np.full_like(r2, 2.0, dtype=float),
                              np.zeros_like(r2, dtype=float))):
            return baseline_module._fcutoff(s, x, len(s), num=self._N,
                                            method="beads")

    def test_a_well_formed_curve_selects_the_centre(self):
        t = np.linspace(0, 1, self._N)
        r2 = 0.999 - 0.5 / (1 + np.exp(-(t - 0.55) * 25))
        fcut, plot_data = self._drive(r2)
        assert 0.0 < fcut < 0.5
        # the cutoff is the geometric centre of what stage 2 left
        surviving = plot_data["cp_surviving"]
        grid = plot_data["fcut_range"]
        idx = np.flatnonzero(surviving)
        assert idx.size
        splits = np.where(np.diff(idx) > 1)[0] + 1
        region = np.split(idx, splits)[-1]
        # The centre is taken on the index axis and therefore lands on a
        # grid point the sweep evaluated, so it equals the geometric mean
        # of the region's ends only when their sum is even. Comparing the
        # index avoids asserting a parity accident.
        centre = int(round(0.5 * (region[0] + region[-1])))
        assert fcut == pytest.approx(grid[centre])
        step = grid[1] / grid[0]
        assert fcut / np.sqrt(grid[region[0]] * grid[region[-1]]) == (
            pytest.approx(1.0, rel=step - 1.0))

    def test_no_surviving_plateau_raises_a_described_error(self):
        # A pure descent: nothing is flat, so stage 2 leaves nothing and
        # there is no region to take the centre of. Failing loudly beats
        # substituting a cutoff -- a wrong fcut silently biases every
        # area derived from it.
        t = np.linspace(0, 1, self._N)
        with pytest.raises(ValueError, match="no surviving plateau"):
            self._drive(0.999 - 0.9 * t)

    def test_no_surviving_plateau_still_prints_both_figures(self, tmp_path):
        # The signal that fails gets its r2 diagnostic and its input
        # signal drawn like every other one, and the error is unchanged.
        t = np.linspace(0, 1, self._N)
        r2 = 0.999 - 0.9 * t
        x = np.linspace(0, 10, 4000)
        s = np.exp(-0.5 * ((x - 5.0) / 0.5) ** 2)
        path = str(tmp_path / "sig.txt")
        with mock.patch.object(
                baseline_module, "_r2_array_cached",
                return_value=(r2, np.full_like(r2, 2.0),
                              np.zeros_like(r2))):
            with pytest.raises(baseline_module.NoSurvivingRegionError,
                               match="no surviving plateau") as err:
                auto_beads(s, x, method="beads", print_plot=True,
                           path=path, output_dir=str(tmp_path))
        assert isinstance(err.value, ValueError)
        assert err.value.plot_data["fcut"] is None
        assert (tmp_path / "r2_plots" / "sig_r2.png").is_file()
        assert (tmp_path / "images" / "sig.png").is_file()

    def test_no_surviving_plateau_without_plots_writes_nothing(
            self, tmp_path):
        t = np.linspace(0, 1, self._N)
        r2 = 0.999 - 0.9 * t
        x = np.linspace(0, 10, 4000)
        s = np.exp(-0.5 * ((x - 5.0) / 0.5) ** 2)
        with mock.patch.object(
                baseline_module, "_r2_array_cached",
                return_value=(r2, np.full_like(r2, 2.0),
                              np.zeros_like(r2))):
            with pytest.raises(baseline_module.NoSurvivingRegionError):
                auto_beads(s, x, method="beads",
                           path=str(tmp_path / "sig.txt"),
                           output_dir=str(tmp_path))
        assert not any(tmp_path.iterdir())


class TestBeads:
    def test_beads_returns_baseline_and_params(self):
        x = np.linspace(0, 10, 101)
        rng = np.random.default_rng(100)
        y = 3.0 * np.exp(-0.5 * ((x - 5.0) / 0.8) ** 2)
        y += 0.1 * (x - 5.0)
        y += 0.01 * rng.normal(size=len(x))
        baseline_fitter = Baseline(x_data=x)
        bl, params = _beads(baseline_fitter, y, freq_cutoff=0.01)
        assert bl is not None
        assert len(bl) == len(y)
        assert "signal" in params

    def test_r2_returns_float(self):
        x = np.linspace(0, 10, 101)
        rng = np.random.default_rng(101)
        y = 3.0 * np.exp(-0.5 * ((x - 5.0) / 0.8) ** 2)
        y += 0.1 * (x - 5.0)
        y += 0.01 * rng.normal(size=len(x))
        baseline_fitter = Baseline(x_data=x)
        result = _r2(_beads, baseline_fitter, y, 0.01)
        assert isinstance(result, float)
        assert 0.0 <= result <= 1.0

    def test_r2_is_computed_on_the_baseline_corrected_signal(self):
        # `r2` must be the Durbin-Watson statistic of `y - baseline`
        # (the corrected signal `c + e` of Navarro-Huerta Eq. 12), not
        # of the denoised `params["signal"]`. The noise is the white
        # floor the drop is measured against; removing it removes what
        # makes the statistic diagnostic.
        x = np.linspace(0, 10, 101)
        rng = np.random.default_rng(104)
        y = 3.0 * np.exp(-0.5 * ((x - 5.0) / 0.8) ** 2)
        y += 0.1 * (x - 5.0)
        y += 0.01 * rng.normal(size=len(x))
        baseline_fitter = Baseline(x_data=x)
        bl, params = _beads(baseline_fitter, y, freq_cutoff=0.01)
        assert _r2(_beads, baseline_fitter, y, 0.01) == pytest.approx(
            r2_dw(y - bl))
        # and specifically not the denoised component
        assert _r2(_beads, baseline_fitter, y, 0.01) != pytest.approx(
            r2_dw(params["signal"]))

    def test_r2_agrees_between_beads_and_custom_beads(self):
        # Both paths must correlate the same quantity, so that plateau
        # logic tuned on one transfers to the other. This failed before
        # the channel was changed: `_custom_beads` rebuilt
        # `params["signal"]` with a noise term interpolated from the
        # reduced grid, exact outside the regions and absent inside
        # them, leaving raw point-to-point noise on the interiors.
        #
        # The fixture is blank-like on purpose. The failure scaled as
        # (region coverage x noise) / analyte amplitude, so a strong
        # peak hides it entirely; with a negligible analyte the old
        # channel gave 0.020 against 0.924 for `beads`.
        x = np.linspace(0, 40, 1200)
        rng = np.random.default_rng(105)
        y = 0.03 * np.exp(-0.5 * ((x - 30.0) / 2.5) ** 2)
        y += 0.5 * np.exp(-x / 12.0)
        y += 0.01 * rng.normal(size=len(x))
        baseline_fitter = Baseline(x_data=x)
        plain = _r2(_beads, baseline_fitter, y, 0.01)
        custom = _r2(_custom_beads, baseline_fitter, y, 0.01,
                     regions=np.array([[820, 980]]),
                     sampling=np.array([8]))
        assert custom == pytest.approx(plain, abs=0.05)

    def test_r2_cache_key_survives_a_one_ulp_grid_difference(self):
        # `np.geomspace` is not bit-reproducible across numpy versions
        # and platforms: between this machine and the cluster, 48 of
        # 1000 grid values differed in their last bit. Hashing the raw
        # float64 bytes made the cache unshareable, so the sweep was
        # recomputed on every machine.
        signal = np.linspace(0.0, 1.0, 200)
        grid = np.geomspace(1e-5, 0.5, 1000, endpoint=False)
        nudged = grid.copy()
        nudged[::20] = np.nextafter(nudged[::20], np.inf)
        assert not np.array_equal(grid, nudged)
        assert _r2_cache_key(_beads, signal, grid, "freq_cutoff", {}) == \
            _r2_cache_key(_beads, signal, nudged, "freq_cutoff", {})

    def test_r2_cache_key_survives_a_one_ulp_signal_difference(self):
        # Same hazard on the other array, and the one the first attempt
        # missed: the signal arrives as `log10(s - min(s) + eps)`, and
        # `np.log10` is not identical across libm implementations. With
        # the grid quantised but the signal still hashed as float64,
        # the cluster's cache still missed locally on all four signals
        # checked.
        grid = np.geomspace(1e-5, 0.5, 1000, endpoint=False)
        signal = np.log10(np.linspace(0.0, 4.5, 3000) + 1.0)
        nudged = signal.copy()
        nudged[::7] = np.nextafter(nudged[::7], np.inf)
        assert not np.array_equal(signal, nudged)
        assert _r2_cache_key(_beads, signal, grid, "freq_cutoff", {}) == \
            _r2_cache_key(_beads, nudged, grid, "freq_cutoff", {})

    def test_r2_cache_key_separates_a_different_truncation(self):
        # A different `scut` must never collide, however close the
        # retained values are: the lengths are hashed explicitly.
        grid = np.geomspace(1e-5, 0.5, 1000, endpoint=False)
        signal = np.log10(np.linspace(0.0, 4.5, 3000) + 1.0)
        assert _r2_cache_key(_beads, signal, grid, "freq_cutoff", {}) != \
            _r2_cache_key(_beads, signal[:-1], grid, "freq_cutoff", {})

    def test_r2_cache_key_still_separates_real_signals(self):
        grid = np.geomspace(1e-5, 0.5, 1000, endpoint=False)
        rng = np.random.default_rng(11)
        base_signal = np.log10(np.linspace(0.0, 4.5, 3000) + 1.0)
        base = _r2_cache_key(_beads, base_signal, grid, "freq_cutoff", {})
        # a perturbation far below detector noise but far above float32
        other = base_signal + 1e-5 * rng.normal(size=len(base_signal))
        assert _r2_cache_key(_beads, other, grid, "freq_cutoff", {}) != base

    def test_r2_cache_key_still_separates_real_grid_changes(self):
        signal = np.linspace(0.0, 1.0, 200)
        base = _r2_cache_key(
            _beads, signal, np.geomspace(1e-5, 0.5, 1000, endpoint=False),
            "freq_cutoff", {})
        for other in (np.geomspace(1e-5, 0.5, 999, endpoint=False),
                      np.geomspace(2e-5, 0.5, 1000, endpoint=False),
                      np.geomspace(1e-5, 0.4, 1000, endpoint=False)):
            assert _r2_cache_key(_beads, signal, other,
                                 "freq_cutoff", {}) != base

    def test_r2_cache_key_tracks_the_channel(self):
        # The channel is not an input to the fit, so a change to it
        # leaves signal, param_range and kwargs untouched. Without the
        # channel token in the key, stale curves would be served.
        signal = np.linspace(0.0, 1.0, 50)
        param_range = np.geomspace(1e-4, 0.4, 10)
        key = _r2_cache_key(_beads, signal, param_range, "freq_cutoff", {})
        assert _R2_CHANNEL in ("y-baseline-dw",)
        import unittest.mock as mock
        with mock.patch.object(baseline_module, "_R2_CHANNEL", "other"):
            other = _r2_cache_key(_beads, signal, param_range,
                                  "freq_cutoff", {})
        assert key != other

    def test_r2_different_cutoff_gives_different_result(self):
        x = np.linspace(0, 10, 101)
        rng = np.random.default_rng(102)
        y = 3.0 * np.exp(-0.5 * ((x - 5.0) / 0.8) ** 2)
        y += 0.1 * (x - 5.0)
        y += 0.01 * rng.normal(size=len(x))
        baseline_fitter = Baseline(x_data=x)
        r2_low = _r2(_beads, baseline_fitter, y, 0.005)
        r2_high = _r2(_beads, baseline_fitter, y, 0.05)
        assert r2_low != r2_high

    def test_r2_array_returns_correct_length(self):
        x = np.linspace(0, 10, 101)
        rng = np.random.default_rng(103)
        y = 3.0 * np.exp(-0.5 * ((x - 5.0) / 0.8) ** 2)
        y += 0.1 * (x - 5.0)
        y += 0.01 * rng.normal(size=len(x))
        baseline_fitter = Baseline(x_data=x)
        param_range = np.geomspace(0.001, 0.1, 10)
        result = _r2_array(_beads, baseline_fitter, y, param_range)
        assert len(result) == len(param_range)
        assert all(0.0 <= v <= 1.0 for v in result)

    def test_custom_beads_returns_baseline_and_params(self):
        x = np.linspace(0, 10, 101)
        rng = np.random.default_rng(104)
        y = 3.0 * np.exp(-0.5 * ((x - 5.0) / 0.8) ** 2)
        y += 0.1 * (x - 5.0)
        y += 0.01 * rng.normal(size=len(x))
        baseline_fitter = Baseline(x_data=x)
        bl, params = _custom_beads(baseline_fitter, y, freq_cutoff=0.01)
        assert bl is not None
        assert len(bl) == len(y)
        assert "noise" in params
        assert "signal" in params

    def test_beads_refuses_an_unknown_keyword(self):
        x = np.linspace(0, 10, 101)
        y = np.exp(-0.5 * ((x - 5.0) / 0.8) ** 2)
        with pytest.raises(TypeError, match="lam_0"):
            _beads(Baseline(x_data=x), y, freq_cutoff=0.01, lam_0=1.0)

    def test_custom_beads_refuses_an_unknown_keyword(self):
        x = np.linspace(0, 10, 101)
        y = np.exp(-0.5 * ((x - 5.0) / 0.8) ** 2)
        with pytest.raises(TypeError, match="lam_0"):
            _custom_beads(Baseline(x_data=x), y, freq_cutoff=0.01,
                          lam_0=1.0)


class TestAutoBeads:
    def test_with_explicit_freq_cutoff(self):
        x = np.linspace(0, 10, 101)
        rng = np.random.default_rng(105)
        y = 3.0 * np.exp(-0.5 * ((x - 5.0) / 0.8) ** 2)
        y += 0.1 * (x - 5.0)
        y += 0.01 * rng.normal(size=len(x))
        baseline, params = auto_beads(
            y, x, freq_cutoff=0.01, method="beads"
        )
        assert len(baseline) == len(y)
        assert "signal" in params

    def test_with_custom_beads_method(self):
        x = np.linspace(0, 10, 101)
        rng = np.random.default_rng(106)
        y = 3.0 * np.exp(-0.5 * ((x - 5.0) / 0.8) ** 2)
        y += 0.1 * (x - 5.0)
        y += 0.01 * rng.normal(size=len(x))
        baseline, params = auto_beads(
            y, x, freq_cutoff=0.01, method="custom_beads"
        )
        assert len(baseline) == len(y)
        assert "noise" in params

    def test_default_method_is_custom_beads(self):
        """The default fits through custom_bc, not the plain path.

        Every other test passes `method` explicitly, so nothing else
        here notices if the default moves. It matters: the two paths
        put the collapse of the r2 curve at different cutoffs, and the
        selection anchors on the last plateau before it.

        Routing is asserted directly rather than through the fitted
        baseline, because the two paths return the identical baseline
        whenever ``_relevant_regions`` finds no region, which is the
        case on small synthetic traces.
        """
        x = np.linspace(0, 10, 201)
        rng = np.random.default_rng(107)
        y = 3.0 * np.exp(-0.5 * ((x - 3.0) / 0.3) ** 2)
        y += 2.0 * np.exp(-0.5 * ((x - 7.0) / 1.2) ** 2)
        y += 0.1 * (x - 5.0)
        y += 0.01 * rng.normal(size=len(x))

        import weaselytics.baseline as bl_mod
        called = []
        real = bl_mod._custom_beads

        def spy(*args, **kwargs):
            called.append(kwargs.get('regions', 'missing'))
            return real(*args, **kwargs)

        bl_mod._custom_beads = spy
        # The dispatch table is rebuilt per call from module globals.
        try:
            baseline, params = auto_beads(y, x, freq_cutoff=0.01)
        finally:
            bl_mod._custom_beads = real

        assert called, "auto_beads did not route through _custom_beads"
        assert len(baseline) == len(y)
        # `noise` is rebuilt only on the custom_bc path.
        assert "noise" in params

    def test_alpha_reaches_the_final_fit(self):
        x = np.linspace(0, 10, 101)
        rng = np.random.default_rng(109)
        y = 3.0 * np.exp(-0.5 * ((x - 5.0) / 0.8) ** 2)
        y += 0.1 * (x - 5.0)
        y += 0.05 * rng.normal(size=len(x))
        kw = dict(freq_cutoff=0.01, method="beads")
        _, p1 = auto_beads(y, x, **kw)
        _, p10 = auto_beads(y, x, alpha=10.0, **kw)
        _, ref = _beads(Baseline(x_data=x), y, freq_cutoff=0.01,
                        asymmetry=1.0, fit_parabola=True, alpha=10.0,
                        parabola_len=3)
        np.testing.assert_array_equal(p10["signal"], ref["signal"])
        assert not np.allclose(p10["signal"], p1["signal"])

    def test_parabola_len_reaches_the_final_fit(self):
        x = np.linspace(0, 10, 101)
        rng = np.random.default_rng(110)
        y = 3.0 * np.exp(-0.5 * ((x - 5.0) / 0.8) ** 2)
        y += 0.1 * (x - 5.0) ** 2
        y += 0.2 * rng.normal(size=len(x))
        # An outlying endpoint, so the window length changes the
        # parabola: pybaselines then replaces it with the edge median.
        y[0] += 5.0
        kw = dict(freq_cutoff=0.01, method="beads")
        bl3, _ = auto_beads(y, x, **kw)
        bl9, _ = auto_beads(y, x, parabola_len=9, **kw)
        ref, _ = _beads(Baseline(x_data=x), y, freq_cutoff=0.01,
                        asymmetry=1.0, fit_parabola=True, alpha=1.0,
                        parabola_len=9)
        np.testing.assert_array_equal(bl9, ref)
        assert not np.allclose(bl9, bl3)

    def test_raises_on_invalid_asymmetry(self):
        x = np.linspace(0, 10, 50)
        y = np.ones(50)
        msg = "asymmetry must be greater than 0"
        with pytest.raises(ValueError, match=msg):
            auto_beads(y, x, freq_cutoff=0.01, asymmetry=-1)

    def test_raises_on_invalid_method(self):
        x = np.linspace(0, 10, 50)
        rng = np.random.default_rng(107)
        y = rng.normal(size=50)
        msg = "method 'invalid' is not implemented"
        with pytest.raises(ValueError, match=msg):
            auto_beads(y, x, freq_cutoff=0.01, method="invalid")

    def test_raises_on_invalid_freq_cutoff(self):
        x = np.linspace(0, 10, 50)
        rng = np.random.default_rng(108)
        y = rng.normal(size=50)
        msg = "cutoff frequency must be 0 < freq_cutoff < 0.5"
        with pytest.raises(ValueError, match=msg):
            auto_beads(y, x, freq_cutoff=0.0)


class TestR2ArrayCached:
    def _setup(self):
        x = np.linspace(0, 10, 101)
        rng = np.random.default_rng(104)
        y = 3.0 * np.exp(-0.5 * ((x - 5.0) / 0.8) ** 2)
        y += 0.1 * (x - 5.0)
        y += 0.01 * rng.normal(size=len(x))
        baseline_fitter = Baseline(x_data=x)
        param_range = np.geomspace(0.001, 0.1, 10)
        return baseline_fitter, y, param_range

    def test_no_cache_dir_matches_uncached(self):
        baseline_fitter, y, param_range = self._setup()
        expected = _r2_array(_beads, baseline_fitter, y, param_range)
        result = _r2_array_cached(_beads, baseline_fitter, y, param_range)
        assert np.allclose(result, expected)

    def test_cache_roundtrip(self, tmp_path):
        baseline_fitter, y, param_range = self._setup()
        cache_dir = str(tmp_path / "cache")
        cold = _r2_array_cached(
            _beads, baseline_fitter, y, param_range,
            cache_dir=cache_dir, path="./sample.txt")
        cache_files = list((tmp_path / "cache").glob("sample__r2__*.npz"))
        assert len(cache_files) == 1
        warm = _r2_array_cached(
            _beads, baseline_fitter, y, param_range,
            cache_dir=cache_dir, path="./sample.txt")
        assert np.array_equal(cold, warm)
        # No second file was written on the warm call
        assert len(list((tmp_path / "cache").glob("*.npz"))) == 1

    def test_cache_file_is_self_contained(self, tmp_path):
        baseline_fitter, y, param_range = self._setup()
        cache_dir = str(tmp_path / "cache")
        r2_val = _r2_array_cached(
            _beads, baseline_fitter, y, param_range,
            cache_dir=cache_dir, path="./sample.txt")
        cache_file = next((tmp_path / "cache").glob("*.npz"))
        with np.load(cache_file) as data:
            assert np.array_equal(data["fcut_range"], param_range)
            assert np.array_equal(data["r2_val"], r2_val)

    def test_new_kwargs_evict_stale_entry(self, tmp_path):
        baseline_fitter, y, param_range = self._setup()
        cache_dir = str(tmp_path / "cache")
        _r2_array_cached(
            _beads, baseline_fitter, y, param_range,
            cache_dir=cache_dir, path="./sample.txt", asymmetry=1.0)
        old_file = next((tmp_path / "cache").glob("*.npz"))
        _r2_array_cached(
            _beads, baseline_fitter, y, param_range,
            cache_dir=cache_dir, path="./sample.txt", asymmetry=6.0)
        # The stale entry was replaced, not accumulated
        cache_files = list((tmp_path / "cache").glob("*.npz"))
        assert len(cache_files) == 1
        assert cache_files[0] != old_file
        # The new entry is a valid cache hit for the new kwargs
        warm = _r2_array_cached(
            _beads, baseline_fitter, y, param_range,
            cache_dir=cache_dir, path="./sample.txt", asymmetry=6.0)
        assert len(list((tmp_path / "cache").glob("*.npz"))) == 1
        assert len(warm) == len(param_range)

    def test_new_signal_evicts_stale_entry(self, tmp_path):
        baseline_fitter, y, param_range = self._setup()
        cache_dir = str(tmp_path / "cache")
        _r2_array_cached(
            _beads, baseline_fitter, y, param_range,
            cache_dir=cache_dir, path="./sample.txt")
        _r2_array_cached(
            _beads, baseline_fitter, y + 0.1, param_range,
            cache_dir=cache_dir, path="./sample.txt")
        assert len(list((tmp_path / "cache").glob("*.npz"))) == 1

    def test_eviction_only_touches_same_stem(self, tmp_path):
        baseline_fitter, y, param_range = self._setup()
        cache_dir = str(tmp_path / "cache")
        _r2_array_cached(
            _beads, baseline_fitter, y, param_range,
            cache_dir=cache_dir, path="./sample.txt")
        _r2_array_cached(
            _beads, baseline_fitter, y, param_range,
            cache_dir=cache_dir, path="./other.txt")
        # One entry per data file is kept
        assert len(list((tmp_path / "cache").glob("sample__r2__*.npz"))) == 1
        assert len(list((tmp_path / "cache").glob("other__r2__*.npz"))) == 1


class TestR2ArrayParallel:
    def test_parallel_matches_serial(self):
        x = np.linspace(0, 10, 101)
        rng = np.random.default_rng(105)
        y = 3.0 * np.exp(-0.5 * ((x - 5.0) / 0.8) ** 2)
        y += 0.1 * (x - 5.0)
        y += 0.01 * rng.normal(size=len(x))
        baseline_fitter = Baseline(x_data=x)
        param_range = np.geomspace(0.001, 0.1, 10)
        serial = _r2_array(_beads, baseline_fitter, y, param_range)
        parallel = _r2_array(_beads, baseline_fitter, y, param_range,
                             workers=2)
        assert len(parallel) == len(param_range)
        assert np.allclose(parallel, serial)

    def test_more_workers_than_params(self):
        x = np.linspace(0, 10, 101)
        rng = np.random.default_rng(106)
        y = 3.0 * np.exp(-0.5 * ((x - 5.0) / 0.8) ** 2)
        y += 0.01 * rng.normal(size=len(x))
        baseline_fitter = Baseline(x_data=x)
        param_range = np.geomspace(0.001, 0.1, 3)
        serial = _r2_array(_beads, baseline_fitter, y, param_range)
        parallel = _r2_array(_beads, baseline_fitter, y, param_range,
                             workers=8)
        assert np.allclose(parallel, serial)


class TestSensitivityCurve:
    def _setup(self):
        x = np.linspace(0, 10, 101)
        rng = np.random.default_rng(107)
        y = 3.0 * np.exp(-0.5 * ((x - 5.0) / 0.8) ** 2)
        y += 0.1 * (x - 5.0)
        y += 0.01 * rng.normal(size=len(x))
        return Baseline(x_data=x), y, np.geomspace(0.001, 0.1, 12)

    def test_shape_first_zero_and_nonnegative(self):
        fitter, y, pr = self._setup()
        r2, stab = _r2_array(_beads, fitter, y, pr, return_sensitivity=True)
        assert stab.shape == r2.shape == pr.shape
        assert stab[0] == 0.0
        assert np.all(stab >= 0.0)
        assert np.all(np.isfinite(stab))

    def test_default_returns_only_r2(self):
        fitter, y, pr = self._setup()
        out = _r2_array(_beads, fitter, y, pr)
        assert isinstance(out, np.ndarray)

    def test_parallel_matches_serial(self):
        # The seam stitching across worker chunks must reproduce the
        # serial step-to-step baseline change exactly.
        fitter, y, pr = self._setup()
        _, s_serial = _r2_array(_beads, fitter, y, pr, return_sensitivity=True)
        _, s_par = _r2_array(_beads, fitter, y, pr, workers=3,
                             return_sensitivity=True)
        assert np.allclose(s_par, s_serial)

    def test_cache_stores_and_restores_sensitivity(self, tmp_path):
        fitter, y, pr = self._setup()
        cd = str(tmp_path / "cache")
        r2c, sc = _r2_array_cached(_beads, fitter, y, pr, cache_dir=cd,
                                   path="./s.txt", return_sensitivity=True)
        r2w, sw = _r2_array_cached(_beads, fitter, y, pr, cache_dir=cd,
                                   path="./s.txt", return_sensitivity=True)
        assert np.array_equal(sc, sw)
        assert np.array_equal(r2c, r2w)
        cache_file = list((tmp_path / "cache").glob("*.npz"))[0]
        with np.load(cache_file) as d:
            assert "sensitivity" in d.files

class TestRelevantRegionsHasNoDetrend:
    """The peaks and their widths are measured on the raw signal.

    An N/4 rolling-median detrend (6a1a380) was removed on 2026-08-17.
    Measured against the true widths of 1520 peaks over 576 synthetic
    chromatograms -- truth taken as the apex and FWHM of the noise-free
    EMG profiles, not the stored Gaussian parameters -- it was worse
    than the raw curve on median error (4.83 vs 4.22), on p90 (84 vs
    45) and on bias (-17.1 vs +4.9), and it biased widths NARROW.
    """

    def test_no_median_detrend(self):
        import inspect

        from weaselytics import regions

        assert 'median_filter' not in inspect.getsource(regions), (
            'the rolling-median detrend is back; it measures widths '
            'narrower than the truth')
