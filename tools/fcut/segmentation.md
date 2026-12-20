# How `fcut` is chosen

The Baseline Estimation And Denoising with Sparsity (BEADS) algorithm \[[9](#ning)\] is a robust method for baseline correction and noise reduction. It separates the baseline from the analytical signal in the frequency domain, and the main challenge in its application is choosing an appropriate cutoff frequency between the two, since the resulting baseline is highly sensitive to this parameter. In addition, the optimal cutoff may vary from one chromatogram to another. This document describes how that cutoff frequency is determined by Weaselytics in an unsupervised manner, using the autocorrelation-based strategy introduced by Navarro-Huerta et al. \[[1](#nh)\].

In line with Navarro-Huerta et al. \[[1](#nh)\], BEADS represents a signal `y` (in this context, a chromatogram) as the sum of three terms, `y = c + b + e`: the sparse signal `c`, the baseline `b`, and the noise `e`. The cutoff frequency `fcut` specifies the boundary between `b` and the joint contribution of `c` and `e`.

Since the true baseline in an experiment is never directly observable, `fcut` cannot be optimized by simply sweeping over values and picking the one that minimizes an error against known ground truth. Instead, Navarro-Huerta et al. vary `fcut` across a range and, for each candidate value, compute the autocorrelation coefficient `r²` of the residual `y - b`. When `r²` is plotted against `fcut`, the curve displays broad, nearly flat regions where the fit changes little with `fcut`, separated by intervals where `r²` decreases; the flat regions are referred to as plateaus, the decreasing regions as drops. The most suitable `fcut` is selected from a plateau, typically from the last plateau before `r²` drops toward zero or reaches its minimum.

Identifying this by eye on a single chromatogram is straightforward. Performing the same task unsupervised for every chromatogram in a run is harder on two counts:

* **Plateaus must be algorithmically defined.** What looks like a plateau to a person is cumbersome to formalize, because it is never perfectly flat: the relevant plateau usually slopes downward over more than an order of magnitude in `fcut`.
* **Not all plateaus are admissible solutions.** Each decrease in `r²` signals that correlated structure has been removed from the signal, but does not distinguish whether that structure corresponds to baseline drift, noise or peaks; the curve therefore narrows down the plausible range without uniquely indicating the correct point.

The procedure adopted here proceeds in three phases: identify flat segments, eliminate those that cannot contain the solution, and then select a point from the remaining candidates. It is implemented in `weaselytics/segmentation.py` and `baseline._fcutoff`. Methods previously explored for the first phase and subsequently discarded are documented in [fcut_history.md](./fcut_history.md).

## What the curve quantifies

The parameter used for the sweep is the squared lag-1 autocorrelation, `r² = ((2 - DW)/2)²`, where `DW` is the Durbin-Watson statistic of the residuals \[[11](#dw)\], applied to this problem by Navarro-Huerta et al. \[[1](#nh)\]. `DW` compares the point-to-point differences of a series with the series’ overall magnitude, and thus reflects how stable the variation is from one point to the next over a three-point window. A series that changes only slowly relative to the sampling interval has small successive differences, pushing `DW` towards 0 and yielding `r²` close to 1; in contrast, white noise, whose expected squared increment between adjacent points is twice its variance, lies near `DW = 2`, producing `r²` near 0. This statistic is computed at each cutoff along a geometric progression, using the baseline-corrected signal in place of the noise term `e`. In the notation used here, this is `z - b_z`: the log-transformed signal minus the baseline BEADS fitted to it, so the residual is monitored on the logarithmic scale, as in Navarro-Huerta et al. The resulting dependence of this coefficient on the cutoff defines what we call the autocorrelation plot.

On the frequency cutoff autocorrelation plot, `r²` systematically follows the same pattern:

* **At low cutoffs it is close to 1.** The baseline that is removed is either overly rigid or nearly flat, so almost nothing correlated has been subtracted and the residual remains essentially the full chromatogram, drift and peaks together.
* **In the intermediate range it decreases in steps.** The baseline captures the correlated part of the signal one contribution at a time, broad-scale structures first. Each flat segment corresponds to an interval of `fcut` for which BEADS yields a stable baseline.
* **At high cutoffs it reaches its minimum.** The eluite peaks are then increasingly attenuated as well, until the residual approaches white noise and `r²` converges toward 0.

Nonetheless, `r²` by itself cannot indicate whether the structure removed at any given cutoff originates predominantly from the baseline or from the peaks, since absorbing either kind of structure lowers the autocorrelation. For a chromatogram where strong peaks dominate, going beyond the main drop in `r²` starts to erode peak area and must be avoided. In contrast, when the peaks are weak and the baseline is the principal structured component, eliminating that structure is the objective. In such cases, a stable plateau beyond the initial drop may correspond to an appropriate baseline. Thus, the relative contribution of peak-related versus baseline-related structure is an important factor distinguishing these cases, information that the autocorrelation metric alone does not provide.

The sweep is performed on the log-transformed signal via `_log_transform`, which implements the transformation proposed by Navarro-Huerta et al. \[[1](#nh)\], `z = log₁₀(y − min(y) + ε)`. The transform serves only to select the cutoff: no baseline is mapped back, and the selected cutoff is then applied to a BEADS fit on the raw signal `y`. The inverse Navarro-Huerta et al. use is `b_corr,y = 10^(b_z) + min(y) − ε`. The offset `ε` keeps the logarithm’s argument positive and also controls the strength of the compression: larger values of `ε` yield milder preprocessing. This transformation serves two purposes:

* **It compresses the dynamic range.** This was the motivation of Navarro-Huerta et al.: when peak heights span several orders of magnitude, BEADS produces a baseline that ripples beneath the tallest peaks, with the ripples' amplitude increasing with the peak height. Simply clipping the tallest peaks corrects only simple chromatograms and leaves such ripples in complex ones, so they instead compressed the intensity scale, which eliminated the ripples.
* **It defines the scale on which regularization operates.** The parameters `lam_0`, `lam_1`, and `lam_2` penalize the signal, its first derivative, and its second derivative, respectively; larger values impose stronger penalization and thus yield a sparser `c`. All three are delegated to pybaselines \[[8](#pybaselines)\], which, following Ning et al. \[[9](#ning)\], sets `lam_d = alpha / ||z^(d)||_1`. This choice makes the penalty terms invariant to the overall scale, whereas the data-fidelity term is not, so signals with different magnitudes do not each require a separate `alpha`.

## Interpreting the curve

Every portion of the curve referenced explicitly in this document is shown in Figure 1.

![The vocabulary of the autocorrelation curve](./images/method_vocabulary.jpg)

*Figure 1. A single autocorrelation curve, `SYN__erb__single__step__high__01__4615`, annotated to mark each feature used by the method.*

As illustrated in Figure 1, the cutoff parameter governs a continuous range of baseline behaviours, from stiff on the left to flexible on the right. When the cutoff is small, only the slowest, longest-period oscillations are retained, resulting in an excessively stiff baseline, analogous to a beam buckling under compression. As the cutoff grows, the baseline is allowed to bend more, and increasingly higher curvature is admitted.

The **initial plateau** occupies most of this stiff regime. Because a signal of length `n` samples cannot represent oscillations with a period longer than the full signal, any cutoff below `1/n` enforces an unrealistically stiff baseline and therefore leads to a parabolic fit that often swings erratically between nearby values of `fcut`. The limiting frequency at which this behaviour ceases is the **fundamental frequency**, and the initial plateau ends at this point. Here, `n` denotes the number of samples actually included in the sweep, written as `n_used` in the code and determined by the truncation procedure described below.

<details>
<summary><b>How reliable is the curve below the fundamental?</b></summary>

> When the same signal is swept twice with identical code and a fixed pybaselines version, but different numpy and scipy versions, the resulting curves match very closely at high cutoffs yet diverge at low cutoffs. Each library affects a different stage:
>
> * **numpy determines the sweep grid.** `np.geomspace` generates the cutoff values, and its output can differ slightly between numpy versions, so the two sweeps end up evaluating BEADS at cutoffs that differ in their lowest significant bits.
> * **scipy performs the numerical solve.** BEADS relies on banded linear solvers, so changes in these routines can perturb the result by more than what would be expected from simply propagating a single-last-bit change in the cutoff.
>
> The pattern of disagreement resembles a conditioning issue: the curves coincide down to the last bit at high cutoffs and then gradually diverge as the cutoff decreases. The method effectively magnifies a one-ulp perturbation in the input into a visible discrepancy. Navarro-Huerta et al. \[[1](#nh)\] describe this as one of the shortcomings of BEADS that they seek to remedy: at low frequencies, the estimated baseline is excessively sensitive to the cutoff, the optimization becomes unstable, and this instability is intensified by the very wide range of cutoffs that must be explored, often spanning several orders of magnitude for long signals.
>
> As a result, any plateau, step, or inflection observed in this low-cutoff region must exceed that reproducibility threshold before being regarded as a real feature of the data. The sub-fundamental clipping in stage 2 removes this region altogether, and the subsequent instability exclusion, which extends slightly above it, is the portion of the workflow that is most sensitive to library-version changes. That vulnerability persists even with version pinning, as each upgrade effectively resets it.

</details>

Beyond the fundamental frequency, the curve begins to decrease, typically not as a single smooth slope. In this descending region, the curve exhibits several characteristic features. A **cliff** is a sharply dropping segment; a **shelf** is a comparatively flat region between two cliffs; and a curve made up of several cliffs and shelves is referred to as a **staircase**. A shelf is flat only relative to its immediate neighbours: over the full vertical range of the curve, it still shows a noticeable gradient. Consequently, the shelves of a staircase and the plateaus in a two-step curve cannot be identified using one common flatness threshold. **The drop** refers to the portion of the descent that contributes the majority of the total vertical change, wherever it is located along the curve.

A plateau lying at cutoffs beyond the drop is said to be **past the drop**. Stage 2 finds those by level rather than by position: each segment is assigned a mean `r²`, the lowest and the highest of those means set the scale, and a flat segment is discarded when its own mean lies below a fraction `drop_level` of that interval.

**The collapse** is defined as the global minimum of the curve. At this point, the baseline has already captured all accessible correlated structure; for cutoffs beyond the collapse, the tail either turns upward, as illustrated in Figure 1, or stays close to zero.

Two further terms are inherited from the implementation rather than from geometric features of the curve. The **flat set** is the union of all regions that stage 1 classifies as plateaus, and a **surviving region** is any contiguous subset of the flat set that remains after stage 2 removes intervals that cannot contain the desired solution.

## Core principle: changepoint segmentation of the curve

In real or synthetic data, a plateau is never perfectly flat. The plateau that contains the optimal cutoff frequency usually tilts slightly downward over more than one decade in `fcut`. With a sufficiently strong tilt, any fixed pointwise threshold will eventually be crossed, so what is in truth one continuous plateau is split into multiple separate pieces with gaps between them. This is exactly how all earlier methods in [fcut_history.md](./fcut_history.md) failed: they fragmented a single plateau, and all their respective remedies (minimum-length rules, ad hoc merging, edge trimming) were attempts to reconstruct an object that should not have been broken apart in the first place.

The current approach is organized around this observation. The curve is first divided into contiguous segments by **changepoint detection**, the boundaries between segments being the changepoints, and each segment is then classified as a whole. By design, segment boundaries fall only where the slope or the noise level of the curve changes. A steady drift along a plateau stays inside its segments, and neighbouring flat segments form one region, so no fragments need stitching and no repair parameters are needed. A conceptually similar strategy appears in the L-curve literature \[[10](#hansen)\], where choosing the regularization parameter likewise reduces to locating the corner of a curve with this characteristic geometry.

## Preparing the data

Two preprocessing operations are performed before the initial cutoff sweep, and the three subsequent stages assume both are already in place. The helper `_relevant_regions`, called at the beginning of `auto_beads`, performs both operations together. The function assumes the raw signal can be modeled as baseline plus noise plus a sparse collection of peaks of reasonable signal-to-noise. On that assumption it looks for peaks on the raw signal, before any baseline is known. A maximum counts as a peak when it stands out more than noise alone can, and its width is that of a Gaussian fitted around it. For every peak, it defines a window extending to 0.85 of that peak’s FWHM on either side of the maximum, equivalent to `±2σ`, or 95% of the area of a Gaussian. Where windows overlap, the narrower peak keeps the shared samples, so neighbouring regions touch and each keeps its own decimation factor. The windows of the narrowest peak, and of any peak exactly as narrow, are then left out, so the samples they took from a wider neighbour belong to no region. The function returns `scut`, which lies twice the FWHM of the last peak past its maximum, together with the resulting regions and associated decimation factors. When the dip that follows the injection ends later, `scut` moves to the end of the dip.

The first output decides how much of the signal is swept, the second decides how freely the baseline may bend within it, and each reappears later in the chain: `scut` fixes `n_used` and therefore the fundamental that stage 2 clips below, while the regions move the collapse that stage 3 anchors against.

<details>
<summary><b>Preliminary identification of peaks in the raw signal</b></summary>

> Within `_relevant_regions`, the peaks come from `locate_peaks` in `weaselytics/regions.py`, which follows the noise calibration of Dombi et al. \[[13](#dombi)\]. The signal is cut into windows, a straight line is removed from each, and the spread left in a window measures its noise. The noise of the signal is the lower quartile of these spreads, and a window is quiet when its own spread stays within a small multiple of it. Dombi et al. measure the noise after the baseline is removed. Here the baseline is still there, so its curvature inside a window counts as noise.
>
> What noise alone can do is then measured on the signal itself. Copies as long as the signal are built from blocks of what is left in the quiet windows, drawn at random, and the largest prominence of each copy is recorded. A maximum of the raw signal is kept when its prominence passes a high quantile of these values. The draws use a fixed seed, so a signal always gets the same peaks. A maximum inside a quiet window that is wider than the window is a bump of the baseline and is dropped.
>
> Each maximum is then fitted with a Gaussian on a straight line. The window of the fit stops at the neighbouring maxima, at the nearest quiet window and at the lowest sample on each side. A smoothed copy of the signal, an l1 trend filter \[[14](#kim)\], is used to follow the flanks, and later to find the dip. The fit is repeated on the window of the new width until the width settles. It is trusted when it explains the peak well once the share of the noise is taken out, and when its width is neither below the smallest allowed nor wider than the window. A maximum in a quiet window whose fit is not trusted is dropped at once. The others get a second chance.
>
> The injection can leave a dip at the foot of the first peak. It is looked for at the first maximum with a trusted fit, against a parabola through the quiet windows on each side. When a dip is found, the bumps it makes, which do not rise above that parabola, are dropped. The maxima whose window reached into the dip, or whose neighbour was dropped, are fitted again, and a good first fit is kept when the second one is bad. Last, the fits still not trusted are dropped one at a time, the smallest prominence first, and a neighbour whose own fit is not trusted either is fitted again with the samples they release. Noise that passes the limit seldom looks like a Gaussian, and the maxima that noise puts on a tall peak go before its top. Then the signal on each side of every peak is looked at, over one window past its region, with the samples near the other peaks left out. When it reaches the top of the curve fitted to the peak on both sides, the peak does not stand out of the signal around it, and it is dropped. This removes the bumps of noise where the noise is louder than in the quiet windows, and the bumps inside the dip.
>
> The search fails on low peaks, which can stay under the limit, and on a peak on the flank of a taller one, whose prominence is small. On a short signal, or where the noise grows along the signal, the limit is too low and bumps of noise pass it. The last test drops those whose sides reach their top, but keeps a bump whose sides stay just under it. It also drops a low peak beside a peak that was not found, when the flank of that peak reaches its top. A peak far from a Gaussian, such as a strongly tailing one, is dropped however tall it is, and two peaks under one bell get one width. A bump of noise with a trusted fit before the injection hides the dip. A hump of the baseline narrower than a window, or outside the quiet windows, can still be taken for a peak. The noise is wrong when peaks fill most of the windows, and small peaks inside the quiet windows raise the limit. Noise made of a few large steps leaves windows with no spread at all, and any bump then passes. Noise that grows with the signal can leave two trusted maxima on one wide peak, which then counts twice. A real peak inside the dip, or a narrow one beside it that the smoothing lowers, is dropped, and a dip with no quiet window before it is missed.

</details>

### Truncating the signal at `scut`

The sweep is not carried out over the full signal. Consider a chromatogram where the sample components elute in the first tenth of the run and the rest of the signal is flat: this terminal plateau contributes only noise to the statistic and, if included, dilutes the informative portion. The autocorrelation then becomes harder to interpret, more computationally expensive, and its targeted features are shifted. Consequently, the signal is truncated. The cut falls twice the FWHM of the last peak past its maximum, but never inside the dip that follows the injection, where the signal would end on the slope of the dip. Currently, truncation is applied only to the right-hand side, but extension to the left-hand side should also be considered following further investigation.

![The effect of truncating the raw signal at scut](./images/method_scut.jpg)

*Figure 2. The same signal processed twice, once with the signal truncated and once with the full signal. Left: the raw signal with the cutoff marked and the discarded portion shaded. Right: the corresponding autocorrelation curves. (a) a synthetic signal holding only the t0 disturbance, (b) a synthetic signal with four peaks.*

### Shaping the fit with the regions

The 0.85 factor is dictated by the peak profile. A region must encompass the peak it is assigned to, and for a Gaussian peak, roughly 95% of the area lies within `±2σ` of the maximum, so the region should extend over a total width of `4σ`. Since the full width at half maximum (FWHM) of a Gaussian is `2.355σ`, this `4σ` corresponds to `1.70` FWHM, and half of that, `0.85` FWHM, falls on each side.

In the pybaselines implementation \[[8](#pybaselines)\], these regions and their associated decimation factors are passed to `custom_bc` \[[7](#liland)\]. Peaks at longer retention times become broader, and a very broad peak behaves like a low-frequency component. Beyond a certain point, a single global cutoff can no longer adequately describe the entire chromatogram, as a cutoff that is flexible enough to capture baseline drift will also tend to track these broad peaks and subtract part of their area. `custom_bc` mitigates this by discarding data points within each region in proportion to that peak’s width, fitting the baseline to the resulting decimated series, and then interpolating back to the original resolution. A region that is more heavily decimated contributes fewer points to the baseline fit, so the same nominal cutoff will bend less within that section. Under isocratic conditions the plate number is approximately constant, so band width grows with retention time, and the decimation factor correspondingly increases along the chromatogram.

In `auto_beads`, `custom_beads`, which passes `beads` through `custom_bc`, is the default and is used for all production analyses. The two fitting schemes generally coincide across the plateau segments and diverge only near the collapse. At that point, `custom_beads` shifts the collapse to a higher cutoff because the stiffer baseline beneath the peaks delays the onset of peak erosion. Since the selection is tied to the final plateau before the collapse, this shift is the only step where the chosen fitting strategy alters the final outcome.

Often the two even give exactly the same baseline. The decimation factor is defined as `ceil(ceil(0.85 × this peak's width) / the narrowest peak's width)`, which stays at 1 (no points removed) as long as `ceil(0.85 × this peak's width)` does not exceed the narrowest peak's width. Because of the rounding, a narrow peak only slightly wider than the narrowest is already decimated. For a chromatogram in which all peaks have the same width, both strategies yield an exactly identical baseline; discrepancies emerge only as the variability in peak widths increases. The narrowest peak is the unit of every decimation factor and gets no region of its own. A peak whose region would start within the first 20 samples is dropped before the narrowest is chosen. Such a peak can be the bump some detectors give at the start of a signal, or a hump of the baseline. If it is narrower than the real peaks, it becomes the unit and sets the decimation of every one of them. Twenty samples is the shortest window the noise is measured on, so a peak that close to the start has less than any window on its left.

## The three stages

Once the signal has been prepared and the scan across the curve completed, selection unfolds as a pipeline of three stages, each successively shrinking the candidate set it passes on. The first stage inspects the entire curve and outputs every interval whose flatness is sufficient to count as a plateau. The second stage eliminates the regions that prior knowledge rules out. The third stage then chooses a single cutoff from what remains. Figure 3 illustrates all three stages applied to the curve shown in Figure 1.

![The three stages on one curve](./images/method_three_stages.jpg)

*Figure 3. The three-stage chain on the curve from Figure 1. Top: all segments that stage 1 labels as flat. Middle: the subset that remains after stage 2 exclusions. Bottom: the final point selected by stage 3.*

### Stage 1: detect

Stage 1 reads the whole curve and returns every stretch flat enough to be a plateau. It gets there in three steps: cut the curve into segments, describe each segment in units that do not depend on the sweep, then decide which of them count as flat. A fourth path, the fallback channel, runs alongside for the curves that have no flat segment at all.

#### Step 1.1: cut the curve into segments

The curve is first cut into consecutive linear segments, each with its own slope and noise level. The boundaries are its **changepoints**, and locating them is a changepoint-detection problem: among all possible partitions, the chosen one minimizes the total of the individual segment costs plus a fixed penalty charged for every changepoint added. This is implemented in `pelt_linear`.

The minimum is found exactly, over every possible partition, not by splitting greedily. `pelt_linear` uses the optimal-partitioning recursion of Jackson et al. \[[2](#jackson)\]: the best partition of the curve up to point `j` is the best partition up to some earlier point `i`, plus the cost of the single segment from `i` to `j`, plus the penalty for having added a segment. Sweeping `j` from left to right and taking the cheapest `i` at each step builds the optimum in `O(N²)` from cumulative sums, and reading the chosen `i` values backwards from the end recovers the boundaries. The PELT pruning of Killick et al. \[[5](#killick)\] would cut this to an expected `O(N)`, and the `ruptures` package \[[6](#truong)\] provides equivalent algorithms, but a pure-NumPy implementation avoids the dependency and is fast enough at the typical `N = 1000`.

The cost of one segment is the Gaussian log-likelihood `m log(SSE/m)`, where `SSE` is the sum of squared residuals about the least-squares line through the segment and `m` its length. Fitting a line means a change of slope creates a boundary; fitting the variance separately on each segment means a change of noise level creates one too, **even where the mean does not move at all**. That second half is what lets a quiet plateau be separated from a stretch of BEADS instabilities sitting at the same height. The per-segment penalty follows Killick et al. \[[5](#killick)\] §2 in the tradition of Schwarz \[[4](#schwarz)\]: `beta = p log n`, with `p` the number of parameters a changepoint adds. Fitting a slope, an intercept and the segment's own variance makes `p = 3`, so the default is `3 ln N`. Yao \[[3](#yao)\] treats the piecewise-constant case with a variance common to every segment and gives factor 1.

![The partition and the residual noise it leaves](./images/stage1_segments.jpg)

*Figure 4. Top: the segments of the curve from Figure 1, alternately shaded, with the straight line fitted on each. Bottom: the residual noise of each segment. Across the initial plateau the fitted slope stays at zero while the residual noise climbs by three orders of magnitude, and that is what puts the boundaries there.*

#### Step 1.2: describe each segment

Once the curve has been segmented, each segment must be encoded in a way that is invariant under changes of the sweep. The function `segment_features` assigns to each segment its mean, a fitted slope, and its residual noise, and then rescales the latter two with respect to the overall geometry of the curve.

The slope scale is the total drop of the curve divided by the number of grid points in one decade of cutoff, so `rel_slope = |slope| / (drop / points_per_decade)` is the segment's slope expressed in units of "the whole drop spread over one decade". A segment with `rel_slope = 1` descends as steeply as the entire curve would if its whole fall were compressed into a single decade. The noise scale is simply the drop, so `rel_noise = resid_std / drop` is the residual scatter as a fraction of the total fall. Both quantities are therefore independent of grid spacing, signal length, and the physical units of the statistic.

#### Step 1.3: decide which segments are flat

A segment is ultimately labelled as flat only if it is both sufficiently low-noise and sufficiently horizontal. The function `classify_segments` imposes the constraint `rel_noise < 0.006` together with one of two slope conditions: a *tight* requirement, `rel_slope < 0.2`, or a *loose* requirement, `rel_slope < 0.6`, the latter applying only when there is at least one cliff (`rel_slope > 1.0`) on each side.

Drawn as a region of the plane, the rule is a box: everything quieter than `rel_noise_max` and flatter than the tight threshold is admitted, with the loose tier reaching a little further to the right when cliffs bracket the segment.

![Every segment against the flatness rule](./images/stage1_features.jpg)

*Figure 5. The segments of the same curve placed in (`rel_slope`, `rel_noise`), with the three slope thresholds and the noise threshold drawn on top. Segments flatter than the left edge of the axis (`rel_slope` below 1e-5) are parked on that edge.*

The loose criterion is motivated by staircases in which the total drop is partitioned across several cliffs, causing each intermediate shelf to tilt at a substantial fraction of the global slope scale and rendering any strictly tight cutoff overly conservative. On the curve of Figure 1, the shelf passes the tight criterion on its own. This secondary tier can only expand the set of segments deemed flat, never reduce it.

#### The fallback channel

A second detection pathway operates in parallel with the first, targeting curves that never exhibit a fully flat segment. Here, `dip_curve` denotes the rolling standard deviation of the autocorrelation, subsequently Gaussian-smoothed and normalized by its maximum, and `detect_dips` identifies its local minima. These minima flag relative flattenings that do not rise to the level of global flatness over the entire curve.

The construction runs in two steps. The rolling standard deviation over a three-point window turns the curve into a measure of local roughness: it is near zero along a plateau and large across a cliff. Gaussian smoothing then removes the point-to-point jitter of that measure, and dividing by its own maximum puts it on a fixed scale so that the prominence and level filters can be stated as fractions. `find_peaks` is then run on the *negative* of the result, so that its peaks are the valleys of the roughness, each one a stretch of curve quieter than its surroundings. A valley is kept when it is prominent enough against the largest cliff and when it sits inside a band of the total drop, and its extent is measured at half prominence.

![The fallback channel, step by step](./images/stage1_fallback.jpg)

*Figure 6. The curve, its raw rolling standard deviation, and the smoothed and normalized `dip_curve` that `detect_dips` actually reads. The marker sits at each accepted valley and the shaded span is the basin measured around it.*

They function purely as a fallback: `trim_plateaus` first subjects the flat-segment channel to the same exclusion logic on its own, and incorporates dips only when that process yields no candidates at all. If flat segments and dips were combined without condition, the dips would also be triggered on the post-collapse descent, where a local easing of the slope appears as a minimum but remains an order of magnitude steeper than any genuine plateau.

### Stage 2: trim

A region cannot contain the solution when prior knowledge already rules it out, regardless of how flat it appears: it may replicate a satisfactory fit that is already present elsewhere, it may fall inside a zone where a cutoff would remove peak area, or it may be located where the fit is not constrained by the data. `trim_plateaus` enforces one exclusion criterion for each of these cases. The core processing occurs in `_trim_masks`, which returns the final combined mask and an additional mask for each exclusion type, enabling the diagnostic plot to indicate which exclusion removed which points.

![The stage 2 exclusions, one at a time](./images/stage2_exclusions.jpg)

*Figure 7. What stage 2 receives and what each exclusion takes away, on the curve of Figure 1. The three exclusions are shown separately because they overlap: a grid point can be eligible for more than one, and `_trim_masks` attributes it to the first that claims it.*

The **sub-fundamental clip** is always applied. Every cutoff below the fundamental requests a baseline slower than the signal can represent, so the whole of the initial plateau returns an overly rigid one and contains no admissible candidate. Grid points below `c1 / n_used` are removed, with `c1 = 1.0`, the fundamental itself.

The **past-drop exclusion** is always applied. It was introduced to keep a cutoff past the drop from being chosen, on the grounds that it would erode most of the peak area, and it discards the flat segments whose mean sits below `drop_level` of the range spanned by the segment means. Two things about it are unsettled. Peak area is already being absorbed along the descent, so by the drop level most of it is gone and the exclusion removes a region where the loss has largely happened rather than preventing it, and against known baselines it sometimes removes the flat region holding the optimal cutoff.

The exclusion only narrows the choice among survivors: if applying it would empty the surviving set, `_trim_masks` falls back on the set without it, since no cutoff whatsoever is a worse answer than a poor one. The threshold also only discriminates where the signals straddle it, and a population sitting entirely above it has the exclusion applied to everything, which means such a population cannot validate the threshold either.

The **stiff-side instability exclusion** applies when a sensitivity curve is supplied, and it reaches the part of the stiff end that the clip cannot. `_sensitivity_curve` records the rms change of the fitted baseline between adjacent cutoffs, relative to the signal range, per decade. This curve is the quasi-optimality functional of Bauer and Kindermann \[[12](#bauer)\]: their discrete criterion minimizes the change between adjacent solutions, and their continuous form the change per unit log-parameter, which is what dividing by the grid's log spacing produces. It is used here only to locate instability. Where the fit is undetermined the baseline swings between neighbouring cutoffs, so `sensitivity_dispersion` takes the interquartile range within a sliding window of 0.2 decades, dispersion being what separates genuine flailing from a baseline that moves steadily but predictably, which is what happens as the collapse is approached. `instability_boundary` then asks whether the signal’s fundamental falls inside a flailing region and, if it does, returns the cutoff up to which the fit remains undetermined.

Its two thresholds, `trigger = 0.10` and `settled = 0.05`, are **not grounded, and are frozen pending further investigation**. They are amplitudes of a dimensionless curve, so they read as statements about tolerable baseline movement, and no reference fixes where that tolerance lies. `settled` is the sensitive one, since it decides how far the exclusion reaches, whereas `trigger` only changes how many signals are affected at all.

`trim_candidates` is called with `bridge=False` throughout the production path. Bridging absorbs a non-cliff connector lying between two candidate regions, which on a gentle descent merges a plateau and a lower shelf into one region, and the sampling then lands on the descent between them rather than on either one.

### Stage 3: select

`select_center` takes the **last** surviving region and returns its geometric centre, the midpoint in `log(fcut)`, snapped to a grid point so the reported `r²` can be read off the swept curve instead of costing another fit. Taking the last region follows Navarro-Huerta et al. \[[1](#nh)\], who observed across a collection of chromatograms that the optimum lay close to the centre of the last step, around its final inflection point. What the last region is depends on what stage 2 left: with the past-drop exclusion applied it is the most flexible baseline whose segment mean still sits above the drop level, and without it, it can be a region past the drop.

The 0.5 is a placeholder. Navarro-Huerta et al. recommend biasing the choice lower, to a point between the beginning and the centre of the region, deliberately taking some flexibility out of the baseline. Where exactly it sits is a validation target and not a rule, since substituting one fixed fraction for another would leave it just as arbitrary. The replacement has to come from a property of the signal or of the curve.

![The last surviving region and the point taken from it](./images/stage3_select.jpg)

*Figure 8. Stage 3 on the curve of Figure 1: the surviving regions, the last of them picked out, and the midpoint taken within it. The choice of the region is the part that follows the literature; the position within it is the placeholder.*

If stage 2 leaves nothing at all, `select_center` returns `None` and `_fcutoff` raises. Nothing substitutes a cutoff, because a wrong `fcut` silently biases every area derived from it.

## Parameters

Every constant the chain depends on, grouped by the stage that uses it and in the order the chain runs. The **Basis** column carries one of five verdicts:

- **Derived** follows from the geometry or from a definition; the derivation is given.
- **Cited** an author, year and section fixes it.
- **Convention** a natural unit or a stated design choice, with no paper behind it.
- **Inherited** the value is the library's own default, scipy's or pybaselines', passed through untouched. A library default is the author's compromise across every use case, so it is a provenance and not a justification.
- **Frozen** nothing fixes the value. The question is parked until further investigation, and the row names what was tried and what would settle it.

Two things the grouping makes visible. The constants under **Preparing the data** never appear in the selection, yet they change its answer: they move `scut` and `n_used`, hence the signal's fundamental and the sub-fundamental clip that depends on it. And **preparing the data carries the most exposure**, with six frozen rows against four in stage 2.

### Preparing the data

These decide which maxima count as peaks, where the signal is truncated, and how hard the log transform compresses.

| Parameter | Default | Where | What it does | Basis |
|---|---|---|---|---|
| `_N_WINDOWS` | 25 | `_quiet_windows` | Number of windows the signal is cut into to measure the noise | **Convention.** Dombi et al. \[[13](#dombi)\] §3.5.4 use windows of 201 points, at most n/20, so that a short signal keeps at least eight. A fixed number of windows keeps the share of the signal per window the same at any sampling rate. |
| `_MIN_WINDOW` | 20 | `_quiet_windows`, `_relevant_regions` | Shortest window, in samples. A peak whose region would start before it is dropped before the regions are made. | **Convention.** The window of `noise_level`, so that a line and a spread can still be measured on a short signal. A peak closer to the start than one such window has less than any window on its left. |
| quantile | 0.25 | `_quiet_windows` | The noise is this quantile of the spreads of the windows | **Cited.** Dombi et al. \[[13](#dombi)\] §3.5.4, robust as long as about a quarter of the windows are free of peaks. |
| `_QUIET_SPREAD` | 1.5 | `_quiet_windows` | A window is quiet when its spread is at most this many times the noise | **Cited.** Dombi et al. \[[13](#dombi)\] §3.5.4. Dombi et al. use it only to choose the windows of the noise pool. Here the same quiet windows also cut the fit windows, carry the parabolas of the dip, and drop the maxima too wide or badly fitted inside them. |
| block length | 3 × the first lag where the autocorrelation falls below 1/e, at least 3 | `_block_length` | Length of the blocks the noise copies are built from | **Cited** for the rule, Dombi et al. \[[13](#dombi)\] §3.5.4. The floor of 3 is a **Convention**. |
| `_N_SURROGATES` | 25 | `_noise_limit` | Number of noise copies | **Cited.** Dombi et al. \[[13](#dombi)\] §3.5.4. |
| `_FWER` | 0.05 | `_noise_limit` | Chance that noise alone passes the limit anywhere in the signal. The limit is the `1 - _FWER` quantile of the largest prominence in each copy | **Cited.** Dombi et al. \[[13](#dombi)\] §2.3 Eq. (6) and §3.5.4. They also ask for a signal-to-noise ratio of 20 above the baseline, which cannot be measured before the baseline is known, so it is left out. |
| seed | 0 | `_noise_limit` | Seed of the random draws | **Convention.** Any fixed seed gives a signal the same peaks every time. |
| `window` | 20 | `noise_level` | Samples of the rolling mean and of the windows that measure the noise used to scale the l1 trend filter | **Frozen.** No source, and no other value tried. |
| runs | `_MIN_WIDTH` samples beyond 3 × the rms | `noise_level`, called by `locate_peaks` | A run of the difference this long belongs to a peak, and its windows are left out of that noise | **Frozen.** Same. |
| solver settings | `tol` 1e-3, `max_iter` 200, `eps` 1e-3 × noise; `max_iter` 100 | `l1_trend_filter`; `noise_level` | Stopping rules of the two iterations | **Convention.** Numerical settings. |
| `_TREND_LAM_NOISE` | 6 | `locate_peaks` | Strength of the l1 trend filter \[[14](#kim)\], in units of that noise | **Frozen.** The smoothed copy follows the flanks of a peak, finds the dip and its end, and decides which maxima beside the dip stay. The maxima, their prominence and the fits use the raw signal. |
| `rel_height` | 0.5 | `locate_peaks` | Height of the width that decides whether a maximum in a quiet window is wider than the window, and the width the fit starts from | **Convention.** Half the prominence, also scipy's default. On a peak whose base sits above the baseline, it is not half the height. |
| `_FIT_REACH` | 3 | `_fit_window` | Half-width, in standard deviations, of the window a peak is fitted on, before the cuts | **Convention.** A Gaussian holds 99.7% of its area within three standard deviations. |
| centre bound | 1 | `_fit_width` | The fitted centre stays within this many standard deviations of the top | **Convention.** |
| `_FIT_TOL`, `_FIT_ROUNDS` | 0.01, 20 | `_fit_width` | The fit is repeated until the width changes by less than this share, at most this many times | **Convention.** Numerical settings. |
| `_FIT_EVALS` | 50 | `_fit_width` | Largest number of evaluations in one fit | **Convention.** More only slows down the fits that do not converge. |
| fit window | at least 6 samples | `_fit_width` | A shorter window is not fitted, and its maximum is not trusted | **Convention.** A Gaussian on a line has five parameters. |
| sigma limits | 0.5 sample to 10 × N, start at least 1 sample | `_fit_width` | Limits of the fitted standard deviation, and the smallest one the fit starts from | **Convention.** Numerical settings. |
| `_MIN_WIDTH` | 3 | `_fit_width`, `noise_level` | Smallest FWHM, in samples, of a trusted fit, and the shortest run that `noise_level` counts as a peak | **Frozen.** No source. Through `noise_level`, it also sets the strength of the l1 trend filter. |
| `_MIN_R2` | 0.95 | `_fit_width` | Smallest corrected R² of a trusted fit | **Convention.** The R² is corrected for the share of the noise, so that a low peak is not judged on its noise alone. |
| `_R2_REACH` | 2 | `_fit_width` | Half-width, in standard deviations, of the part of the peak the R² is measured on | **Convention.** |
| `_DIP_LIMIT` | 1.96 | `_find_dip`, `_beside_dip` | Depth below the local baseline, in units of the noise, that makes a dip, and height above it that keeps a peak beside the dip | **Derived** from a two-sided level for Gaussian noise at one sample. The level itself, 5%, is a **Convention**. |
| local baseline | parabola | `_local_baseline` | Curve through the nearest quiet window on each side of a foot or a top | **Convention.** |
| `_FWHM_TO_HALF_PEAK` | 0.85 | `_split_regions`, `_relevant_regions`, `_stands_out` | Half-width of a peak's region, in FWHM. The sides `_stands_out` compares a peak with start at this distance from its top, and the samples near other peaks are left out in units of it. | **Derived.** A Gaussian holds about 95% of its area within ±2σ, which is 1.70 FWHM, so 0.85 FWHM falls on each side. See "Shaping the fit with the regions". |
| `_NEIGHBOUR_BARS` | 2 | `_stands_out` | Samples within this many bars of another peak are left out of the sides a peak is compared with | **Convention.** Two bars are 4 standard deviations, where a Gaussian is under 0.1% of its height. |
| cut past the last peak | 2 FWHM | `_relevant_regions` | Distance from the maximum of the last peak to `scut`, in FWHM of that peak | **Frozen.** No source. |
| `epsilon` | 1 | `_log_transform` | Offset in `log10(s - min(s) + epsilon)`, Navarro-Huerta et al. \[[1](#nh)\] Eq. (8) | **Frozen.** §3.3.2 gives two reasons: it suits the magnitude of their own signals, and it sends the signal's minimum to zero since `log10(1) = 0`. The value is stated rather than measured, and the paper applies it unchanged across signals of very different magnitude. The local gain is `1/((u + epsilon) ln 10)`, so a signal of span `S` is compressed by `(S + epsilon)/epsilon`: the compression falls with the span, and a fixed offset treats a short signal more gently than a tall one. |
| `parabola_len` | 3 | `_beads` | Length of the endpoint parabola fit | **Inherited.** `pybaselines.Baseline.beads` ships `parabola_len=3` and the package passes it straight down, so the value is the library's and tracking it is the whole of the decision. |

### The sweep

The grid on which the autocorrelation curve is computed, and the BEADS settings held fixed while the cutoff is swept.

| Parameter | Default | Where | What it does | Basis |
|---|---|---|---|---|
| grid upper | 0.5 | `_fcutoff` | Highest cutoff swept | **Derived.** The Nyquist limit; pybaselines \[[8](#pybaselines)\] raises outside `0 < freq_cutoff < 0.5`. |
| grid lower | `1e-5` | `_fcutoff` | Lowest cutoff swept | **Convention.** Low enough that the swept range always contains the whole life cycle of the curve, from the initial plateau to the collapse. It is not `1/n_used`, because the initial plateau has to be visible *as* a plateau, which needs room below the fundamental. |
| `num` | 1000 | `_fcutoff` | Points on the geometric grid | **Convention.** Fine enough to sample the interval without making the sweep more expensive than it needs to be. |
| `alpha` | 1.0 | `auto_beads` | Scales all three sparsity penalties through `lam_d = alpha / \|\|z^(d)\|\|_1` | **Cited for the form, Inherited for the value.** The form is Ning et al. \[[9](#ning)\] §5.1; the 1.0 is pybaselines' \[[8](#pybaselines)\] own default, untouched. Ning set their constant from the noise variance and tuned it by hand, which is not what happens here, and the cutoff is the parameter to settle first. |
| `asymmetry` | 1.0 | `_beads`, `_custom_beads`, `auto_beads` | Relative price of a negative excursion against a positive one in the BEADS cost | **Convention**, and the one deliberate departure from the library: pybaselines \[[8](#pybaselines)\] ships 6.0, which prices a downward excursion six times a positive one and so flattens genuine negative peaks. These signals carry one by construction, the negative lobe of the t0 disturbance, so the two directions are priced alike. |

### Stage 1.1: cut the curve into segments

| Parameter | Default | Where | What it does | Basis |
|---|---|---|---|---|
| `penalty` | `3 ln N` | `pelt_linear` | Price of one changepoint; larger gives fewer, coarser segments | **Cited.** Killick et al. \[[5](#killick)\] §2 give `beta = p log n` with `p` the parameters a changepoint adds. `_linear_costs` fits a slope, an intercept and the segment's own variance, so `p = 3`. The selected cutoff is insensitive to the penalty across `3` to `40 ln N` while the segment count falls several-fold, so the citation sets the value and the measurement only shows that nothing downstream is riding on it. |
| `min_size` | 15 | `pelt_linear` | Minimal segment length, in grid points | **Convention.** A floor of fifteen points on the 1000-point grid. |

### Stage 1.3: decide which segments are flat

| Parameter | Default | Where | What it does | Basis |
|---|---|---|---|---|
| `rel_slope_max` | 0.2 | `classify_segments` | Tight flatness threshold on the relative slope | **Frozen.** Decides almost every classification on its own. The `rel_slope` distribution runs smooth through this value: there is no gap and no shoulder to cut at, so the threshold divides one continuous population. |
| `rel_slope_loose` | 0.6 | `classify_segments` | Loose slope threshold, for cliff-bracketed shelves | **Frozen.** Same distribution, same absence of a gap. It admits only segments the tight tier rejects, and may not fire at all on the staircase morphologies it was introduced for. |
| `cliff_min` | 1.0 | `classify_segments` | Minimum relative slope of a bracketing cliff | **Convention.** One unit of `rel_slope` is the whole drop across one decade, so this names the unit rather than choosing a level. |
| `rel_noise_max` | 0.006 | `classify_segments` | Flatness threshold on the relative residual noise | **Frozen.** It does a little work of its own, rejecting a small number of segments the slope test had accepted; nothing fixes where it sits. |

### Stage 1: the fallback channel

| Parameter | Default | Where | What it does | Basis |
|---|---|---|---|---|
| `window` | 3 | `dip_curve`, `detect_dips` | Window of the rolling standard deviation | **Convention.** The smallest centred window on which a standard deviation is defined. |
| `sigma` | 8.0 | `dip_curve`, `detect_dips` | Gaussian smoothing of the rolling standard deviation, in grid points | **Frozen.** Set by visual validation. On a log-uniform grid it is a fixed fraction of a decade, which is why it carries no unit, but no source fixes the fraction. |
| `min_prominence` | 0.03 | `detect_dips` | Minimum prominence of a basin, as a fraction of the largest cliff | **Frozen.** Same. |
| `level_min`, `level_max` | 0.08, 0.92 | `detect_dips` | Level band, as a fraction of the total drop, that a basin's floor must fall in | **Frozen.** Same. |
| `rel_height` | 0.5 | `detect_dips` | Height at which a basin's width is measured | **Inherited.** `scipy.signal.peak_widths` defaults to `rel_height=0.5` and the value is passed straight into it. |

The four frozen constants here answer few signals, and decide the cutoff alone on those they do answer, so their exposure is small and their leverage is total.

### Stage 2: trim

| Parameter | Default | Where | What it does | Basis |
|---|---|---|---|---|
| `c1` | 1.0 | `trim_candidates` | Sub-fundamental clip: everything below `c1 / n_used` is removed | **Derived.** `1/n_used` is the fundamental: no slower oscillation is representable on the signal, so every cutoff below it asks for a baseline the data cannot constrain and returns an overly rigid one. |
| `bridge` | False | `trim_candidates` | Absorb non-cliff connectors between candidate regions | **Convention.** Off, because bridging merges a plateau with a lower shelf and the selection then lands on the descent between them. Both production call sites pass `False`. |
| the rebound clip | no constant | `trim_candidates`, via `collapse_floor` | Removes everything at or past the lowest-mean segment | **Derived**, and it takes no value at all, which is the point: the lowest-mean segment is found on the curve rather than set. Beyond the collapse floor the curve rises again, and a cutoff there is wrong by construction. The lowest-mean segment need not be the one holding the r2 minimum, and where it is not, the clip starts below the minimum and can remove admissible candidates. |
| `drop_level` | 0.1 | `trim_plateaus`, `trim_candidates` | Level, on the range spanned by the segment means, below which a plateau counts as past the drop | **Frozen, and temporary**, see GitHub issue #14. Lowered from 0.5, which removed the plateau holding the best cutoff on some signals; 0.1 was set by inspecting the synthetic benchmark and the real signals it moves. Navarro-Huerta et al. \[[1](#nh)\] state no level at all: their §3.4 rule is ordinal, naming the last horizontal region rather than a height. A rule that finds the collapse from the shape of the curve would settle it. |
| `trigger` | 0.10 | `instability_boundary` | Dispersion at the fundamental above which the fit counts as flailing there | **Frozen.** An amplitude of a dimensionless curve, so it reads as a tolerance on baseline movement, but no source fixes where that tolerance lies. It decides how many signals the exclusion touches. |
| `settled` | 0.05 | `instability_boundary` | Dispersion below which the oscillations count as small enough | **Frozen.** It decides how far the exclusion reaches. No single value serves every signal: on one signal with a known baseline the trim is needed, on another it removes the true optimum. The fix has to be structural rather than a better number. |
| `win_dec` | 0.2 | `sensitivity_dispersion` | Width of the dispersion window, in decades | **Frozen.** The choice of an interquartile range over a window is argued; the width is not. |

### Stage 3: select

| Parameter | Default | Where | What it does | Basis |
|---|---|---|---|---|
| the midpoint | 0.5 | `select_center` | Position taken within the surviving region | **Frozen, and a placeholder by decision.** It is a literal in the function rather than an argument, so it cannot be changed without editing the code. Navarro-Huerta et al. \[[1](#nh)\] §3.4 advise "a point between the beginning and the centre of the last horizontal region", which puts 0.5 at the top of their range rather than in the middle of it. It stays a placeholder until stages 1 and 2 are secure, since there is no point tuning a position inside a region whose boundaries still move. |

## The diagnostic figure

`plot.r2_plots` draws the whole chain on one page, so that a selection can be judged against the quantities that produced it rather than against the number alone.

![The production diagnostic](./images/method_diagnostic.jpg)

*Figure 9. The diagnostic as `auto_beads` writes it, on the signal of Figures 1 and 3. Top, the autocorrelation with the region overlays and the selected cutoff. Middle, the sensitivity curve with the signal’s fundamental marked. Bottom, `dip_curve`.*

The three panels share the cutoff axis. The top panel carries the autocorrelation together with the overlays: the full flat set from `classify_segments`, the proto-plateau basins, the regions cut by the sub-fundamental clip, the further cut made by the past-drop exclusion as a cross-hatch, and the cut made by the instability exclusion in the colour of the sensitivity curve, so that it can be read directly against the panel that produced it. The middle panel is the sensitivity curve on a linear y-axis, with the fundamental marked. The bottom panel is `dip_curve`, the array `detect_dips` actually reads, so the basins above line up with the minima below.

## References

<a name="nh"></a>
1. Navarro-Huerta, J.A., et al. Assisted baseline subtraction in complex chromatograms using the BEADS algorithm. Journal of Chromatography A, 2017, 1507, 1-10. https://doi.org/10.1016/j.chroma.2017.05.057
<a name="jackson"></a>
2. Jackson, B.; Scargle, J.D.; et al. An algorithm for optimal partitioning of data on an interval. IEEE Signal Processing Letters, 2005, 12(2), 105-108. https://doi.org/10.1109/LSP.2001.838216
<a name="yao"></a>
3. Yao, Y.-C. Estimating the number of change-points via Schwarz' criterion. Statistics & Probability Letters, 1988, 6(3), 181-189. https://doi.org/10.1016/0167-7152(88)90118-6
<a name="schwarz"></a>
4. Schwarz, G. Estimating the dimension of a model. The Annals of Statistics, 1978, 6(2), 461-464. https://doi.org/10.1214/aos/1176344136
<a name="killick"></a>
5. Killick, R.; Fearnhead, P.; Eckley, I.A. Optimal detection of changepoints with a linear computational cost. Journal of the American Statistical Association, 2012, 107(500), 1590-1598. https://doi.org/10.1080/01621459.2012.737745
<a name="truong"></a>
6. Truong, C.; Oudre, L.; Vayatis, N. Selective review of offline change point detection methods. Signal Processing, 2020, 167, 107299. https://doi.org/10.1016/j.sigpro.2019.107299
<a name="liland"></a>
7. Liland, K.H.; Rukke, E.-O.; Olsen, E.F.; Isaksson, T. Customized baseline correction. Chemometrics and Intelligent Laboratory Systems, 2011, 109(1), 51-56. https://doi.org/10.1016/j.chemolab.2011.07.005
<a name="pybaselines"></a>
8. Erb, D. pybaselines: A Python library of algorithms for the baseline correction of experimental data. https://doi.org/10.5281/zenodo.5608581
<a name="ning"></a>
9. Ning, X.; Selesnick, I.W.; Duval, L. Chromatogram baseline estimation and denoising using sparsity (BEADS). Chemometrics and Intelligent Laboratory Systems, 2014, 139, 156-167. https://doi.org/10.1016/j.chemolab.2014.09.014
<a name="hansen"></a>
10. Hansen, P.C.; O'Leary, D.P. The use of the L-curve in the regularization of discrete ill-posed problems. SIAM Journal on Scientific Computing, 1993, 14(6), 1487-1503. https://doi.org/10.1137/0914086
<a name="dw"></a>
11. Durbin, J.; Watson, G.S. Testing for serial correlation in least squares regression. I. Biometrika, 1950, 37(3/4), 409-428. https://doi.org/10.1093/biomet/37.3-4.409
<a name="bauer"></a>
12. Bauer, F.; Kindermann, S. The quasi-optimality criterion for classical inverse problems. Inverse Problems, 2008, 24(3), 035002. https://doi.org/10.1088/0266-5611/24/3/035002
<a name="dombi"></a>
13. Dombi, G.; Mhammad, A.; Tóth, G.; Mirzahosseini, A. A modular R workflow for high-throughput extraction and quality control of chromatographic retention data. Journal of Chromatography A, 2027, 1793, 467597. https://doi.org/10.1016/j.chroma.2026.467597
<a name="kim"></a>
14. Kim, S.-J.; Koh, K.; Boyd, S.; Gorinevsky, D. ℓ1 trend filtering. SIAM Review, 2009, 51(2), 339-360. https://doi.org/10.1137/070690274
