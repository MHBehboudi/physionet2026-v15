#!/usr/bin/env python
"""Assemble one record's full feature dictionary from its signals and CAISR file.

The output is deliberately wide and organised into named blocks, because the
selection question this project keeps getting wrong is *which family helps*, not
*which column helps*.  Column-level selection against three visible institutions
has failed here repeatedly; block-level comparison against the held site has not
been run properly at this width.  Prefixes are the block names:

``spec/``   stage x band relative power, per region, median and dispersion
``shape/``  stage x waveform shape (log-kurtosis, skew, Hjorth, zero crossings)
``slope/``  stage-conditioned aperiodic exponent
``sigma/``  spindle-band share distribution inside N2, where spindles live
``events/`` CAISR arousal, respiratory and limb indices per hour of sleep
``arch/``   stage fractions, transitions, latencies, cycles, posterior confidence
``qc/``     artifact burden and acquisition provenance -- diagnostics, and
            candidates only as explicit nuisance controls, never as physiology

Every spectral quantity is a share of 0.5-30 Hz power in the same epoch, so
amplifier gain, electrode impedance and ADC span cancel before anything is
compared across sites.  Screened and unscreened variants are both emitted
(``_scr`` suffix on the screened one) so the artifact screen can be measured
rather than assumed.
"""
from __future__ import annotations

import numpy as np

import rich_features as R
import v9_night_features as nf

POOLS = ["C", "F", "O", "FmO"]
STAGE_KEYS = [name for name, _ in R.STAGE_ORDER]


def _median(values, minimum=R.MIN_EPOCHS):
    values = np.asarray(values, float)
    values = values[np.isfinite(values)]
    return float(np.median(values)) if values.size >= minimum else np.nan


def _spread(values, minimum=R.MIN_EPOCHS):
    """Robust dispersion.  A night median throws away most of the variance in
    this data (88% by a direct measurement on the epoch cache), so every level is
    accompanied by the spread of the same quantity over epochs."""
    values = np.asarray(values, float)
    values = values[np.isfinite(values)]
    if values.size < minimum:
        return np.nan
    return float(np.percentile(values, 75) - np.percentile(values, 25))


def resolve_all(physiology, channel_table=None):
    """Every EEG derivation the montage can supply, as ``name -> (signal, rate)``.

    ``v9_night_features.select_derivation`` returns only the first hit in a fixed
    preference order.  Here the same resolution logic is applied to each of the
    six derivations independently, so a montage that provides frontal and
    occipital leads contributes both instead of only the central one.
    """
    table = channel_table or nf.DEFAULT_CHANNEL_TABLE
    aliases = nf.canonical_map(table)
    lookup = {}
    for label, entry in physiology.items():
        cleaned = nf._clean(label)
        for key in {cleaned, aliases.get(cleaned, cleaned)}:
            lookup.setdefault(key, entry)

    out = {}
    for active, reference in R.DERIVATIONS:
        name = f"{active}-{reference}"
        direct = lookup.get(name) or lookup.get(active + reference)
        if direct is not None and direct[0] is not None and len(direct[0]):
            out[name] = (np.asarray(direct[0], float), float(direct[1]), False)
            continue
        first, second = lookup.get(active), lookup.get(reference)
        if first is None or second is None:
            continue
        (a, rate_a), (b, rate_b) = first, second
        if a is None or b is None or rate_a != rate_b:
            continue
        n = min(len(a), len(b))
        if n:
            out[name] = (np.asarray(a[:n], float) - np.asarray(b[:n], float),
                         float(rate_a), True)
    return out


def _pool(per_derivation, n_epochs):
    """Region pools over derivations: C, F, O and the frontal-occipital contrast.

    Absent derivations are NaN, never zero, and the pool is a ``nanmean`` over
    whichever leads exist.  An absent channel stored as the record's own median
    decodes as "perfectly typical" -- the failure mode the cache audit found -- so
    it must not enter as a value.
    """
    pooled = {}
    for region, members in R.REGIONS.items():
        stack = [per_derivation[m] for m in members if m in per_derivation]
        if stack:
            with np.errstate(invalid="ignore"):
                pooled[region] = np.nanmean(np.stack(stack), axis=0)
    if "F" in pooled and "O" in pooled:
        pooled["FmO"] = pooled["F"] - pooled["O"]
    return pooled


def record_features(physiology, annotations, channel_table=None):
    """Full feature dictionary for one record.  Missing quantities are NaN."""
    out = {}
    stages = R.stage_sequence(annotations)
    posterior = R.posterior_matrix(annotations)

    # ---- annotation-only blocks: available even with no usable EEG ----------
    out.update(R.event_features(annotations, stages))
    out.update(R.architecture_features(stages, posterior))

    derivations = resolve_all(physiology, channel_table)
    out["qc/n_derivations"] = float(len(derivations))
    out["qc/any_constructed"] = float(any(c for _, _, c in derivations.values())) \
        if derivations else np.nan
    if not derivations:
        return out

    n_epochs = len(stages) if stages is not None else None
    shares, shares_screened, slopes, offsets, shapes = {}, {}, {}, {}, {}
    peaks, corrected, events = {}, {}, {}
    screen_report, kept_any = {}, None
    shape_names = peak_names = None

    def stage_mask(code, count):
        """Which of a derivation's ``count`` epochs carry a given stage."""
        if stages is None:
            return np.zeros(count, bool)
        aligned = np.full(count, np.nan)
        take = min(count, len(stages))
        aligned[:take] = stages[:take]
        return aligned == code

    for name, (signal, rate, _constructed) in derivations.items():
        epochs = R.epoch_matrix(signal, rate, n_epochs)
        if len(epochs) < R.MIN_EPOCHS:
            continue
        keep, reasons = R.artifact_screen(epochs)
        screen_report[name] = reasons

        # Sub-epoch events, detected only on retained epochs of the right stage.
        # Spindles are an N2 phenomenon and slow oscillations an N3 one; running
        # either detector over the whole night measures something else.
        detected = {}
        for label, code, (low, high), (short, long_) in (
                ("spindle", R.STAGE_N2, (11.0, 16.0), (0.4, 3.0)),
                ("so", R.STAGE_N3, (0.5, 2.0), (0.8, 2.0))):
            rows = stage_mask(code, len(epochs)) & keep
            for key, value in R.discrete_events(
                    epochs, rows, low, high, short, long_).items():
                detected[f"{label}:{key}"] = value
        events[name] = detected
        frequency, power = R.welch_power(epochs)
        share, band_names = R.band_shares(frequency, power)
        slope, offset = R.aperiodic_fit(frequency, power)
        shape, shape_names = R.waveform_shape(epochs)
        sigma_h, sigma_f, alpha_h, alpha_f, band_residual, _ = R.periodic_peaks(
            frequency, power, slope, offset)

        shares[name] = share
        slopes[name] = slope[:, None]
        offsets[name] = offset[:, None]
        shapes[name] = shape
        peaks[name] = np.column_stack([sigma_h, sigma_f, alpha_h, alpha_f])
        peak_names = ["sigma_height", "sigma_frequency",
                      "alpha_height", "alpha_frequency"]
        corrected[name] = band_residual
        screened = share.copy()
        screened[~keep] = np.nan
        shares_screened[name] = screened
        kept_any = keep if kept_any is None else (
            kept_any[:len(keep)] | keep[:len(kept_any)])

    if not shares:
        return out

    n = min(len(v) for v in shares.values())
    for store in (shares, shares_screened, slopes, offsets, shapes, peaks, corrected):
        for key in store:
            store[key] = store[key][:n]

    if screen_report:
        for reason in ("spike", "flat", "jump", "dropout", "kept"):
            out[f"qc/screen_{reason}"] = float(np.mean(
                [r[reason] for r in screen_report.values()]))

    # ---- sub-epoch discrete events, pooled by region ------------------------
    # Averaged over the derivations of a region rather than concatenated: a
    # spindle density is the same physical quantity at C3 and C4, and a montage
    # missing one lead should contribute the other rather than a column of NaN.
    if events:
        keys = sorted({k for values in events.values() for k in values})
        for region, members in R.REGIONS.items():
            present = [events[m] for m in members if m in events]
            if not present:
                continue
            for key in keys:
                values = [d[key] for d in present
                          if key in d and np.isfinite(d[key])]
                out[f"event/{region}/{key}"] = float(np.mean(values)) if values else np.nan

    # Stage per epoch, aligned to the spectral epochs.  When staging is absent the
    # whole night is treated as one pool rather than dropped: a record with no
    # annotation still has physiology, and emitting nothing for it hands the
    # imputer a full row of medians.
    if stages is not None and len(stages) >= n:
        stage_per_epoch = stages[:n]
    elif stages is not None:
        stage_per_epoch = np.full(n, np.nan)
        stage_per_epoch[:len(stages)] = stages
    else:
        stage_per_epoch = np.full(n, R.STAGE_N2)

    band_names = list(R.BANDS)
    pooled_share = _pool(shares, n)
    pooled_screened = _pool(shares_screened, n)
    pooled_slope = _pool(slopes, n)
    pooled_offset = _pool(offsets, n)
    pooled_shape = _pool(shapes, n)
    pooled_peak = _pool(peaks, n)
    pooled_corrected = _pool(corrected, n)

    asleep = np.isin(stage_per_epoch, R.SLEEP_STAGES)

    # ---- oscillatory peaks above the aperiodic fit --------------------------
    # A different measurement from the band share, not a cleaner one: broadband
    # muscle raises numerator and denominator of a share together and is
    # invisible to it, but is absorbed by the 1/f fit and so cannot create a peak.
    if peak_names:
        for pool in ("C", "F", "O"):
            if pool not in pooled_peak:
                continue
            for stage_name, code in R.STAGE_ORDER:
                rows = stage_per_epoch == code
                for j, feature in enumerate(peak_names):
                    out[f"peak/{stage_name}/{pool}:{feature}"] = _median(
                        pooled_peak[pool][rows, j])
            # Spindle height is an N2 quantity and its spread over N2 epochs is
            # the part a median throws away.
            n2 = stage_per_epoch == R.STAGE_N2
            out[f"peak/n2/{pool}:sigma_height/iqr"] = _spread(
                pooled_peak[pool][n2, 0])
            out[f"peak/n2/{pool}:sigma_frequency/iqr"] = _spread(
                pooled_peak[pool][n2, 1])

    for pool in POOLS:
        if pool not in pooled_corrected:
            continue
        for stage_name, code in R.STAGE_ORDER:
            rows = stage_per_epoch == code
            for j, band in enumerate(list(R.BANDS)):
                out[f"periodic/{stage_name}/{pool}:{band}"] = _median(
                    pooled_corrected[pool][rows, j])

    # ---- stage x band relative power ---------------------------------------
    for pool in POOLS:
        for source, suffix in ((pooled_share, ""), (pooled_screened, "_scr")):
            if pool not in source:
                continue
            block = source[pool]
            for stage_name, code in R.STAGE_ORDER:
                rows = stage_per_epoch == code
                if rows.sum() < R.MIN_EPOCHS:
                    for band in band_names:
                        out[f"spec/{stage_name}/{pool}:{band}/med{suffix}"] = np.nan
                        out[f"spec/{stage_name}/{pool}:{band}/iqr{suffix}"] = np.nan
                    continue
                for j, band in enumerate(band_names):
                    values = block[rows, j]
                    out[f"spec/{stage_name}/{pool}:{band}/med{suffix}"] = _median(values)
                    out[f"spec/{stage_name}/{pool}:{band}/iqr{suffix}"] = _spread(values)

    # ---- aperiodic exponent per stage --------------------------------------
    for pool in POOLS:
        if pool not in pooled_slope:
            continue
        for stage_name, code in R.STAGE_ORDER:
            rows = stage_per_epoch == code
            out[f"slope/{stage_name}/{pool}"] = _median(pooled_slope[pool][rows, 0])
    # The offset is gain, not physiology.  It is kept only under qc/ so that it
    # can be used as an explicit nuisance control and never mistaken for signal.
    for pool in POOLS:
        if pool in pooled_offset:
            out[f"qc/offset_{pool}"] = _median(pooled_offset[pool][asleep, 0])

    # ---- waveform shape per stage ------------------------------------------
    if shape_names:
        for pool in POOLS:
            if pool not in pooled_shape:
                continue
            for stage_name, code in R.STAGE_ORDER:
                rows = stage_per_epoch == code
                for j, feature in enumerate(shape_names):
                    out[f"shape/{stage_name}/{pool}:{feature}"] = _median(
                        pooled_shape[pool][rows, j])

    # ---- spindle-band share distribution inside N2 --------------------------
    # Quantiles of the sigma share over N2 epochs specifically, rather than over
    # all sleep as v9 does.  Spindles are an N2 phenomenon; pooling REM and N3
    # into the same distribution mixes in epochs where the quantity means
    # something else.
    sigma_index = band_names.index("sigma")
    for pool in ("C", "F"):
        for source, suffix in ((pooled_share, ""), (pooled_screened, "_scr")):
            if pool not in source:
                continue
            for label, rows in (("n2", stage_per_epoch == R.STAGE_N2),
                                ("sleep", asleep)):
                values = source[pool][rows, sigma_index]
                values = values[np.isfinite(values)]
                if values.size < R.MIN_EPOCHS:
                    continue
                q = np.percentile(values, [10, 25, 50, 75, 88, 90, 95])
                for name, value in (("q50", q[2]), ("q75", q[3]), ("q88", q[4]),
                                    ("q95", q[6]), ("iqr", q[3] - q[1]),
                                    ("range80", q[5] - q[0])):
                    out[f"sigma/{label}/{pool}/{name}{suffix}"] = float(value)

    # ---- theta/alpha ratio and the N3 delta DFA -----------------------------
    theta_index, alpha_index = band_names.index("theta"), band_names.index("alpha")
    for pool in ("C", "F"):
        if pool not in pooled_share:
            continue
        block = pooled_share[pool]
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = block[:, theta_index] / block[:, alpha_index]
        for label, rows in (("sleep", asleep), ("w", stage_per_epoch == R.STAGE_WAKE),
                            ("r", stage_per_epoch == R.STAGE_REM)):
            values = ratio[rows]
            values = values[np.isfinite(values)]
            if values.size >= R.MIN_EPOCHS:
                out[f"ratio/theta_alpha/{pool}/{label}/q88"] = float(
                    np.percentile(values, 88))
                out[f"ratio/theta_alpha/{pool}/{label}/med"] = float(np.median(values))

        n3 = stage_per_epoch == R.STAGE_N3
        delta = block[n3, band_names.index("delta")]
        delta = delta[np.isfinite(delta)]
        if delta.size >= R.MIN_EPOCHS:
            out[f"dfa/{pool}/n3_delta"] = nf.detrended_fluctuation(delta)
        sigma_series = block[asleep, sigma_index]
        sigma_series = sigma_series[np.isfinite(sigma_series)]
        if sigma_series.size >= R.MIN_EPOCHS:
            out[f"dfa/{pool}/sleep_sigma"] = nf.detrended_fluctuation(sigma_series)

    return out


def selftest():
    """Synthetic checks with known answers, run before any full extraction."""
    rate = 256.0
    t = np.arange(int(rate * 30 * 40)) / rate

    # A 14 Hz tone must put essentially all of its 0.5-30 Hz power in sigma, at
    # any input rate, and a thousand-fold gain change must alter nothing.
    for gain in (1.0, 1000.0):
        epochs = R.epoch_matrix(gain * np.sin(2 * np.pi * 14 * t), rate)
        frequency, power = R.welch_power(epochs)
        share, names = R.band_shares(frequency, power)
        sigma = np.median(share[:, names.index("sigma")])
        assert sigma > 0.95, f"sigma share {sigma:.3f} at gain {gain}"

    # Detrended fluctuation must recover 0.5 on white noise and 1.5 on a walk.
    rng = np.random.default_rng(0)
    white = rng.standard_normal(4096)
    assert abs(nf.detrended_fluctuation(white) - 0.5) < 0.12
    assert abs(nf.detrended_fluctuation(np.cumsum(white)) - 1.5) < 0.15

    # The artifact screen must catch a single injected spike and a flat epoch,
    # and must keep ordinary epochs.
    clean = rng.standard_normal((20, int(30 * R.ANALYSIS_HZ)))
    clean[5] += 0.0
    clean[7] = 0.0                                   # flat
    clean[9, 100] = 500.0                            # spike
    keep, reasons = R.artifact_screen(clean)
    assert not keep[7] and not keep[9], f"screen missed: {keep[[7, 9]]}"
    assert keep.sum() >= 16, f"screen too aggressive: kept {keep.sum()}/20"

    # Aperiodic slope must recover a known 1/f^2 spectrum.
    pink = np.cumsum(rng.standard_normal(int(rate * 30 * 10)))
    epochs = R.epoch_matrix(pink, rate)
    frequency, power = R.welch_power(epochs)
    slope, _ = R.aperiodic_fit(frequency, power)
    assert -2.6 < np.median(slope) < -1.4, f"slope {np.median(slope):.2f} not near -2"

    # Waveform shape: a sine has kurtosis 1.5, white noise 3.
    shape, names = R.waveform_shape(R.epoch_matrix(np.sin(2 * np.pi * 2 * t), rate))
    assert abs(10 ** np.median(shape[:, names.index("log_kurtosis")]) - 1.5) < 0.1

    # The periodic peak must find a 13.5 Hz spindle on a 1/f background, must put
    # it at the right frequency, and -- the property the band share does not have
    # -- must not move when broadband noise is added on top.
    background = np.cumsum(rng.standard_normal(int(rate * 30 * 12)))
    background = background / background.std()
    tt = np.arange(len(background)) / rate
    spindle = background + 0.35 * np.sin(2 * np.pi * 13.5 * tt)
    heights, frequencies = [], []
    for extra, label in ((0.0, "clean"), (0.8, "broadband")):
        signal = spindle + extra * rng.standard_normal(len(spindle))
        epochs = R.epoch_matrix(signal, rate)
        frequency, power = R.welch_power(epochs)
        slope, offset = R.aperiodic_fit(frequency, power)
        height, centre, _, _, _, _ = R.periodic_peaks(frequency, power, slope, offset)
        heights.append(np.nanmedian(height))
        frequencies.append(np.nanmedian(centre))
        assert 12.0 < frequencies[-1] < 15.0, \
            f"{label}: peak at {frequencies[-1]:.1f} Hz, expected ~13.5"
    assert heights[0] > 0.15, f"clean spindle height {heights[0]:.3f} too small"
    assert abs(frequencies[0] - frequencies[1]) < 1.5, \
        f"peak frequency moved {frequencies[0]:.1f} -> {frequencies[1]:.1f} under noise"

    # The event detector must recover a known number of injected 13 Hz bursts at
    # roughly the right rate and frequency, and -- the property that makes it a
    # shape measure rather than a gain measure -- must be unmoved by a
    # thousand-fold amplitude change.
    fs = R.ANALYSIS_HZ
    per_epoch = int(30 * fs)
    n_ep = 20
    base = 0.2 * rng.standard_normal(n_ep * per_epoch)
    burst_starts = np.arange(0, n_ep * per_epoch, int(5 * fs))       # one per 5 s
    for start in burst_starts:
        span = np.arange(int(1.0 * fs))
        window = np.hanning(len(span))
        base[start:start + len(span)] += window * np.sin(2 * np.pi * 13 * span / fs)
    epochs = base.reshape(n_ep, per_epoch)
    keep = np.ones(n_ep, bool)
    densities, frequencies = [], []
    for gain in (1.0, 1000.0):
        found = R.discrete_events(gain * epochs, keep, 11.0, 16.0, 0.4, 3.0)
        densities.append(found["density_per_min"])
        frequencies.append(found["frequency"])
    assert 6 < densities[0] < 16, f"spindle density {densities[0]:.1f}/min, expected ~12"
    assert 11 < frequencies[0] < 15, f"spindle frequency {frequencies[0]:.1f} Hz"
    assert abs(densities[0] - densities[1]) < 1e-6, \
        f"density changed with gain: {densities[0]:.2f} -> {densities[1]:.2f}"

    print("selftest passed")


if __name__ == "__main__":
    selftest()
