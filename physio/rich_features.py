#!/usr/bin/env python
"""Night-level features on artifact-screened epochs, from the real CAISR staging.

Written against three measured facts about this data rather than against a
feature wish-list.

**1. The signal is dominated by impulsive artifact.**  Waveform kurtosis exceeds
500 in 82% of records (median 2,327 at S0001, 2,353 at I0006, 74 at I0002) and
the amplitude maximum is typically twenty-five times the 99.9th percentile.  The
v9 features apply no epoch screening at all, so a single spike contaminates the
Welch estimate of the epoch it lands in, and it does so *broadband*, which
corrupts every relative band share in that epoch.  Every spectral quantity here
is therefore computed twice: on all epochs, and on epochs that pass a screen.
The screen is defined relative to the record's own robust scale, so it carries no
amplifier units across sites.

**2. The existing physiology block has effective rank 5.2 out of 14 columns.**
Six of its fourteen columns are quantiles of one distribution.  Adding more
quantiles buys nothing; the additions here are chosen to be new directions --
event rates, stage-conditioned spectral level, waveform shape, aperiodic slope,
cycle structure.

**3. Site is in the acquisition, not the physiology.**  I0006 ships no referenced
EEG at all (every derivation is constructed by subtraction from bare electrodes)
and I0002 ships no referenced EOG.  So every spectral quantity is a *share* or a
per-record median-centred *shape*, never a level, and the provenance is recorded
as an explicit column instead of being left to leak in through the values.

Nothing here reads a training-only demographics column, and every input is
available at inference: the hidden partitions ship ``algorithmic_annotations``.
"""
from __future__ import annotations

import numpy as np

EPOCH_SECONDS = 30.0
ANALYSIS_HZ = 128.0

# Bands.  Slow and delta are separated because the aperiodic fit and the slow
# oscillation live in different parts of what a single 0.5-4 Hz band would merge.
BANDS = {"slow": (0.5, 2.0), "delta": (2.0, 4.0), "theta": (4.0, 8.0),
         "alpha": (8.0, 12.0), "sigma": (12.0, 16.0), "beta": (16.0, 30.0)}
TOTAL_BAND = (0.5, 30.0)

# CAISR stage coding: 0 is NO SCORING, not N3.  Reading the argmax of the
# posteriors as a 0-indexed stage shifts every label by one, silently.
STAGE_N3, STAGE_N2, STAGE_N1, STAGE_REM, STAGE_WAKE = 1, 2, 3, 4, 5
STAGE_ORDER = [("n3", STAGE_N3), ("n2", STAGE_N2), ("n1", STAGE_N1),
               ("r", STAGE_REM), ("w", STAGE_WAKE)]
SLEEP_STAGES = (STAGE_N1, STAGE_N2, STAGE_N3, STAGE_REM)
NREM_STAGES = (STAGE_N1, STAGE_N2, STAGE_N3)
SENTINEL = 1.0                       # posteriors above this are the 9.0 sentinel

# Derivations to analyse.  All six are used when present rather than one, because
# the case-control spectral contrast is reported to change sign between anterior
# and posterior leads and a single central lead cannot see that.
DERIVATIONS = [("c3", "m2"), ("c4", "m1"), ("f3", "m2"),
               ("f4", "m1"), ("o1", "m2"), ("o2", "m1")]
REGIONS = {"C": ["c3-m2", "c4-m1"], "F": ["f3-m2", "f4-m1"], "O": ["o1-m2", "o2-m1"]}

MIN_EPOCHS = 10


# ---------------------------------------------------------------------------
# epoch construction
# ---------------------------------------------------------------------------
def _resample(x, source_hz, target_hz=ANALYSIS_HZ):
    if abs(source_hz - target_hz) < 1e-6:
        return x
    n = int(round(len(x) * target_hz / source_hz))
    if n < 2:
        return np.empty(0)
    return np.interp(np.arange(n) / target_hz, np.arange(len(x)) / source_hz, x)


def epoch_matrix(signal, sampling_hz, n_epochs=None):
    """``[n_epochs, samples]`` at the fixed analysis rate, or an empty array."""
    x = _resample(np.asarray(signal, float), float(sampling_hz))
    per = int(round(EPOCH_SECONDS * ANALYSIS_HZ))
    available = len(x) // per
    if available == 0:
        return np.empty((0, per))
    if n_epochs is not None:
        available = min(available, int(n_epochs))
    return x[:available * per].reshape(available, per)


def artifact_screen(epochs):
    """Per-epoch keep/drop mask, defined against the record's own robust scale.

    Four independent ways an epoch is unusable, each scale-free so the same
    thresholds apply to a 500 Hz 546-unit recording and a 200 Hz 6,029-unit one:

    ``spike``   the epoch's 99.9th-percentile amplitude is more than eight times
                the record's median epoch IQR -- an impulsive transient, which is
                broadband and therefore corrupts every band share at once;
    ``flat``    the epoch's dispersion is under a twentieth of the record's --
                a disconnected or clipped electrode;
    ``jump``    the largest sample-to-sample step is more than ten times the
                record's median largest step -- a movement or reconnection edge;
    ``dropout`` more than a tenth of the epoch is exactly zero, which is how this
                data stores a missing segment rather than as NaN.

    Returns ``(keep, reasons)`` with ``reasons`` a dict of per-epoch fractions.
    """
    n = len(epochs)
    if n == 0:
        return np.zeros(0, bool), {}
    bad = ~np.isfinite(epochs)
    nan_fraction = bad.mean(axis=1)
    zero_fraction = (epochs == 0.0).mean(axis=1)
    # Substituting zero for a non-finite sample rather than carrying NaN through:
    # the nan-aware percentile of a 900 x 3840 epoch matrix costs seconds per
    # derivation and there are six of them, while a row that has enough
    # non-finite samples to bias its own quartiles is already rejected by the
    # ``dropout`` criterion below.
    safe = np.where(bad, 0.0, epochs)

    q25, q75 = np.percentile(safe, [25, 75], axis=1)
    iqr = q75 - q25
    tail = np.percentile(np.abs(safe), 99.9, axis=1)
    step = np.abs(np.diff(safe, axis=1)).max(axis=1)

    scale = np.median(iqr[np.isfinite(iqr)]) if np.isfinite(iqr).any() else np.nan
    scale = scale if np.isfinite(scale) and scale > 0 else 1.0
    step_scale = np.median(step[np.isfinite(step)]) if np.isfinite(step).any() else np.nan
    step_scale = step_scale if np.isfinite(step_scale) and step_scale > 0 else 1.0

    spike = tail > 8.0 * scale
    flat = iqr < 0.05 * scale
    jump = step > 10.0 * step_scale
    dropout = (zero_fraction > 0.10) | (nan_fraction > 0.10)

    keep = ~(spike | flat | jump | dropout) & np.isfinite(iqr)
    reasons = {"spike": float(np.mean(spike)), "flat": float(np.mean(flat)),
               "jump": float(np.mean(jump)), "dropout": float(np.mean(dropout)),
               "kept": float(np.mean(keep))}
    return keep, reasons


# ---------------------------------------------------------------------------
# spectral estimation
# ---------------------------------------------------------------------------
def welch_power(epochs):
    """``(frequency, power)`` for every epoch, 4-second windows, 50% overlap."""
    from scipy.signal import welch
    if len(epochs) == 0:
        return np.empty(0), np.empty((0, 0))
    return welch(epochs, fs=ANALYSIS_HZ, nperseg=int(4 * ANALYSIS_HZ),
                 noverlap=int(2 * ANALYSIS_HZ), axis=-1)


def band_shares(frequency, power):
    """Each band's share of 0.5-30 Hz power, per epoch.  Gain-invariant."""
    names = list(BANDS)
    if power.size == 0:
        return np.empty((0, len(names))), names
    inside = (frequency >= TOTAL_BAND[0]) & (frequency < TOTAL_BAND[1])
    total = np.trapezoid(power[:, inside], frequency[inside], axis=-1)
    out = np.full((power.shape[0], len(names)), np.nan)
    for j, name in enumerate(names):
        lo, hi = BANDS[name]
        m = (frequency >= lo) & (frequency < hi)
        band = np.trapezoid(power[:, m], frequency[m], axis=-1)
        with np.errstate(invalid="ignore", divide="ignore"):
            out[:, j] = np.where(total > 0, band / total, np.nan)
    out[~np.isfinite(out).all(axis=1)] = np.nan
    return out, names


def aperiodic_fit(frequency, power, lo=1.0, hi=30.0):
    """Slope and offset of a straight line through log power against log f.

    The offset is the amplifier gain in disguise -- it is the term that makes a
    reconstruction objective learn site rather than physiology -- so the slope is
    the portable half and the offset is returned separately, to be used only as a
    provenance column.
    """
    m = (frequency >= lo) & (frequency < hi) & (frequency > 0)
    if m.sum() < 5 or power.size == 0:
        return np.full(power.shape[0], np.nan), np.full(power.shape[0], np.nan)
    lf = np.log10(frequency[m])
    with np.errstate(divide="ignore", invalid="ignore"):
        lp = np.log10(np.where(power[:, m] > 0, power[:, m], np.nan))
    ok = np.isfinite(lp).all(axis=1)
    slope = np.full(power.shape[0], np.nan)
    offset = np.full(power.shape[0], np.nan)
    if ok.any():
        design = np.vstack([lf, np.ones_like(lf)]).T
        coefficients, *_ = np.linalg.lstsq(design, lp[ok].T, rcond=None)
        slope[ok], offset[ok] = coefficients[0], coefficients[1]
    return slope, offset


def discrete_events(epochs, keep, low, high, min_seconds, max_seconds,
                    threshold_percentile=90.0):
    """Detect discrete oscillatory events inside a band, sub-epoch.

    The whole analysis above works at 30-second resolution, but the phenomena
    that matter most here do not: a sleep spindle lasts half a second to three
    seconds and a slow oscillation about one second.  Averaging them into a
    30-second band share is the same information loss the leader's five-second
    tokenisation avoids, and event detection reaches it far more cheaply than
    re-tokenising the whole pipeline.

    Method: band-pass by FFT masking, take the analytic envelope, smooth it over
    a fifth of a second, and threshold at a percentile of the envelope *computed
    over the retained epochs of this record*.  A record-relative threshold is
    what keeps the count comparable across amplifiers; an absolute microvolt
    criterion would measure gain.

    Returns density per minute, and the median duration, amplitude and frequency
    of the detected events.
    """
    from scipy.signal import hilbert

    names = ["density_per_min", "duration", "amplitude", "frequency", "symmetry"]
    blank = {n: np.nan for n in names}
    if len(epochs) == 0 or keep is None or keep.sum() < MIN_EPOCHS:
        return blank

    x = np.asarray(epochs[keep], float).ravel()
    x = x[np.isfinite(x)]
    n = x.size
    if n < int(4 * ANALYSIS_HZ):
        return blank

    spectrum = np.fft.rfft(x)
    frequency = np.fft.rfftfreq(n, d=1.0 / ANALYSIS_HZ)
    spectrum[(frequency < low) | (frequency >= high)] = 0.0
    band = np.fft.irfft(spectrum, n=n)

    envelope = np.abs(hilbert(band))
    window = max(int(0.2 * ANALYSIS_HZ), 1)
    kernel = np.ones(window) / window
    envelope = np.convolve(envelope, kernel, mode="same")

    threshold = np.percentile(envelope, threshold_percentile)
    if not np.isfinite(threshold) or threshold <= 0:
        return blank

    above = envelope > threshold
    edges = np.diff(above.astype(np.int8))
    starts = np.flatnonzero(edges == 1) + 1
    ends = np.flatnonzero(edges == -1) + 1
    if above[0]:
        starts = np.r_[0, starts]
    if above[-1]:
        ends = np.r_[ends, n]
    if len(starts) == 0 or len(ends) == 0:
        return blank
    count = min(len(starts), len(ends))
    starts, ends = starts[:count], ends[:count]

    durations = (ends - starts) / ANALYSIS_HZ
    valid = (durations >= min_seconds) & (durations <= max_seconds)
    minutes = n / ANALYSIS_HZ / 60.0
    out = dict(blank)
    out["density_per_min"] = float(valid.sum() / minutes) if minutes > 0 else np.nan
    if valid.sum() < 3:
        return out

    out["duration"] = float(np.median(durations[valid]))
    # Amplitude relative to the record's own detection threshold, so it is a
    # shape statistic rather than a gain measurement.
    peaks = np.array([envelope[s:e].max() for s, e in
                      zip(starts[valid], ends[valid])])
    out["amplitude"] = float(np.median(peaks) / threshold)
    # Instantaneous frequency inside each event, from zero crossings of the
    # band-passed signal.
    frequencies = []
    for s, e in zip(starts[valid], ends[valid]):
        segment = band[s:e]
        crossings = np.count_nonzero(np.diff(np.signbit(segment)))
        span = (e - s) / ANALYSIS_HZ
        if span > 0:
            frequencies.append(crossings / (2.0 * span))
    if frequencies:
        out["frequency"] = float(np.median(frequencies))
    # Where the envelope peak sits within the event: a symmetric waxing-waning
    # spindle sits at .5, a sharp onset artifact much earlier.
    positions = []
    for s, e in zip(starts[valid], ends[valid]):
        if e - s > 2:
            positions.append(float(np.argmax(envelope[s:e]) / (e - s - 1)))
    if positions:
        out["symmetry"] = float(np.median(positions))
    return out


def periodic_peaks(frequency, power, slope, offset):
    """Oscillatory peaks measured *above* the fitted aperiodic background.

    The motivating measurement: the records whose sigma share sits in the top 1%
    carry nine times the normal power above 30 Hz (.19 against .02).  Their
    spindle band is not spindle-rich, it is muscle-rich -- broadband EMG raises
    12-16 Hz along with everything else, and a band *share* cannot tell the two
    apart because both numerator and denominator move together.

    Subtracting the 1/f fit separates them: broadband contamination is absorbed
    by the aperiodic slope and offset, and what is left above the fit is the
    genuine oscillation.  This is a different measurement from the share, not a
    cleaned-up version of it, which is what the rank-5.2 finding says is needed.

    Returns per-epoch peak height and centre frequency for the sigma and alpha
    bands, and the aperiodic-corrected power in every band.
    """
    n = power.shape[0] if power.size else 0
    bands = list(BANDS)
    empty = (np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.nan),
             np.full(n, np.nan), np.full((n, len(bands)), np.nan), bands)
    if n == 0:
        return empty
    inside = (frequency >= 1.0) & (frequency < 30.0) & (frequency > 0)
    if inside.sum() < 5:
        return empty

    f = frequency[inside]
    with np.errstate(divide="ignore", invalid="ignore"):
        observed = np.log10(np.where(power[:, inside] > 0, power[:, inside], np.nan))
    background = slope[:, None] * np.log10(f)[None, :] + offset[:, None]
    residual = observed - background          # log10 power above the 1/f fit

    def peak(lo, hi):
        m = (f >= lo) & (f < hi)
        if m.sum() < 2:
            return np.full(n, np.nan), np.full(n, np.nan)
        block = residual[:, m]
        ok = np.isfinite(block).any(axis=1)
        height = np.full(n, np.nan)
        centre = np.full(n, np.nan)
        if ok.any():
            index = np.nanargmax(block[ok], axis=1)
            height[ok] = block[ok][np.arange(ok.sum()), index]
            centre[ok] = f[m][index]
        return height, centre

    sigma_height, sigma_frequency = peak(11.0, 17.0)
    alpha_height, alpha_frequency = peak(7.0, 13.0)

    corrected = np.full((n, len(bands)), np.nan)
    for j, name in enumerate(bands):
        lo, hi = BANDS[name]
        m = (f >= lo) & (f < hi)
        if m.any():
            corrected[:, j] = np.nanmean(residual[:, m], axis=1)
    return (sigma_height, sigma_frequency, alpha_height, alpha_frequency,
            corrected, bands)


def waveform_shape(epochs):
    """Per-epoch time-domain shape.  ``[n_epochs, 5]`` plus names.

    Log-kurtosis rather than kurtosis: the raw statistic reaches the thousands on
    this data, so a median over epochs is fine but any mean or standardisation
    downstream is not.  Hjorth mobility and complexity are scale-free by
    construction; skewness and zero-crossing rate complete the shape description.
    """
    names = ["log_kurtosis", "skew", "hjorth_mobility", "hjorth_complexity", "zcr"]
    if len(epochs) == 0:
        return np.empty((0, len(names))), names
    # Same substitution as the screen, for the same reason: the nan-aware
    # reductions dominate the cost of the whole extraction and the rows they
    # would protect are rejected upstream anyway.
    #
    # Moments are taken from powers of the centred signal rather than from a
    # standardised copy.  Forming ``z = x / sd`` and then ``z**4`` allocates two
    # more 30 MB temporaries per derivation and made this function 2.5 s of a
    # 3.5 s record; the moment form needs one.  float32 halves the memory traffic
    # again and costs nothing at this precision -- these are fourth moments of a
    # thousand-sample average, not a difference of large numbers.
    safe = np.where(np.isfinite(epochs), epochs, 0.0).astype(np.float32, copy=False)
    x = safe - safe.mean(axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        x2 = x * x
        m2 = x2.mean(axis=1)
        m3 = np.einsum("ij,ij->i", x2, x) / x.shape[1]
        m4 = np.einsum("ij,ij->i", x2, x2) / x.shape[1]
        m2_safe = np.where(m2 > 0, m2, np.nan)
        kurtosis = m4 / (m2_safe * m2_safe)
        skew = m3 / m2_safe ** 1.5
        sd_safe = np.sqrt(m2_safe)
        d1 = np.diff(x, axis=1)
        d2 = np.diff(d1, axis=1)
        s1, s2 = d1.std(axis=1), d2.std(axis=1)
        mobility = s1 / sd_safe
        complexity = (s2 / np.where(s1 > 0, s1, np.nan)) / np.where(
            mobility > 0, mobility, np.nan)
        zcr = np.mean(np.diff(np.signbit(x), axis=1) != 0, axis=1)
    return np.column_stack([np.log10(np.clip(kurtosis, 1e-6, None)), skew,
                            mobility, complexity, zcr]), names


# ---------------------------------------------------------------------------
# CAISR annotation blocks
# ---------------------------------------------------------------------------
def _channel(annotations, key):
    entry = annotations.get(key)
    if entry is None:
        return None, np.nan
    return np.asarray(entry[0], float), float(entry[1])


def stage_sequence(annotations):
    """Per-epoch CAISR stage codes, or None."""
    stages, _ = _channel(annotations, "stage_caisr")
    return stages if stages is not None and len(stages) else None


def posterior_matrix(annotations):
    """``[n_epochs, 5]`` posteriors in W, R, N1, N2, N3 order, sentinel masked."""
    keys = ["caisr_prob_w", "caisr_prob_r", "caisr_prob_n1",
            "caisr_prob_n2", "caisr_prob_n3"]
    columns = []
    for key in keys:
        values, _ = _channel(annotations, key)
        if values is None:
            return None
        columns.append(values)
    n = min(len(c) for c in columns)
    if n == 0:
        return None
    matrix = np.column_stack([c[:n] for c in columns])
    matrix[matrix > SENTINEL] = np.nan
    return matrix


def event_features(annotations, stages):
    """Clinical event indices from the CAISR event channels.

    ``arousal_caisr`` is binary at 2 Hz, ``resp_caisr`` codes respiratory event
    classes at 1 Hz and ``limb_caisr`` limb-movement classes at 1 Hz.  v9 reads
    none of the three; it uses only the arousal *posterior*'s dispersion.  These
    are the standard indices -- events per hour of sleep -- computed per stage,
    which is where the literature reports the association.

    An index is a rate over sleep time, so it is invariant to night length; it is
    not invariant to how much of the night was scored, which is why the scored
    fraction travels with it as a column.
    """
    out = {}
    n_epochs = len(stages) if stages is not None else 0
    sleep_epochs = int(np.isin(stages, SLEEP_STAGES).sum()) if n_epochs else 0
    sleep_hours = sleep_epochs * EPOCH_SECONDS / 3600.0
    out["events/sleep_hours"] = float(sleep_hours) if sleep_hours > 0 else np.nan
    out["events/scored_fraction"] = (
        float(np.isin(stages, [1, 2, 3, 4, 5]).mean()) if n_epochs else np.nan)

    def per_epoch(values, rate):
        """Collapse an event channel to one value per 30 s epoch."""
        if values is None or not np.isfinite(rate) or rate <= 0:
            return None
        per = int(round(EPOCH_SECONDS * rate))
        if per < 1:
            return None
        usable = len(values) // per
        if usable == 0:
            return None
        return values[:usable * per].reshape(usable, per)

    def onsets(binary):
        """Count event *starts*, not samples: a rate needs discrete events."""
        flag = (binary > 0.5).astype(np.int8)
        return int(np.sum((flag[1:] == 1) & (flag[:-1] == 0)) + (flag[0] == 1 if len(flag) else 0))

    arousal, arousal_rate = _channel(annotations, "arousal_caisr")
    if arousal is not None and sleep_hours > 0:
        block = per_epoch(arousal, arousal_rate)
        if block is not None and stages is not None:
            n = min(len(block), len(stages))
            block, stage_slice = block[:n], stages[:n]
            asleep = np.isin(stage_slice, SLEEP_STAGES)
            if asleep.any():
                out["events/arousal_index"] = onsets(block[asleep].ravel()) / sleep_hours
            for name, code in STAGE_ORDER:
                rows = stage_slice == code
                hours = rows.sum() * EPOCH_SECONDS / 3600.0
                out[f"events/arousal_index_{name}"] = (
                    onsets(block[rows].ravel()) / hours if hours > 0.1 else np.nan)
            # Where in the night the arousals fall.  A front-loaded and a
            # back-loaded night with the same index are different nights.
            burden = block.mean(axis=1)
            if asleep.sum() > MIN_EPOCHS:
                position = np.linspace(0, 1, n)[asleep]
                weight = burden[asleep]
                if weight.sum() > 0:
                    out["events/arousal_centroid"] = float(
                        np.sum(position * weight) / weight.sum())

    resp, resp_rate = _channel(annotations, "resp_caisr")
    if resp is not None and sleep_hours > 0:
        block = per_epoch(resp, resp_rate)
        if block is not None and stages is not None:
            n = min(len(block), len(stages))
            block, stage_slice = block[:n], stages[:n]
            asleep = np.isin(stage_slice, SLEEP_STAGES)
            flat = block[asleep].ravel() if asleep.any() else np.zeros(0)
            if flat.size:
                out["events/resp_index"] = onsets(flat > 0) / sleep_hours
                # The classes are different events -- obstructive, central,
                # hypopnoea -- so they are counted separately rather than summed.
                for code in range(1, 6):
                    out[f"events/resp_index_c{code}"] = onsets(flat == code) / sleep_hours
                out["events/resp_burden"] = float(np.mean(flat > 0))
            for name, code in (("r", STAGE_REM), ("n2", STAGE_N2)):
                rows = stage_slice == code
                hours = rows.sum() * EPOCH_SECONDS / 3600.0
                out[f"events/resp_index_{name}"] = (
                    onsets(block[rows].ravel() > 0) / hours if hours > 0.1 else np.nan)

    limb, limb_rate = _channel(annotations, "limb_caisr")
    if limb is not None and sleep_hours > 0:
        block = per_epoch(limb, limb_rate)
        if block is not None and stages is not None:
            n = min(len(block), len(stages))
            asleep = np.isin(stages[:n], SLEEP_STAGES)
            flat = block[:n][asleep].ravel() if asleep.any() else np.zeros(0)
            if flat.size:
                out["events/limb_index"] = onsets(flat > 0) / sleep_hours
                out["events/limb_burden"] = float(np.mean(flat > 0))

    return out


def architecture_features(stages, posterior):
    """Macro-architecture: durations, transitions, cycles, posterior confidence."""
    out = {}
    if stages is None or len(stages) < 2:
        return out
    scored = stages[np.isin(stages, [1, 2, 3, 4, 5])]
    if len(scored) < MIN_EPOCHS:
        return out
    asleep = np.isin(scored, SLEEP_STAGES)
    total_sleep = asleep.sum()
    out["arch/sleep_efficiency"] = float(total_sleep / len(scored))
    out["arch/total_sleep_hours"] = float(total_sleep * EPOCH_SECONDS / 3600.0)

    for name, code in STAGE_ORDER:
        out[f"arch/frac_{name}"] = float(
            (scored == code).sum() / total_sleep) if total_sleep else np.nan

    source, target = scored[:-1], scored[1:]
    out["arch/persistence"] = float((source == target).mean())
    out["arch/runs_per_epoch"] = float(1 + (source != target).sum()) / len(scored)
    for from_name, from_code in STAGE_ORDER:
        rows = source == from_code
        if rows.sum() > 5:
            for to_name, to_code in STAGE_ORDER:
                if to_code == from_code:
                    continue
                out[f"arch/t_{from_name}_{to_name}"] = float(
                    ((source == from_code) & (target == to_code)).sum() / rows.sum())

    # Latencies, in hours from the first scored epoch.
    def first(codes):
        hit = np.flatnonzero(np.isin(scored, codes))
        return float(hit[0] * EPOCH_SECONDS / 3600.0) if len(hit) else np.nan
    out["arch/sleep_latency"] = first(SLEEP_STAGES)
    out["arch/rem_latency"] = first([STAGE_REM])
    out["arch/n3_latency"] = first([STAGE_N3])

    # NREM-REM cycles: a cycle boundary is an REM run of at least three epochs.
    rem = (scored == STAGE_REM).astype(np.int8)
    starts = np.flatnonzero((rem[1:] == 1) & (rem[:-1] == 0)) + 1
    runs = []
    for start in starts:
        end = start
        while end < len(rem) and rem[end] == 1:
            end += 1
        if end - start >= 3:
            runs.append((start, end))
    out["arch/n_rem_periods"] = float(len(runs))
    if len(runs) >= 2:
        boundaries = np.array([s for s, _ in runs], dtype=float)
        gaps = np.diff(boundaries) * EPOCH_SECONDS / 60.0
        out["arch/cycle_minutes_mean"] = float(np.mean(gaps))
        out["arch/cycle_minutes_cv"] = float(np.std(gaps) / max(np.mean(gaps), 1e-6))
    # Where slow-wave sleep sits in the night.  Healthy sleep front-loads N3;
    # a flat or back-loaded distribution is the homeostatic signature worth having.
    n3 = (scored == STAGE_N3).astype(float)
    if n3.sum() >= MIN_EPOCHS:
        position = np.linspace(0, 1, len(scored))
        out["arch/n3_centroid"] = float(np.sum(position * n3) / n3.sum())
        half = len(scored) // 2
        out["arch/n3_first_half_share"] = float(n3[:half].sum() / n3.sum())
    rem_mask = (scored == STAGE_REM).astype(float)
    if rem_mask.sum() >= MIN_EPOCHS:
        position = np.linspace(0, 1, len(scored))
        out["arch/rem_centroid"] = float(np.sum(position * rem_mask) / rem_mask.sum())

    if posterior is not None:
        valid = np.isfinite(posterior).all(axis=1)
        if valid.sum() > MIN_EPOCHS:
            block = posterior[valid]
            with np.errstate(divide="ignore", invalid="ignore"):
                entropy = -np.sum(np.where(block > 0, block * np.log(block), 0.0), axis=1)
            out["arch/posterior_entropy_mean"] = float(np.mean(entropy))
            out["arch/posterior_entropy_q90"] = float(np.quantile(entropy, 0.90))
            out["arch/posterior_confidence_mean"] = float(np.mean(block.max(axis=1)))
            for j, name in enumerate(["w", "r", "n1", "n2", "n3"]):
                out[f"arch/posterior_std_{name}"] = float(np.std(block[:, j]))
    return out
