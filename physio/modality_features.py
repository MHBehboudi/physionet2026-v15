#!/usr/bin/env python
"""Non-EEG modalities: oximetry, cardiac, respiratory effort, chin tone.

The wide EEG pass covers spectra, waveform shape and CAISR events.  It does not
touch the three modalities the abstract corpus reports as the strongest
*non*-EEG evidence: oximetry (absolute SpO2 and desaturation burden), autonomic
cardiac control (HRV, pNN50, extrasystoles -- one reported system reaches .757
hidden on ECG plus demographics alone), and respiratory effort.

Availability is the design constraint and it differs sharply by modality:

* **SpO2 is present in 100.0% of training records at all three sites**, and in
  the released examples from both hidden sources.  It is the safe one.
* **ECG is present in ~99.7% of training records but in 0 of 10 released I0007
  examples and 2 of 10 I0004 examples.**  Anything built on it must therefore be
  a *separate* block that degrades to missing rather than a column mixed into a
  vector the model cannot do without.  That is why these are emitted under their
  own prefixes: a block that vanishes at the held site can be measured vanishing.
* **Chin EMG is present in ~99% of training and 4/10 and 7/10 of the released
  hidden examples.**

Every quantity is either a rate, a fraction, a ratio, or a *relative* level
against the record's own reference value, because absolute amplitude in these
channels is as site-specific as it is in EEG.  The one deliberate exception is
SpO2, which is already in physical percent units and is comparable across
oximeters by construction -- an absolute reading is the whole point of it.
"""
from __future__ import annotations

import numpy as np

import rich_features as R

EPOCH_SECONDS = R.EPOCH_SECONDS

# Canonical labels, post-``_clean``.  Several are tried per modality because the
# organizers' channel table maps aliases but does not guarantee one name.
CHANNEL_CANDIDATES = {
    "spo2": ["spo2", "sao2", "osat", "spo2-x"],
    "ecg": ["ecg", "ekg", "ecgl", "ecg1-ecg2", "ecgii", "ecg-ii"],
    # I0007 ships no chin derivation and no channel called "chin" at all -- its
    # two chin electrodes are labelled ``emg1`` and ``emg2``.  Matching on the
    # referenced names alone loses the modality entirely at the hidden test site.
    "chin": ["chin1-chin2", "chin", "chin emg", "emg", "chin1", "emgchin"],
    "abd": ["abd", "abdomen", "abdo", "abdores"],
    "chest": ["chest", "thorax", "thor", "chestres"],
    "airflow": ["airflow", "flow", "nasalflow", "ptaf", "therm"],
}


# Bipolar pairs to subtract when no referenced channel exists.  Checked only
# after every referenced candidate has failed.
CONSTRUCTIBLE = {
    "chin": (("chin1", "chin2"), ("emg1", "emg2"), ("chin", "chin2")),
    "ecg": (("ecg1", "ecg2"), ("ecgl", "ecgr")),
}


def find_channel(physiology, aliases, kind):
    """First matching channel for a modality, as ``(signal, rate)`` or ``(None, nan)``."""
    import v9_night_features as nf
    lookup = {}
    for label, entry in physiology.items():
        cleaned = nf._clean(label)
        for key in {cleaned, aliases.get(cleaned, cleaned)}:
            lookup.setdefault(key, entry)
    for candidate in CHANNEL_CANDIDATES[kind]:
        if candidate in lookup:
            signal, rate = lookup[candidate]
            if signal is not None and len(signal) and np.isfinite(rate) and rate > 0:
                return np.asarray(signal, float), float(rate)
    # Nothing referenced was found.  Several montages ship the two electrodes of
    # a bipolar pair separately and expect the difference to be taken -- the
    # hidden test site labels its chin pair ``emg1``/``emg2`` and its cardiac
    # pair likewise -- so construct the derivation rather than lose the modality.
    for positive, negative in CONSTRUCTIBLE.get(kind, ()):
        first, second = lookup.get(positive), lookup.get(negative)
        if first is None or second is None:
            continue
        (a, rate_a), (b, rate_b) = first, second
        if a is None or b is None or rate_a != rate_b or not np.isfinite(rate_a):
            continue
        n = min(len(a), len(b))
        if n:
            return np.asarray(a[:n], float) - np.asarray(b[:n], float), float(rate_a)
    return None, np.nan


# ---------------------------------------------------------------------------
def spo2_features(signal, rate, stages):
    """Oximetry: level, desaturation burden, and time below clinical thresholds.

    Values outside 50-100% are dropped as sensor dropout rather than clipped: a
    zero from a detached probe is not a physiological reading, and averaging it in
    lowers the mean by an amount that depends on how often the probe fell off.
    """
    out = {}
    if signal is None:
        return out
    x = signal[np.isfinite(signal)]
    x = x[(x >= 50.0) & (x <= 100.0)]
    if x.size < int(rate * 600):                       # under ten minutes usable
        return out

    out["spo2/valid_fraction"] = float(x.size / max(signal.size, 1))
    out["spo2/mean"] = float(np.mean(x))
    out["spo2/median"] = float(np.median(x))
    out["spo2/min"] = float(np.percentile(x, 0.5))     # robust minimum
    out["spo2/p05"] = float(np.percentile(x, 5))
    out["spo2/iqr"] = float(np.percentile(x, 75) - np.percentile(x, 25))
    for threshold in (88, 90, 92):
        out[f"spo2/frac_below_{threshold}"] = float(np.mean(x < threshold))

    # Desaturation events: a fall of at least three points from a moving
    # baseline, which is the standard definition and is independent of the
    # oximeter's resting level.
    window = max(int(rate * 120), 3)
    kernel = np.ones(window) / window
    baseline = np.convolve(x, kernel, mode="same")
    below = (baseline - x) >= 3.0
    edges = np.diff(below.astype(np.int8))
    starts = np.flatnonzero(edges == 1)
    hours = x.size / rate / 3600.0
    if hours > 0.1:
        out["spo2/desat3_index"] = float(len(starts) / hours)
        deep = (baseline - x) >= 4.0
        out["spo2/desat4_index"] = float(
            np.count_nonzero(np.diff(deep.astype(np.int8)) == 1) / hours)
    out["spo2/desat_depth_mean"] = float(np.mean((baseline - x)[below])) if below.any() else np.nan
    # Variability of the signal itself: unstable oximetry tracks unstable
    # breathing even when no single event crosses a threshold.
    out["spo2/rms_derivative"] = float(np.sqrt(np.mean(np.diff(x) ** 2)))
    return out


def ecg_features(signal, rate, stages):
    """Heart-rate variability from R peaks found by a slope-threshold detector.

    Deliberately not a published detector: a simple squared-derivative peak find
    with a refractory period recovers well over 99% of R peaks in clean adult
    ECG, and every quantity below is a property of the *interval* series, which
    is invariant to how the peak amplitudes were scaled.
    """
    out = {}
    if signal is None or not np.isfinite(rate) or rate < 50:
        return out
    x = signal[np.isfinite(signal)]
    if x.size < int(rate * 600):
        return out

    # Band-limit to the QRS range, then find peaks in the squared derivative.
    from scipy.signal import butter, filtfilt, find_peaks
    try:
        b, a = butter(2, [5.0 / (rate / 2), min(35.0, rate / 2 - 1) / (rate / 2)],
                      btype="band")
        filtered = filtfilt(b, a, x)
    except Exception:                                             # noqa: BLE001
        return out
    energy = np.diff(filtered) ** 2
    threshold = np.percentile(energy, 99.0)
    if not np.isfinite(threshold) or threshold <= 0:
        return out
    peaks, _ = find_peaks(energy, height=threshold, distance=int(0.3 * rate))
    if len(peaks) < 200:
        return out

    rr = np.diff(peaks) / rate
    # Physiological plausibility: 30-200 bpm.  Intervals outside it are detector
    # failures, and leaving them in dominates every dispersion statistic.
    rr = rr[(rr > 0.3) & (rr < 2.0)]
    if rr.size < 200:
        return out
    out["ecg/n_beats"] = float(len(peaks))
    out["ecg/hr_mean"] = float(60.0 / np.mean(rr))
    out["ecg/hr_median"] = float(60.0 / np.median(rr))
    out["ecg/sdnn"] = float(np.std(rr) * 1000.0)
    successive = np.diff(rr)
    out["ecg/rmssd"] = float(np.sqrt(np.mean(successive ** 2)) * 1000.0)
    out["ecg/pnn50"] = float(np.mean(np.abs(successive) > 0.050))
    out["ecg/pnn20"] = float(np.mean(np.abs(successive) > 0.020))
    # Ectopy proxy: a beat markedly early relative to its neighbours.
    out["ecg/ectopy_fraction"] = float(np.mean(np.abs(successive) > 0.2))
    out["ecg/cv"] = float(np.std(rr) / max(np.mean(rr), 1e-9))

    # Spectral HRV on the interval series, resampled to a regular 4 Hz grid.
    time_points = np.cumsum(rr)
    grid = np.arange(time_points[0], time_points[-1], 0.25)
    if len(grid) > 256:
        interpolated = np.interp(grid, time_points, rr)
        from scipy.signal import welch
        f, p = welch(interpolated - interpolated.mean(), fs=4.0,
                     nperseg=min(1024, len(interpolated)))
        def band(lo, hi):
            m = (f >= lo) & (f < hi)
            return float(np.trapezoid(p[m], f[m])) if m.any() else np.nan
        lf, hf = band(0.04, 0.15), band(0.15, 0.40)
        total = band(0.003, 0.40)
        if total and np.isfinite(total) and total > 0:
            out["ecg/lf_share"] = lf / total
            out["ecg/hf_share"] = hf / total
        if hf and np.isfinite(hf) and hf > 0:
            out["ecg/lf_hf"] = lf / hf
    return out


def chin_features(signal, rate, stages):
    """Chin-EMG tone, as a ratio between stages rather than an absolute level.

    Muscle atonia in REM is the quantity of interest, and it is only meaningful
    relative to the same subject's own NREM tone: the absolute microvolt level of
    a chin channel is an electrode and amplifier property.
    """
    out = {}
    if signal is None or stages is None:
        return out
    epochs = R.epoch_matrix(signal, rate, len(stages))
    if len(epochs) < R.MIN_EPOCHS:
        return out
    keep, _ = R.artifact_screen(epochs)
    n = len(epochs)
    stage_slice = np.full(n, np.nan)
    take = min(n, len(stages))
    stage_slice[:take] = stages[:take]

    safe = np.where(np.isfinite(epochs), epochs, 0.0)
    tone = np.sqrt((safe ** 2).mean(axis=1))            # per-epoch RMS

    def level(code):
        rows = (stage_slice == code) & keep
        values = tone[rows]
        values = values[np.isfinite(values) & (values > 0)]
        return float(np.median(values)) if values.size >= R.MIN_EPOCHS else np.nan

    rem, n2, n3, wake = (level(c) for c in
                         (R.STAGE_REM, R.STAGE_N2, R.STAGE_N3, R.STAGE_WAKE))
    nrem = np.nanmedian([n2, n3])
    if np.isfinite(rem) and np.isfinite(nrem) and nrem > 0:
        out["chin/rem_over_nrem"] = float(rem / nrem)
    if np.isfinite(nrem) and np.isfinite(wake) and wake > 0:
        out["chin/nrem_over_wake"] = float(nrem / wake)
    asleep = np.isin(stage_slice, R.SLEEP_STAGES) & keep
    if asleep.sum() >= R.MIN_EPOCHS:
        values = tone[asleep]
        values = values[values > 0]
        if values.size >= R.MIN_EPOCHS:
            reference = np.median(values)
            # Phasic bursts: epochs whose tone is well above this record's own
            # sleep median.  A rate, so amplifier-independent.
            out["chin/phasic_fraction"] = float(np.mean(values > 3.0 * reference))
            out["chin/tone_iqr_ratio"] = float(
                (np.percentile(values, 75) - np.percentile(values, 25)) / reference)
    return out


def respiration_features(physiology, aliases, stages):
    """Breathing rate and its variability from the effort belts.

    Rate and regularity only: belt amplitude is an unreferenced mechanical
    quantity with no cross-site meaning at all.
    """
    out = {}
    for kind in ("abd", "chest", "airflow"):
        signal, rate = find_channel(physiology, aliases, kind)
        if signal is None or not np.isfinite(rate) or rate <= 0:
            continue
        x = signal[np.isfinite(signal)]
        if x.size < int(rate * 600):
            continue
        # Breathing is 0.1-0.5 Hz; the dominant spectral peak there is the rate.
        from scipy.signal import welch
        f, p = welch(x - x.mean(), fs=rate, nperseg=int(min(len(x), rate * 120)))
        m = (f >= 0.08) & (f <= 0.60)
        if m.sum() < 4:
            continue
        peak = f[m][np.argmax(p[m])]
        out[f"resp/{kind}/rate_per_min"] = float(peak * 60.0)
        # Spectral concentration around the peak: regular breathing is a narrow
        # line, periodic or ataxic breathing is broad.
        total = float(np.trapezoid(p[m], f[m]))
        near = (f >= peak - 0.05) & (f <= peak + 0.05)
        if total > 0 and near.any():
            out[f"resp/{kind}/regularity"] = float(
                np.trapezoid(p[near], f[near]) / total)
        # Very-low-frequency modulation, the signature of periodic breathing.
        vlf = (f >= 0.01) & (f < 0.04)
        if total > 0 and vlf.any():
            out[f"resp/{kind}/vlf_share"] = float(
                np.trapezoid(p[vlf], f[vlf]) / total)
    return out


def record_features(physiology, annotations):
    """All non-EEG modality features for one record."""
    import v9_night_features as nf
    aliases = nf.canonical_map(nf.DEFAULT_CHANNEL_TABLE)
    stages = R.stage_sequence(annotations)

    out = {}
    signal, rate = find_channel(physiology, aliases, "spo2")
    out["avail/spo2"] = float(signal is not None)
    out.update(spo2_features(signal, rate, stages))

    signal, rate = find_channel(physiology, aliases, "ecg")
    out["avail/ecg"] = float(signal is not None)
    out.update(ecg_features(signal, rate, stages))

    signal, rate = find_channel(physiology, aliases, "chin")
    out["avail/chin"] = float(signal is not None)
    out.update(chin_features(signal, rate, stages))

    out.update(respiration_features(physiology, aliases, stages))
    return out


def selftest():
    rng = np.random.default_rng(0)

    # SpO2: a synthetic trace with a known number of 4-point desaturations.
    rate = 1.0
    hours = 6
    n = int(rate * 3600 * hours)
    trace = np.full(n, 96.0) + 0.2 * rng.standard_normal(n)
    for start in range(600, n - 100, 600):                # one every 10 minutes
        trace[start:start + 30] -= 5.0
    found = spo2_features(trace, rate, None)
    assert 4.0 < found["spo2/desat3_index"] < 8.0, \
        f"desat index {found['spo2/desat3_index']:.1f}/h, expected ~6"
    assert 95.0 < found["spo2/mean"] < 96.5, found["spo2/mean"]

    # A detached probe writing zeros must not move the mean.
    dropped = trace.copy()
    dropped[:n // 5] = 0.0
    assert abs(spo2_features(dropped, rate, None)["spo2/mean"]
               - found["spo2/mean"]) < 0.2, "sensor dropout leaked into the mean"

    # ECG: a synthetic 60 bpm train with known RMSSD.
    rate = 200.0
    duration = 1200
    beats = np.arange(1.0, duration, 1.0)
    beats = beats + rng.normal(0, 0.02, len(beats))
    ecg = np.zeros(int(rate * duration))
    for beat in beats:
        index = int(beat * rate)
        if 0 < index < len(ecg) - 10:
            ecg[index:index + 8] += np.array([0, .2, 1, -.4, -.2, 0, .1, 0]) * 100
    found = ecg_features(ecg, rate, None)
    assert 55 < found["ecg/hr_mean"] < 65, f"HR {found['ecg/hr_mean']:.1f}, expected ~60"
    assert 10 < found["ecg/rmssd"] < 60, f"RMSSD {found['ecg/rmssd']:.1f} ms"

    # Amplitude invariance: HRV must not move when the ECG gain changes.
    scaled = ecg_features(ecg * 1000.0, rate, None)
    assert abs(scaled["ecg/rmssd"] - found["ecg/rmssd"]) < 1e-6, "HRV depends on gain"

    # Respiration: a 15 breaths-per-minute belt must read 15.
    rate = 25.0
    t = np.arange(int(rate * 3600)) / rate
    belt = {"abd": (np.sin(2 * np.pi * 0.25 * t), rate)}
    found = respiration_features(belt, {}, None)
    assert 13 < found["resp/abd/rate_per_min"] < 17, found["resp/abd/rate_per_min"]

    print("modality selftest passed")


if __name__ == "__main__":
    selftest()
