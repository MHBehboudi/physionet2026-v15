#!/usr/bin/env python
"""Night-level features, implemented here from their published definitions.

Twenty columns: six metadata and fourteen physiological.  The size is not a
guess.  A capacity sweep over held-out sites (analysis/complexity_curve.py)
found that every learner peaks at twenty features and declines after it -- going
to 152 columns costs .043 to .073 age-conditioned AUROC -- and that the most
strongly regularised linear model beats every gradient-boosted alternative.  So
the budget is set first and the columns are chosen to fill it, rather than a
large set being pruned against the held-out folds.

Every physiological definition here is standard in the sleep literature: relative
spectral power by band, quantiles and dispersion of a per-epoch band-power time
series, detrended fluctuation analysis, sleep-stage transition structure, and
summary statistics of a stager's posterior probabilities.

Transfer is the design constraint, because the score comes from an institution we
have never seen:

* **Relative power only.**  Every spectral feature is a band's share of 0.5-30 Hz
  power in the same epoch, so amplifier gain, electrode impedance and ADC scaling
  cancel.  Absolute amplitude is the most site-specific quantity in a PSG.
* **Fixed analysis rate.**  The derivation is resampled to 128 Hz before any
  spectral estimate.  Native rates differ across sites and even within them
  (128/256 in the released I0004 records, 200/256/512 in I0007).
* **Nothing above 30 Hz.**  Line-noise handling and anti-alias corners differ
  sharply between sites (60.25 Hz corner at I0004, 85.1 Hz at I0007); staying
  below 30 Hz avoids the region where they disagree.
* **Semantic derivations, not channel names.**  A derivation is taken directly
  when the montage provides it and constructed by subtraction when the montage
  ships unreferenced electrodes, which is the difference between I0006 and the
  other sites.
"""
from __future__ import annotations

import os

import numpy as np

EPOCH_SECONDS = 30.0
ANALYSIS_HZ = 128.0
BANDS = {
    "delta": (0.5, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 12.0),
    "sigma": (12.0, 16.0),
    "beta": (16.0, 30.0),
}
TOTAL_BAND = (0.5, 30.0)

# CAISR stage coding, verified identical at all three training sites.
STAGE_N3, STAGE_N2, STAGE_N1, STAGE_REM, STAGE_WAKE = 1, 2, 3, 4, 5
STAGE_NAMES = {STAGE_N3: "N3", STAGE_N2: "N2", STAGE_N1: "N1",
               STAGE_REM: "R", STAGE_WAKE: "W"}
SLEEP_STAGES = (STAGE_N1, STAGE_N2, STAGE_N3, STAGE_REM)
# Posterior channels use 9.0 as a missing sentinel; genuine probabilities are <= 1.
PROBABILITY_SENTINEL = 1.0

METADATA_FEATURES = ["age", "sex_female", "race_unavail",
                     "rec_year", "followup_avail", "site_position"]
PHYSIOLOGY_FEATURES = [
    "rem_fraction",
    "stage_transition_persistence",
    "stage_transition_wake_to_n1",
    "stage_posterior_entropy_mean",
    "rem_posterior_std",
    "arousal_posterior_std",
    "sigma_share_q50",
    "sigma_share_q75",
    "sigma_share_q88",
    "sigma_share_q95",
    "sigma_share_iqr",
    "sigma_share_range80",
    "theta_alpha_ratio_q88",
    "dfa_n3",
]
FEATURE_NAMES = METADATA_FEATURES + PHYSIOLOGY_FEATURES

# Preference order for the analysed derivation.  Central first because the
# sigma-band features describe spindle activity, which is maximal there;
# frontal and occipital are fallbacks for montages that omit central leads.
# The organizers' channel table, shipped at the repository root.  Resolving
# through it is what makes an unseen site's montage legible; see canonical_map.
DEFAULT_CHANNEL_TABLE = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "channel_table.csv")

DERIVATION_PREFERENCE = [
    ("c3", "m2"), ("c4", "m1"),
    ("f3", "m2"), ("f4", "m1"),
    ("o1", "m2"), ("o2", "m1"),
]


def _clean(label):
    """Lower-case, unify separators, drop noise -- mirrors the organizers' rule."""
    text = str(label).lower().strip()
    text = text.replace("_pds", "").replace("_eg", "")
    text = text.replace(":", "-").replace("/", "-")
    return text


_alias_cache = {}


def canonical_map(channel_table_path):
    """alias -> canonical name, from the organizers' channel_table.csv.

    This is the file the organizers ship precisely because montage naming is not
    standardised, and it is what makes an unseen site's channels legible.  It
    matters more than it looks: in the released I0004 recordings five of ten use
    the old ``A1``/``A2`` mastoid naming and one ships ``C3-A2`` pre-referenced.
    Matching on ``M1``/``M2`` alone silently loses half that site.
    """
    if channel_table_path in _alias_cache:
        return _alias_cache[channel_table_path]
    mapping = {}
    try:
        import csv
        with open(channel_table_path, newline="") as handle:
            for row in csv.DictReader(handle):
                raw = row.get("Channel_Names")
                if not raw:
                    continue
                aliases = [a.strip().replace("'", "").replace('"', "")
                           for a in str(raw).split(";")]
                aliases = [a for a in aliases if a]
                if not aliases:
                    continue
                canonical = _clean(aliases[0])
                for alias in aliases:
                    mapping[_clean(alias)] = canonical
    except Exception:
        mapping = {}
    _alias_cache[channel_table_path] = mapping
    return mapping


def select_derivation(channels, channel_table_path=DEFAULT_CHANNEL_TABLE):
    """Return (signal, sampling_rate, name) for the best available derivation.

    ``channels`` maps raw label -> (array, sampling_rate).  A derivation is used
    directly if the montage already provides it (``C3-M2``, ``C3-A2``, ``C3:M2``
    all resolve to the same canonical name), and constructed by subtraction when
    the montage ships unreferenced electrodes (``C3`` and ``M2``, or ``C3`` and
    ``A2``).  Returns (None, None, None) when no derivation can be formed.
    """
    aliases = canonical_map(channel_table_path) if channel_table_path else {}

    lookup = {}
    for name, value in channels.items():
        cleaned = _clean(name)
        for key in {cleaned, aliases.get(cleaned, cleaned)}:
            lookup.setdefault(key, value)

    for active, reference in DERIVATION_PREFERENCE:
        derivation = f"{active}-{reference}"
        direct = lookup.get(derivation) or lookup.get(active + reference)
        if direct is not None:
            signal, rate = direct
            if signal is not None and len(signal) > 0:
                return np.asarray(signal, float), float(rate), derivation
        first, second = lookup.get(active), lookup.get(reference)
        if first is not None and second is not None:
            (a, rate_a), (b, rate_b) = first, second
            if a is None or b is None or rate_a != rate_b:
                continue
            n = min(len(a), len(b))
            if n > 0:
                return np.asarray(a[:n], float) - np.asarray(b[:n], float), float(rate_a), \
                       f"{derivation}(constructed)"
    return None, None, None


def _resample(signal, source_hz, target_hz=ANALYSIS_HZ):
    if abs(source_hz - target_hz) < 1e-6:
        return signal
    n_target = int(round(len(signal) * target_hz / source_hz))
    if n_target < 2:
        return np.empty(0)
    source_t = np.arange(len(signal)) / source_hz
    target_t = np.arange(n_target) / target_hz
    return np.interp(target_t, source_t, signal)


def band_shares(signal, sampling_hz):
    """Per-epoch relative band power.  Returns (n_epochs, n_bands) plus names.

    Each entry is the band's share of 0.5-30 Hz power in that epoch, so the
    result is invariant to any per-record amplitude scaling.
    """
    from scipy.signal import welch

    signal = _resample(signal, sampling_hz)
    samples = int(round(EPOCH_SECONDS * ANALYSIS_HZ))
    n_epochs = len(signal) // samples
    names = list(BANDS)
    if n_epochs == 0:
        return np.empty((0, len(names))), names

    epochs = signal[:n_epochs * samples].reshape(n_epochs, samples)
    frequency, power = welch(epochs, fs=ANALYSIS_HZ, nperseg=int(4 * ANALYSIS_HZ),
                             noverlap=int(2 * ANALYSIS_HZ), axis=-1)
    total_mask = (frequency >= TOTAL_BAND[0]) & (frequency < TOTAL_BAND[1])
    total = np.trapezoid(power[:, total_mask], frequency[total_mask], axis=-1)

    out = np.full((n_epochs, len(names)), np.nan)
    for j, name in enumerate(names):
        lo, hi = BANDS[name]
        mask = (frequency >= lo) & (frequency < hi)
        band = np.trapezoid(power[:, mask], frequency[mask], axis=-1)
        with np.errstate(invalid="ignore", divide="ignore"):
            out[:, j] = np.where(total > 0, band / total, np.nan)
    # An epoch that is flat, railed or otherwise degenerate produces a
    # non-finite share; drop it rather than let it define a quantile.
    out[~np.isfinite(out).all(axis=1)] = np.nan
    return out, names


def detrended_fluctuation(signal, scales=(4, 8, 16, 32, 64, 128, 256)):
    """DFA scaling exponent (Peng et al.).  NaN when the series is too short."""
    signal = np.asarray(signal, float)
    signal = signal[np.isfinite(signal)]
    if len(signal) < max(scales) * 2:
        scales = tuple(s for s in scales if s * 2 <= len(signal))
    if len(scales) < 3:
        return np.nan
    walk = np.cumsum(signal - signal.mean())
    fluctuations = []
    for scale in scales:
        n_windows = len(walk) // scale
        if n_windows < 2:
            fluctuations.append(np.nan)
            continue
        windows = walk[:n_windows * scale].reshape(n_windows, scale)
        t = np.arange(scale)
        residuals = []
        for window in windows:
            slope, intercept = np.polyfit(t, window, 1)
            residuals.append(np.mean((window - (slope * t + intercept)) ** 2))
        fluctuations.append(np.sqrt(np.mean(residuals)))
    fluctuations = np.asarray(fluctuations, float)
    ok = np.isfinite(fluctuations) & (fluctuations > 0)
    if ok.sum() < 3:
        return np.nan
    coefficients = np.polyfit(np.log(np.asarray(scales)[ok]), np.log(fluctuations[ok]), 1)
    return float(coefficients[0])


def _epoch_stages(annotations):
    """Per-epoch CAISR stage codes, or None."""
    entry = annotations.get("stage_caisr")
    if entry is None:
        return None
    stages = np.asarray(entry[0], float)
    return stages if len(stages) else None


def _posterior_matrix(annotations):
    """(n_epochs, 5) stage posteriors with the sentinel masked out, or None."""
    keys = ["caisr_prob_w", "caisr_prob_r", "caisr_prob_n1",
            "caisr_prob_n2", "caisr_prob_n3"]
    if not all(k in annotations for k in keys):
        return None
    columns = [np.asarray(annotations[k][0], float) for k in keys]
    n = min(len(c) for c in columns)
    if n == 0:
        return None
    matrix = np.column_stack([c[:n] for c in columns])
    matrix[matrix > PROBABILITY_SENTINEL] = np.nan
    return matrix


def stage_features(annotations):
    """Architecture and posterior summaries.  NaN where CAISR is unavailable."""
    out = {name: np.nan for name in (
        "rem_fraction", "stage_transition_persistence", "stage_transition_wake_to_n1",
        "stage_posterior_entropy_mean", "rem_posterior_std", "arousal_posterior_std")}

    stages = _epoch_stages(annotations)
    if stages is not None:
        scored = stages[np.isin(stages, list(STAGE_NAMES))]
        asleep = np.isin(scored, SLEEP_STAGES)
        if asleep.sum() > 0:
            out["rem_fraction"] = float((scored == STAGE_REM).sum() / asleep.sum())
        if len(scored) > 1:
            source, target = scored[:-1], scored[1:]
            out["stage_transition_persistence"] = float((source == target).mean())
            from_wake = source == STAGE_WAKE
            if from_wake.sum() > 0:
                out["stage_transition_wake_to_n1"] = float(
                    ((source == STAGE_WAKE) & (target == STAGE_N1)).sum() / from_wake.sum())

    posterior = _posterior_matrix(annotations)
    if posterior is not None:
        valid = np.isfinite(posterior).all(axis=1)
        if valid.sum() > 1:
            block = posterior[valid]
            with np.errstate(divide="ignore", invalid="ignore"):
                entropy = -np.sum(np.where(block > 0, block * np.log(block), 0.0), axis=1)
            out["stage_posterior_entropy_mean"] = float(np.mean(entropy))
            out["rem_posterior_std"] = float(np.std(block[:, 1]))

    arousal = annotations.get("caisr_prob_arous")
    if arousal is not None:
        values = np.asarray(arousal[0], float)
        values = values[np.isfinite(values) & (values <= PROBABILITY_SENTINEL)]
        if len(values) > 1:
            out["arousal_posterior_std"] = float(np.std(values))
    return out


def spectral_features(channels, annotations, channel_table_path=DEFAULT_CHANNEL_TABLE):
    """Sigma-share distribution and theta/alpha ratio over sleep epochs."""
    names = ["sigma_share_q50", "sigma_share_q75", "sigma_share_q88", "sigma_share_q95",
             "sigma_share_iqr", "sigma_share_range80", "theta_alpha_ratio_q88", "dfa_n3"]
    out = {name: np.nan for name in names}

    signal, rate, _ = select_derivation(channels, channel_table_path)
    if signal is None or rate is None or not np.isfinite(signal).any():
        return out

    shares, band_names = band_shares(signal, rate)
    if len(shares) == 0:
        return out
    index = {name: j for j, name in enumerate(band_names)}

    stages = _epoch_stages(annotations)
    if stages is not None and len(stages) >= len(shares):
        stage_per_epoch = stages[:len(shares)]
    elif stages is not None:
        stage_per_epoch = np.full(len(shares), np.nan)
        stage_per_epoch[:len(stages)] = stages
    else:
        # No staging available: use every epoch rather than emit nothing.
        stage_per_epoch = np.full(len(shares), STAGE_N2)

    asleep = np.isin(stage_per_epoch, SLEEP_STAGES)
    usable = asleep & np.isfinite(shares).all(axis=1)
    if usable.sum() >= 10:
        sigma = shares[usable, index["sigma"]]
        q10, q25, q50, q75, q88, q90, q95 = np.quantile(
            sigma, [0.10, 0.25, 0.50, 0.75, 0.88, 0.90, 0.95])
        out.update({"sigma_share_q50": float(q50), "sigma_share_q75": float(q75),
                    "sigma_share_q88": float(q88), "sigma_share_q95": float(q95),
                    "sigma_share_iqr": float(q75 - q25),
                    "sigma_share_range80": float(q90 - q10)})
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = shares[usable, index["theta"]] / shares[usable, index["alpha"]]
        ratio = ratio[np.isfinite(ratio)]
        if len(ratio) >= 10:
            out["theta_alpha_ratio_q88"] = float(np.quantile(ratio, 0.88))

    n3 = (stage_per_epoch == STAGE_N3) & np.isfinite(shares).all(axis=1)
    if n3.sum() >= 10:
        # DFA on the per-epoch delta-share series during N3: a long-range
        # correlation measure of how slow-wave activity fluctuates overnight.
        out["dfa_n3"] = detrended_fluctuation(shares[n3, index["delta"]])
    return out


def night_features(channels, annotations, channel_table_path=DEFAULT_CHANNEL_TABLE):
    """All fourteen physiological columns for one record."""
    out = {}
    out.update(stage_features(annotations))
    out.update(spectral_features(channels, annotations, channel_table_path))
    return out
