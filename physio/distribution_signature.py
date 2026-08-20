#!/usr/bin/env python3
"""Inference-safe five-second EEG distribution signatures.

The existing v37 feature table reduces each 30-second epoch to band shares and
then mostly keeps a night median and IQR.  This module deliberately measures
different information:

* five-second spectral-composition tokens inside each scored epoch;
* stage-conditioned tails relative to the same record's sleep distribution;
* within-epoch spectral variability;
* covariance/effective rank in centred-log-ratio (compositional) coordinates;
* timing and persistence of top-tail slowing and sigma activity; and
* the distribution of five-second waveform kurtosis.

Every normalization is within record and every spectral value is a share of
0.5--30 Hz power.  Consequently amplifier gain cancels, and no training label,
held-cohort statistic, human annotation, or fitted lookup is needed.  The same
``signature_features`` function is suitable for challenge training and hidden
inference.
"""
from __future__ import annotations

import numpy as np

import rich_features as R


TOKEN_SECONDS = 5.0
TOKENS_PER_EPOCH = int(round(R.EPOCH_SECONDS / TOKEN_SECONDS))
MIN_TOKENS = 24                 # two minutes in a stage
EPS = 1e-8

REGIONS = {"F": R.REGIONS["F"], "C": R.REGIONS["C"],
           "O": R.REGIONS["O"]}
STAGES = (("sleep", tuple(R.SLEEP_STAGES)),
          ("n2", (R.STAGE_N2,)), ("n3", (R.STAGE_N3,)),
          ("r", (R.STAGE_REM,)), ("w", (R.STAGE_WAKE,)))
SPECIFIC_STAGES = STAGES[1:]
BANDS = tuple(R.BANDS)
DIST_STATS = ("q10", "q50", "q90", "range80")
GEOMETRY = ("effective_rank", "pc1_fraction", "pc2_fraction",
            "corr_slow_beta", "corr_delta_sigma", "corr_theta_alpha",
            "corr_alpha_sigma", "corr_sigma_beta", "tail_slow_beta",
            "tail_delta_sigma")
DYNAMICS = ("slowing_top_centroid", "sigma_top_centroid",
            "slowing_longest_run", "sigma_longest_run",
            "transition_q50", "transition_q90")


def feature_names() -> list[str]:
    """The fixed output schema, independent of a record's montage."""
    names: list[str] = []
    for stage, _ in STAGES:
        for region in REGIONS:
            for band in BANDS:
                names.extend(f"sig5/{stage}/{region}/{band}/{stat}"
                             for stat in DIST_STATS)
            names.extend(f"sig5shape/{stage}/{region}/log_kurtosis/{stat}"
                         for stat in DIST_STATS)
            names.extend(f"sig5index/{stage}/{region}/slowing/{stat}"
                         for stat in DIST_STATS)
    for stage, _ in SPECIFIC_STAGES:
        for region in REGIONS:
            for band in BANDS:
                names.extend((f"sig5tail/{stage}/{region}/{band}/low",
                              f"sig5tail/{stage}/{region}/{band}/high"))
                names.extend((f"sig5within/{stage}/{region}/{band}/range_q50",
                              f"sig5within/{stage}/{region}/{band}/range_q90"))
            names.extend(f"sig5geom/{stage}/{region}/{name}" for name in GEOMETRY)
            names.extend(f"sig5dyn/{stage}/{region}/{name}" for name in DYNAMICS)
    for region in REGIONS:
        names.extend((f"sig5qc/{region}/finite_fraction",
                      f"sig5qc/{region}/artifact_fraction",
                      f"sig5qc/{region}/n_tokens"))
    return names


FEATURE_NAMES = feature_names()


def supplement_derivations(derivations, physiology):
    """Fill missing scalp routes from average/reference EEG channels.

    Some S0001 nights expose ``c3-avg``/``f3-avg`` rather than a mastoid
    derivation.  Treating these as absent would erase an entire institution.
    Existing standard derivations always win; this fallback only assigns a
    same-electrode average/reference channel to the corresponding regional slot.
    Relative spectra and CLR geometry do not depend on the absolute reference
    level, although provenance should still be audited separately.
    """
    out = dict(derivations or {})
    allowed_references = {"avg", "av", "ref", "reference", "m1", "m2",
                          "a1", "a2", "le", "re"}

    def parts(label):
        text = str(label).strip().lower().replace("_", "-").replace(" ", "")
        while "--" in text:
            text = text.replace("--", "-")
        if text.startswith("eeg"):
            text = text[3:].lstrip("-")
        return text.split("-")

    candidates = []
    for label, entry in (physiology or {}).items():
        p = parts(label)
        if not p or p[0] not in {"f3", "f4", "c3", "c4", "o1", "o2"}:
            continue
        if len(p) > 1 and p[1] not in allowed_references:
            continue
        try:
            signal, rate = entry
        except (TypeError, ValueError):
            continue
        if signal is None or not len(signal) or not np.isfinite(rate):
            continue
        # Average/reference channels precede bare channels, then lexical order.
        preference = 0 if len(p) > 1 and p[1] in {"avg", "av", "ref", "reference"} else 1
        candidates.append((preference, str(label), p[0], signal, float(rate)))
    for active, reference in R.DERIVATIONS:
        name = f"{active}-{reference}"
        if name in out:
            continue
        matches = sorted(item for item in candidates if item[2] == active)
        if matches:
            _, _, _, signal, rate = matches[0]
            out[name] = (np.asarray(signal, float), rate, True)
    return out


def _four(values: np.ndarray) -> dict[str, float]:
    values = np.asarray(values, float)
    values = values[np.isfinite(values)]
    if values.size < MIN_TOKENS:
        return {}
    q10, q50, q90 = np.percentile(values, (10, 50, 90))
    return {"q10": float(q10), "q50": float(q50), "q90": float(q90),
            "range80": float(q90 - q10)}


def _tokenize(signal: np.ndarray, rate: float) -> dict[str, np.ndarray] | None:
    """Five-second relative spectra and waveform shape for one derivation."""
    if not np.isfinite(rate) or rate <= 2 * R.TOTAL_BAND[1]:
        return None
    # Reuse the entry's deterministic resampling convention.  A common analysis
    # rate makes regional pooling align exactly even when source EDF rates differ.
    x = R._resample(np.asarray(signal, float), float(rate), R.ANALYSIS_HZ)
    width = int(round(TOKEN_SECONDS * R.ANALYSIS_HZ))
    n = len(x) // width
    if n < MIN_TOKENS:
        return None
    x = np.asarray(x[:n * width], np.float32)
    frequency = np.fft.rfftfreq(width, 1.0 / R.ANALYSIS_HZ)
    inside = (frequency >= R.TOTAL_BAND[0]) & (frequency < R.TOTAL_BAND[1])
    masks = [(frequency >= lo) & (frequency < hi)
             for lo, hi in R.BANDS.values()]
    window = np.hanning(width).astype(np.float32)

    shares = np.full((n, len(BANDS)), np.nan, np.float32)
    log_total = np.full(n, np.nan, np.float32)
    log_kurtosis = np.full(n, np.nan, np.float32)
    zero_fraction = np.full(n, 1.0, np.float32)
    finite_fraction = np.zeros(n, np.float32)

    # Chunking caps the temporary complex FFT matrix at a few MB per worker.
    for start in range(0, n, 512):
        stop = min(start + 512, n)
        block = x[start * width:stop * width].reshape(stop - start, width)
        finite = np.isfinite(block)
        finite_fraction[start:stop] = finite.mean(axis=1)
        zero_fraction[start:stop] = (block == 0).mean(axis=1)
        safe = np.where(finite, block, 0.0)
        centred = safe - safe.mean(axis=1, keepdims=True)
        with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
            m2 = np.mean(centred * centred, axis=1)
            m4 = np.mean((centred * centred) ** 2, axis=1)
            kurt = m4 / np.where(m2 > EPS, m2 * m2, np.nan)
            log_kurtosis[start:stop] = np.log10(np.clip(kurt, EPS, None))
        spectrum = np.abs(np.fft.rfft(centred * window, axis=1)) ** 2
        total = spectrum[:, inside].sum(axis=1)
        log_total[start:stop] = np.log(np.where(total > 0, total, np.nan))
        for j, take in enumerate(masks):
            power = spectrum[:, take].sum(axis=1)
            shares[start:stop, j] = np.divide(
                power, total, out=np.full(total.shape, np.nan, float), where=total > 0)

    # Reject dropout and extreme total-power tokens for the spectrum.  The
    # waveform-kurtosis series is retained unless the token itself is invalid:
    # its tail is a target measurement, not something to screen away.
    valid = ((finite_fraction >= .9) & (zero_fraction <= .1)
             & np.isfinite(log_total) & np.isfinite(shares).all(axis=1))
    if valid.sum() >= MIN_TOKENS:
        med = np.median(log_total[valid])
        q25, q75 = np.percentile(log_total[valid], (25, 75))
        scale = max(float(q75 - q25), .1)
        valid &= np.abs(log_total - med) <= 8.0 * scale
    shares[~valid] = np.nan
    shape_valid = ((finite_fraction >= .9) & (zero_fraction <= .1)
                   & np.isfinite(log_kurtosis))
    log_kurtosis[~shape_valid] = np.nan
    return {"shares": shares, "log_kurtosis": log_kurtosis,
            "valid": valid.astype(float)}


def _pool_region(tokens: dict[str, dict[str, np.ndarray]], members: list[str]):
    present = [tokens[name] for name in members if name in tokens]
    if not present:
        return None
    n = min(len(item["shares"]) for item in present)
    def finite_mean(stack):
        stack = np.asarray(stack, float)
        count = np.isfinite(stack).sum(axis=0)
        return np.divide(np.nansum(stack, axis=0), count,
                         out=np.full(count.shape, np.nan, float), where=count > 0)

    shares = finite_mean(np.stack([item["shares"][:n] for item in present]))
    shape = finite_mean(np.stack([item["log_kurtosis"][:n]
                                  for item in present]))
    validity = finite_mean(np.stack([item["valid"][:n] for item in present]))
    return shares, shape, validity


def _longest_run(flag: np.ndarray) -> float:
    flag = np.asarray(flag, bool)
    if not flag.any():
        return 0.0
    padded = np.r_[False, flag, False]
    edges = np.diff(padded.astype(np.int8))
    starts = np.flatnonzero(edges == 1)
    stops = np.flatnonzero(edges == -1)
    return float(np.max(stops - starts) / max(flag.sum(), 1))


def _geometry(block: np.ndarray) -> dict[str, float]:
    """Shape of the six-band compositional cloud for one stage."""
    block = np.asarray(block, float)
    good = np.isfinite(block).all(axis=1) & (block > 0).all(axis=1)
    block = block[good]
    if len(block) < MIN_TOKENS:
        return {}
    clr = np.log(np.clip(block, EPS, None))
    clr -= clr.mean(axis=1, keepdims=True)
    cov = np.cov(clr, rowvar=False)
    eigen = np.linalg.eigvalsh(cov)
    eigen = np.clip(eigen, 0, None)[::-1]
    total = eigen.sum()
    out: dict[str, float] = {}
    if total > EPS:
        p = eigen[eigen > total * 1e-10] / total
        out["effective_rank"] = float(np.exp(-np.sum(p * np.log(p))))
        out["pc1_fraction"] = float(eigen[0] / total)
        out["pc2_fraction"] = float(eigen[1] / total) if len(eigen) > 1 else 0.0

    index = {name: i for i, name in enumerate(BANDS)}
    for a, b in (("slow", "beta"), ("delta", "sigma"),
                 ("theta", "alpha"), ("alpha", "sigma"),
                 ("sigma", "beta")):
        va, vb = clr[:, index[a]], clr[:, index[b]]
        if np.std(va) > EPS and np.std(vb) > EPS:
            out[f"corr_{a}_{b}"] = float(np.corrcoef(va, vb)[0, 1])
    for a, b in (("slow", "beta"), ("delta", "sigma")):
        va, vb = clr[:, index[a]], clr[:, index[b]]
        qa, qb = np.percentile(va, 80), np.percentile(vb, 80)
        # Divide by the marginal tail mass so independence is approximately .2.
        out[f"tail_{a}_{b}"] = float(np.mean((va >= qa) & (vb >= qb)) / .2)
    return out


def _stage_dynamics(shares: np.ndarray, stage_mask: np.ndarray,
                    slowing: np.ndarray) -> dict[str, float]:
    rows = stage_mask & np.isfinite(slowing) & np.isfinite(shares).all(axis=1)
    if rows.sum() < MIN_TOKENS:
        return {}
    out: dict[str, float] = {}
    position = np.linspace(0.0, 1.0, len(rows))
    sigma = shares[:, BANDS.index("sigma")]
    for label, values in (("slowing", slowing), ("sigma", sigma)):
        v = values[rows]
        threshold = np.percentile(v, 90)
        hit = rows & np.isfinite(values) & (values >= threshold)
        if hit.any():
            out[f"{label}_top_centroid"] = float(np.mean(position[hit]))
            out[f"{label}_longest_run"] = _longest_run(hit)

    # Adjacent five-second changes, excluding 30-second and stage boundaries.
    finite = np.isfinite(shares).all(axis=1) & (shares > 0).all(axis=1)
    clr = np.full(shares.shape, np.nan, float)
    if finite.any():
        values = np.log(np.clip(shares[finite], EPS, None))
        clr[finite] = values - values.mean(axis=1, keepdims=True)
    adjacent = (np.arange(1, len(rows)) % TOKENS_PER_EPOCH != 0)
    adjacent &= rows[1:] & rows[:-1] & finite[1:] & finite[:-1]
    if adjacent.sum() >= MIN_TOKENS // 2:
        distance = np.mean(np.abs(clr[1:] - clr[:-1]), axis=1)[adjacent]
        out["transition_q50"] = float(np.percentile(distance, 50))
        out["transition_q90"] = float(np.percentile(distance, 90))
    return out


def signature_features(derivations, stages) -> dict[str, float]:
    """Compute the fixed five-second signature for one challenge record."""
    out: dict[str, float] = {}
    if not derivations:
        return out
    tokens = {}
    needed = {name for members in REGIONS.values() for name in members}
    for name, (signal, rate, _constructed) in derivations.items():
        if name in needed:
            value = _tokenize(signal, rate)
            if value is not None:
                tokens[name] = value
    if not tokens:
        return out

    stage_array = (np.repeat(np.asarray(stages), TOKENS_PER_EPOCH)
                   if stages is not None and len(stages) >= 4 else None)
    for region, members in REGIONS.items():
        pooled = _pool_region(tokens, members)
        if pooled is None:
            continue
        shares, shape, validity = pooled
        n = min(len(shares), len(stage_array)) if stage_array is not None else len(shares)
        shares, shape, validity = shares[:n], shape[:n], validity[:n]
        token_stage = stage_array[:n] if stage_array is not None else None
        finite_rows = np.isfinite(shares).all(axis=1)
        out[f"sig5qc/{region}/finite_fraction"] = float(np.mean(finite_rows))
        out[f"sig5qc/{region}/artifact_fraction"] = float(np.mean(validity < .5))
        out[f"sig5qc/{region}/n_tokens"] = float(n)

        sleep_mask = (np.isin(token_stage, R.SLEEP_STAGES) & finite_rows
                      if token_stage is not None else finite_rows.copy())
        sleep_thresholds = {}
        if sleep_mask.sum() >= MIN_TOKENS:
            for j, band in enumerate(BANDS):
                sleep_thresholds[band] = np.percentile(
                    shares[sleep_mask, j], (10, 90))

        slowing = np.log((shares[:, BANDS.index("slow")] +
                          shares[:, BANDS.index("delta")] + EPS) /
                         (shares[:, BANDS.index("alpha")] +
                          shares[:, BANDS.index("sigma")] +
                          shares[:, BANDS.index("beta")] + EPS))

        for stage, codes in STAGES:
            if token_stage is None:
                mask = finite_rows.copy() if stage == "sleep" else np.zeros(n, bool)
                shape_mask = np.isfinite(shape) if stage == "sleep" else np.zeros(n, bool)
            else:
                mask = np.isin(token_stage, codes) & finite_rows
                shape_mask = np.isin(token_stage, codes)
            if mask.sum() < MIN_TOKENS:
                continue
            for j, band in enumerate(BANDS):
                for stat, value in _four(shares[mask, j]).items():
                    out[f"sig5/{stage}/{region}/{band}/{stat}"] = value
            for stat, value in _four(shape[shape_mask]).items():
                out[f"sig5shape/{stage}/{region}/log_kurtosis/{stat}"] = value
            for stat, value in _four(slowing[mask]).items():
                out[f"sig5index/{stage}/{region}/slowing/{stat}"] = value

            if stage == "sleep":
                continue
            for j, band in enumerate(BANDS):
                if band in sleep_thresholds:
                    lo, hi = sleep_thresholds[band]
                    values = shares[mask, j]
                    out[f"sig5tail/{stage}/{region}/{band}/low"] = float(
                        np.mean(values <= lo))
                    out[f"sig5tail/{stage}/{region}/{band}/high"] = float(
                        np.mean(values >= hi))

                # Range of six sub-tokens inside each 30-second scored epoch.
                complete = (n // TOKENS_PER_EPOCH) * TOKENS_PER_EPOCH
                if complete:
                    epoch_values = shares[:complete, j].reshape(-1, TOKENS_PER_EPOCH)
                    epoch_stage = token_stage[:complete:TOKENS_PER_EPOCH]
                    enough = np.isfinite(epoch_values).sum(axis=1) >= TOKENS_PER_EPOCH - 1
                    take = np.isin(epoch_stage, codes) & enough
                    if take.sum() >= max(4, MIN_TOKENS // TOKENS_PER_EPOCH):
                        within = (np.nanmax(epoch_values[take], axis=1) -
                                  np.nanmin(epoch_values[take], axis=1))
                        out[f"sig5within/{stage}/{region}/{band}/range_q50"] = float(
                            np.percentile(within, 50))
                        out[f"sig5within/{stage}/{region}/{band}/range_q90"] = float(
                            np.percentile(within, 90))

            for name, value in _geometry(shares[mask]).items():
                out[f"sig5geom/{stage}/{region}/{name}"] = value
            for name, value in _stage_dynamics(shares, mask, slowing).items():
                out[f"sig5dyn/{stage}/{region}/{name}"] = value
    return out


def selftest() -> None:
    """Known-answer checks for gain invariance and schema stability."""
    rng = np.random.default_rng(39)
    rate = 128.0
    seconds = 30 * 80
    t = np.arange(int(rate * seconds)) / rate
    signal = (np.sin(2 * np.pi * 2.2 * t) +
              .4 * np.sin(2 * np.pi * 13.5 * t) + .05 * rng.standard_normal(len(t)))
    stages = np.tile([R.STAGE_N2, R.STAGE_N3, R.STAGE_REM, R.STAGE_WAKE], 20)
    deriv = {"c3-m2": (signal, rate, False)}
    fallback = supplement_derivations({}, {"C3-AVG": (signal, rate)})
    assert "c3-m2" in fallback
    a = signature_features(deriv, stages)
    b = signature_features({"c3-m2": (1000 * signal, rate, False)}, stages)
    common = sorted(set(a) & set(b))
    assert common and set(a).issubset(FEATURE_NAMES)
    assert np.allclose([a[k] for k in common], [b[k] for k in common],
                       rtol=2e-4, atol=2e-4, equal_nan=True)
    assert len(FEATURE_NAMES) == len(set(FEATURE_NAMES))


if __name__ == "__main__":
    selftest()
    print(f"distribution signature selftest passed: {len(FEATURE_NAMES)} features")
