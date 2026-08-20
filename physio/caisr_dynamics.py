#!/usr/bin/env python3
"""Inference-safe CAISR uncertainty, fragmentation, and clustering dynamics.

Unlike night-level means, these features retain when uncertainty and arousals
occur, whether they arrive in bursts, and how fragmentation differs by stage.
All inputs are algorithmic annotations shipped for challenge inference.
"""
from __future__ import annotations

import numpy as np

import rich_features as R


STAGES = (("n3", R.STAGE_N3), ("n2", R.STAGE_N2),
          ("n1", R.STAGE_N1), ("r", R.STAGE_REM),
          ("w", R.STAGE_WAKE))
SLEEP_CODES = tuple(R.SLEEP_STAGES)
IEI_STATS = ("q10", "q50", "q90", "cv", "burstiness", "local_variation")
POST_STATS = ("entropy_q50", "entropy_q90", "entropy_iqr",
              "margin_q50", "confidence_q50")
RUN_STATS = ("run_q50_min", "run_q90_min", "run_cv", "runs_per_hour",
             "transition_entropy")


def feature_names():
    names = [f"caisr/arousal/{name}" for name in (
        *IEI_STATS, "cluster_fraction_30s", "cluster_fraction_60s",
        "cluster_fraction_120s", "isolated_fraction_120s", "fano_5m",
        "fano_15m", "fano_30m", "early_late_log_ratio", "centroid")]
    names.extend(f"caisr/arousal_ratio/{name}" for name in
                 ("rem_nrem", "n3_n2", "n1_n2", "wake_n2"))
    for stage, _ in STAGES:
        names.extend(f"caisr/arousal_stage/{stage}/{name}" for name in
                     ("iei_q50", "cluster_fraction_60s", "prob_q50",
                      "prob_q90", "prob_iqr", "prob_high_fraction"))
        names.extend(f"caisr/posterior/{stage}/{name}" for name in POST_STATS)
        names.extend(f"caisr/run/{stage}/{name}" for name in RUN_STATS)
    names.extend(f"caisr/posterior/global/{name}" for name in (
        "entropy_std", "entropy_autocorr1", "entropy_autocorr2",
        "entropy_early_late", "margin_early_late", "transition_entropy_delta",
        "transition_margin_delta", "high_entropy_fraction",
        "high_entropy_longest_run", "stage_entropy_mean_std",
        "stage_entropy_mean_range"))
    return names


FEATURE_NAMES = feature_names()


def _channel(annotations, *keys):
    for key in keys:
        entry = (annotations or {}).get(key)
        if entry is not None:
            try:
                return np.asarray(entry[0], float), float(entry[1])
            except (TypeError, ValueError, IndexError):
                pass
    return None, np.nan


def _quantiles(values):
    values = np.asarray(values, float)
    values = values[np.isfinite(values)]
    if len(values) < 3:
        return {}
    q10, q25, q50, q75, q90 = np.percentile(values, (10, 25, 50, 75, 90))
    mean, std = float(np.mean(values)), float(np.std(values))
    return {"q10": float(q10), "q50": float(q50), "q90": float(q90),
            "iqr": float(q75 - q25), "cv": std / max(abs(mean), 1e-8),
            "burstiness": (std - mean) / max(std + mean, 1e-8)}


def _local_variation(intervals):
    intervals = np.asarray(intervals, float)
    if len(intervals) < 3:
        return np.nan
    a, b = intervals[:-1], intervals[1:]
    return float(3 * np.mean(((a - b) / np.maximum(a + b, 1e-8)) ** 2))


def _cluster_features(times, duration):
    times = np.asarray(times, float)
    if len(times) < 2:
        return {}
    intervals = np.diff(times)
    summary = _quantiles(intervals)
    out = {name: summary[name] for name in ("q10", "q50", "q90", "cv",
                                             "burstiness") if name in summary}
    out["local_variation"] = _local_variation(intervals)
    for seconds in (30, 60, 120):
        out[f"cluster_fraction_{seconds}s"] = float(np.mean(intervals <= seconds))
    previous = np.r_[np.inf, intervals]
    following = np.r_[intervals, np.inf]
    out["isolated_fraction_120s"] = float(np.mean(
        (previous > 120) & (following > 120)))
    for minutes in (5, 15, 30):
        width = minutes * 60.0
        bins = max(int(np.ceil(duration / width)), 1)
        counts = np.histogram(times, bins=np.linspace(0, bins * width, bins + 1))[0]
        if len(counts) >= 4 and counts.mean() > 0:
            out[f"fano_{minutes}m"] = float(np.var(counts) / counts.mean())
    if duration > 0:
        half = duration / 2
        early, late = np.sum(times < half), np.sum(times >= half)
        out["early_late_log_ratio"] = float(np.log((early + .5) / (late + .5)))
        out["centroid"] = float(np.mean(times) / duration)
    return out


def _autocorrelation(values, lag):
    values = np.asarray(values, float)
    valid = np.isfinite(values[:-lag]) & np.isfinite(values[lag:])
    if valid.sum() < 10:
        return np.nan
    a, b = values[:-lag][valid], values[lag:][valid]
    if np.std(a) < 1e-8 or np.std(b) < 1e-8:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])


def _longest_fraction(flag):
    flag = np.asarray(flag, bool)
    if not flag.any():
        return 0.0
    padded = np.r_[False, flag, False]
    change = np.diff(padded.astype(np.int8))
    lengths = np.flatnonzero(change == -1) - np.flatnonzero(change == 1)
    return float(np.max(lengths) / len(flag))


def _run_features(stage, code):
    stage = np.asarray(stage)
    flag = stage == code
    padded = np.r_[False, flag, False]
    change = np.diff(padded.astype(np.int8))
    lengths = np.flatnonzero(change == -1) - np.flatnonzero(change == 1)
    out = {}
    if len(lengths):
        q50, q90 = np.percentile(lengths * .5, (50, 90))
        out["run_q50_min"], out["run_q90_min"] = float(q50), float(q90)
        out["run_cv"] = float(np.std(lengths) / max(np.mean(lengths), 1e-8))
        hours = len(stage) * .5 / 60
        out["runs_per_hour"] = float(len(lengths) / max(hours, 1e-8))
    source = stage[:-1] == code
    if source.sum() >= 5:
        counts = np.asarray([np.sum(source & (stage[1:] == target))
                             for _, target in STAGES], float)
        probability = counts[counts > 0] / max(counts.sum(), 1)
        out["transition_entropy"] = float(
            -np.sum(probability * np.log(probability)) / np.log(len(STAGES)))
    return out


def dynamics_features(annotations):
    out = {}
    stages = R.stage_sequence(annotations)
    stages = np.asarray(stages, float) if stages is not None else np.empty(0)
    scored = np.isin(stages, [code for _, code in STAGES])
    duration = len(stages) * R.EPOCH_SECONDS

    arousal, rate = _channel(annotations, "arousal_caisr")
    event_times = np.empty(0)
    if arousal is not None and np.isfinite(rate) and rate > 0:
        flag = np.asarray(arousal > .5, np.int8)
        onsets = np.flatnonzero((flag == 1) & (np.r_[0, flag[:-1]] == 0))
        event_times = onsets / rate
        epoch = np.floor(event_times / R.EPOCH_SECONDS).astype(int)
        valid = epoch < len(stages)
        event_times, epoch = event_times[valid], epoch[valid]
        sleep = np.isin(stages[epoch], SLEEP_CODES)
        sleep_times = event_times[sleep]
        for name, value in _cluster_features(sleep_times, duration).items():
            out[f"caisr/arousal/{name}"] = value
        rates = {}
        for stage_name, code in STAGES:
            hours = np.sum(stages == code) * R.EPOCH_SECONDS / 3600
            rates[stage_name] = (np.sum(stages[epoch] == code) / hours
                                 if hours >= .1 else np.nan)
            stage_times = event_times[stages[epoch] == code]
            if len(stage_times) >= 3:
                intervals = np.diff(stage_times)
                out[f"caisr/arousal_stage/{stage_name}/iei_q50"] = float(
                    np.median(intervals))
                out[f"caisr/arousal_stage/{stage_name}/cluster_fraction_60s"] = float(
                    np.mean(intervals <= 60))
        nrem_hours = np.sum(np.isin(stages, (1, 2, 3))) * R.EPOCH_SECONDS / 3600
        nrem_rate = np.sum(np.isin(stages[epoch], (1, 2, 3))) / max(nrem_hours, .1)
        comparisons = {"rem_nrem": (rates.get("r"), nrem_rate),
                       "n3_n2": (rates.get("n3"), rates.get("n2")),
                       "n1_n2": (rates.get("n1"), rates.get("n2")),
                       "wake_n2": (rates.get("w"), rates.get("n2"))}
        for name, (a, b) in comparisons.items():
            if np.isfinite(a) and np.isfinite(b):
                out[f"caisr/arousal_ratio/{name}"] = float(
                    np.log((a + .1) / (b + .1)))

    arousal_probability, probability_rate = _channel(
        annotations, "caisr_prob_arous", "caisr_prob_arousal")
    if arousal_probability is not None and np.isfinite(probability_rate):
        width = max(int(round(R.EPOCH_SECONDS * probability_rate)), 1)
        n = min(len(stages), len(arousal_probability) // width)
        if n:
            block = np.array(
                arousal_probability[:n * width].reshape(n, width),
                dtype=float, copy=True)
            block[block > R.SENTINEL] = np.nan
            per_epoch = np.nanmax(block, axis=1)
            for stage_name, code in STAGES:
                values = per_epoch[stages[:n] == code]
                summary = _quantiles(values)
                prefix = f"caisr/arousal_stage/{stage_name}/"
                for source, target in (("q50", "prob_q50"),
                                       ("q90", "prob_q90"),
                                       ("iqr", "prob_iqr")):
                    if source in summary:
                        out[prefix + target] = summary[source]
                finite = values[np.isfinite(values)]
                if len(finite):
                    out[prefix + "prob_high_fraction"] = float(np.mean(finite >= .5))

    posterior = R.posterior_matrix(annotations)
    if posterior is not None and len(stages):
        n = min(len(stages), len(posterior))
        P, stage = np.asarray(posterior[:n], float), stages[:n]
        valid = np.isfinite(P).all(axis=1) & (P >= 0).all(axis=1)
        P[valid] /= np.maximum(P[valid].sum(axis=1, keepdims=True), 1e-12)
        entropy = np.full(n, np.nan)
        confidence = np.full(n, np.nan)
        margin = np.full(n, np.nan)
        entropy[valid] = -np.sum(P[valid] * np.log(np.clip(P[valid], 1e-12, None)),
                                 axis=1) / np.log(P.shape[1])
        ordered = np.sort(P[valid], axis=1)
        confidence[valid] = ordered[:, -1]
        margin[valid] = ordered[:, -1] - ordered[:, -2]
        for stage_name, code in STAGES:
            take = (stage == code) & valid
            es, ms, cs = (_quantiles(values[take])
                          for values in (entropy, margin, confidence))
            prefix = f"caisr/posterior/{stage_name}/"
            mapping = ((es, "q50", "entropy_q50"),
                       (es, "q90", "entropy_q90"),
                       (es, "iqr", "entropy_iqr"),
                       (ms, "q50", "margin_q50"),
                       (cs, "q50", "confidence_q50"))
            for summary, source, target in mapping:
                if source in summary:
                    out[prefix + target] = summary[source]
        finite_entropy = entropy[np.isfinite(entropy)]
        if len(finite_entropy) >= 10:
            out["caisr/posterior/global/entropy_std"] = float(np.std(finite_entropy))
            for lag in (1, 2):
                value = _autocorrelation(entropy, lag)
                if np.isfinite(value):
                    out[f"caisr/posterior/global/entropy_autocorr{lag}"] = value
            half = n // 2
            for values, name in ((entropy, "entropy"), (margin, "margin")):
                a, b = np.nanmean(values[:half]), np.nanmean(values[half:])
                if np.isfinite(a) and np.isfinite(b):
                    out[f"caisr/posterior/global/{name}_early_late"] = float(a - b)
            transition = np.r_[False, stage[1:] != stage[:-1]]
            stable = ~transition & valid
            transition &= valid
            if transition.sum() >= 5 and stable.sum() >= 5:
                out["caisr/posterior/global/transition_entropy_delta"] = float(
                    np.mean(entropy[transition]) - np.mean(entropy[stable]))
                out["caisr/posterior/global/transition_margin_delta"] = float(
                    np.mean(margin[transition]) - np.mean(margin[stable]))
            threshold = np.nanpercentile(entropy, 75)
            high = np.isfinite(entropy) & (entropy >= threshold)
            out["caisr/posterior/global/high_entropy_fraction"] = float(np.mean(high))
            out["caisr/posterior/global/high_entropy_longest_run"] = _longest_fraction(high)
            stage_means = np.asarray([
                np.nanmean(entropy[(stage == code) & valid])
                for _, code in STAGES], float)
            stage_means = stage_means[np.isfinite(stage_means)]
            if len(stage_means) >= 2:
                out["caisr/posterior/global/stage_entropy_mean_std"] = float(
                    np.std(stage_means))
                out["caisr/posterior/global/stage_entropy_mean_range"] = float(
                    np.max(stage_means) - np.min(stage_means))

    if scored.sum() >= 10:
        clean_stage = stages[scored].astype(int)
        for stage_name, code in STAGES:
            for name, value in _run_features(clean_stage, code).items():
                out[f"caisr/run/{stage_name}/{name}"] = value
    return {name: float(value) for name, value in out.items()
            if name in FEATURE_NAMES and np.isfinite(value)}


def selftest():
    rng = np.random.default_rng(393)
    stages = np.tile([5] * 4 + [2] * 12 + [3] * 2 + [4] * 6 + [1] * 8, 8)
    n = len(stages)
    P = np.full((n, 5), .025)
    code_to_column = {5: 0, 4: 1, 3: 2, 2: 3, 1: 4}
    for row, code in enumerate(stages):
        P[row, code_to_column[code]] = .9
    P += rng.normal(0, .005, P.shape)
    P = np.clip(P, 1e-4, None)
    P /= P.sum(axis=1, keepdims=True)
    arousal = np.zeros(n * 60)
    for epoch in range(5, n, 9):
        arousal[epoch * 60:epoch * 60 + 4] = 1
    annotations = {"stage_caisr": (stages, 1 / 30),
                   "arousal_caisr": (arousal, 2.0),
                   "caisr_prob_arous": (.05 + .8 * arousal, 2.0)}
    for column, key in enumerate(("caisr_prob_w", "caisr_prob_r",
                                  "caisr_prob_n1", "caisr_prob_n2",
                                  "caisr_prob_n3")):
        annotations[key] = (P[:, column], 1 / 30)
    features = dynamics_features(annotations)
    assert features and set(features).issubset(FEATURE_NAMES)
    assert len(FEATURE_NAMES) == len(set(FEATURE_NAMES))
    assert all(np.isfinite(list(features.values())))


if __name__ == "__main__":
    selftest()
    print(f"CAISR dynamics selftest passed: {len(FEATURE_NAMES)} features")
