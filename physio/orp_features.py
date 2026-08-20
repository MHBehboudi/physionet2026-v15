#!/usr/bin/env python
"""Odds-Ratio-Product analogue: continuous sleep depth at 3-second resolution.

Why this family and not another. Three of the four things the CinC abstract
corpus reports as missing here turned out to be present already under different
names -- transitions are ``arch/t_*``, cycles are ``arch/n_rem_periods``,
fragmentation is ``arch/persistence``. ORP is the one that is genuinely absent,
and it is the one with the right mechanical profile for this dataset:

* **Three-second resolution.** Every feature in the current table is computed on
  30-second epochs. The cache audit measured that night-level averaging destroys
  88% of the variance, and the columns that carry weight here are dispersions and
  quantiles rather than means. ORP is defined on 3-second sub-epochs, so it sees
  gradation *within* a scored epoch that a 30-second feature cannot represent.
* **Within-record decile ranking.** Younes' construction ranks band power into
  deciles before combining. Ranking inside the record cancels amplifier gain,
  electrode impedance and ADC span exactly the way a band *share* does -- which
  is the property this project has repeatedly measured as deciding whether a
  family transfers to a new institution.
* **It varies inside a stage.** Discrete staging calls an epoch N2 or not; ORP
  says how deeply N2. That gradation is what the published work associates with
  outcome, and it is information the 656 stage-conditioned columns discard by
  construction, since they condition *on* the stage label.

Deviation from the published method, stated plainly: the original ORP maps a
four-digit decile code through a lookup table built from a reference population,
which is not public. Nothing here reconstructs or approximates that table. This
computes the decile codes themselves and summarises their distribution, which is
the part of the mechanism that does not depend on their proprietary mapping. It
is therefore an ORP-*analogue*, and is named as one.

No fitted component, no lookup, no training-only column: every quantity is a
function of one record's own signal and its CAISR staging, so training and
inference compute the identical thing.
"""
from __future__ import annotations

import numpy as np

import rich_features as R

# Younes' four bands, in Hz.
ORP_BANDS = ((0.33, 2.67), (2.67, 6.67), (6.67, 20.0), (20.0, 33.33))
SUB_SECONDS = 3.0
N_DECILES = 10
MIN_SUB_EPOCHS = 200          # ~10 minutes of signal


def _sub_epoch_power(signal, rate):
    """Power in the four ORP bands for every 3-second sub-epoch.

    Returns ``(power, n_per_epoch)`` where ``power`` is [n_sub, 4]. A plain FFT
    is used rather than Welch: at three seconds there is no room to average
    segments, and the ranking that follows only needs a monotone measure of band
    power, not an unbiased spectral density.
    """
    width = int(round(SUB_SECONDS * rate))
    if width < 16 or len(signal) < width * MIN_SUB_EPOCHS:
        return None, 0
    n_sub = len(signal) // width
    block = np.asarray(signal[:n_sub * width], float).reshape(n_sub, width)
    block = block - block.mean(axis=1, keepdims=True)
    window = np.hanning(width)
    frequency = np.fft.rfftfreq(width, 1.0 / rate)
    masks = [(frequency >= low) & (frequency < high) for low, high in ORP_BANDS]
    power = np.full((n_sub, len(ORP_BANDS)), np.nan, float)
    for start in range(0, n_sub, 256):
        stop = min(start + 256, n_sub)
        spectrum = np.abs(np.fft.rfft(block[start:stop] * window, axis=1)) ** 2
        for j, take in enumerate(masks):
            power[start:stop, j] = spectrum[:, take].sum(axis=1) if take.any() else np.nan
    return power, int(round(R.EPOCH_SECONDS / SUB_SECONDS))


def _deciles(power):
    """Within-record decile rank, 0-9, of each band independently.

    Ranking is what makes this portable, and it is done per record rather than
    per cohort so that inference on a single record from an unseen institution
    computes exactly what training computed.
    """
    out = np.full(power.shape, np.nan)
    for j in range(power.shape[1]):
        column = power[:, j]
        good = np.isfinite(column) & (column > 0)
        if good.sum() < MIN_SUB_EPOCHS:
            continue
        values = np.log(column[good])
        rank = np.argsort(np.argsort(values, kind="mergesort"), kind="mergesort")
        out[good, j] = np.floor(rank / len(values) * N_DECILES).clip(0, N_DECILES - 1)
    return out


def _summarise(name, values, out, minimum=MIN_SUB_EPOCHS):
    values = np.asarray(values, float)
    values = values[np.isfinite(values)]
    if values.size < minimum:
        return
    out[f"orp/{name}_mean"] = float(values.mean())
    out[f"orp/{name}_sd"] = float(values.std())
    out[f"orp/{name}_p10"] = float(np.percentile(values, 10))
    out[f"orp/{name}_p90"] = float(np.percentile(values, 90))


def orp_features(derivations, stages):
    """ORP-analogue block for one record.

    ``derivations`` is ``name -> (signal, rate, constructed)`` as
    ``rich_assemble.resolve_all`` returns it. Central leads are preferred and
    frontal used as fallback, matching where the published work scores ORP.
    """
    out = {}
    if not derivations:
        return out
    # Lower-case comparison: the keys are "c3-m2", not "C3-M2". Matching on the
    # upper-case letter selected nothing and fell through to the whole-montage
    # fallback, which happened to sort to a central lead anyway -- right answer,
    # wrong reason, and it would not have held for a different montage.
    preferred = [n for n in derivations if n.lower().startswith("c")] or \
                [n for n in derivations if n.lower().startswith("f")] or list(derivations)
    name = sorted(preferred)[0]
    signal, rate, _ = derivations[name]

    power, per_epoch = _sub_epoch_power(signal, rate)
    if power is None:
        return out
    deciles = _deciles(power)
    if not np.isfinite(deciles).any():
        return out

    # Depth index: the published combination is proprietary, so this uses the
    # unweighted mean of the slow-band deciles against the fast, which is the
    # direction the construction encodes -- more slow and less fast is deeper.
    depth = (deciles[:, 0] + deciles[:, 1]) / 2.0 - (deciles[:, 2] + deciles[:, 3]) / 2.0
    _summarise("depth", depth, out)
    for j in range(len(ORP_BANDS)):
        _summarise(f"band{j}", deciles[:, j], out)

    # Fraction of sub-epochs in the top decile of the fast bands: the analogue of
    # the arousability index, which is the ORP quantity published work links to
    # outcome most directly.
    good_fast = np.isfinite(deciles[:, 2:]).any(axis=1)
    fast = np.full(len(deciles), np.nan)
    if good_fast.any():
        fast[good_fast] = np.nanmax(deciles[good_fast, 2:], axis=1)
    good = np.isfinite(fast)
    if good.sum() >= MIN_SUB_EPOCHS:
        out["orp/wake_like_fraction"] = float((fast[good] >= N_DECILES - 1).mean())

    # Stage-conditioned depth. This is the part that discrete staging cannot
    # express: how deep the N2 is, not how much N2 there is.
    if stages is not None and len(stages) and per_epoch > 0:
        index = np.arange(len(depth)) // per_epoch
        take = index < len(stages)
        aligned = np.full(len(depth), np.nan)
        aligned[take] = stages[index[take]]
        for label, code in R.STAGE_ORDER:
            _summarise(f"depth_{label}", depth[aligned == code], out, minimum=100)
        # Within-stage dispersion of depth is the gradation itself; a record whose
        # N2 is uniformly shallow differs from one that oscillates through it.
        for label, code in (("n2", R.STAGE_N2), ("n3", R.STAGE_N3)):
            block = depth[aligned == code]
            block = block[np.isfinite(block)]
            if block.size >= 100:
                out[f"orp/range_{label}"] = float(
                    np.percentile(block, 90) - np.percentile(block, 10))
        # Wake-after-sleep-onset depth: hyperarousal shows up here, not in the
        # sleep stages, and it is the quantity the published index is built on.
        wake = depth[aligned == R.STAGE_WAKE]
        asleep = np.flatnonzero(np.isin(aligned, list(R.SLEEP_STAGES)))
        if len(asleep) and np.isfinite(wake).sum() >= 100:
            after = depth[asleep[0]:]
            after_stage = aligned[asleep[0]:]
            _summarise("depth_wake_after_onset",
                       after[after_stage == R.STAGE_WAKE], out, minimum=100)

    # Night-position trend: sleep deepens then lightens, and a flat trajectory is
    # the same homeostatic failure the N3 centroid measures at 30-second scale.
    good = np.isfinite(depth)
    if good.sum() >= MIN_SUB_EPOCHS:
        position = np.linspace(0.0, 1.0, len(depth))[good]
        centred = position - position.mean()
        denominator = float((centred ** 2).sum())
        if denominator > 0:
            out["orp/depth_trend"] = float(
                (centred * (depth[good] - depth[good].mean())).sum() / denominator)
    return out
