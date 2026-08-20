#!/usr/bin/env python3
"""Hemisphere-preserving five-second EEG signatures.

The established signature averages the two canonical derivations in each
F/C/O region at the five-second token level.  This view deliberately keeps all
six derivations separate so disease-related lateralization and montage-specific
failures remain observable.  It delegates every signal operation and artifact
rule to ``distribution_signature``; only the anatomical pooling changes.
"""
from __future__ import annotations

import numpy as np

import distribution_signature as DS


LEADS = ("f3-m2", "f4-m1", "c3-m2", "c4-m1", "o1-m2", "o2-m1")
LEAD_TOKEN = {lead: lead.replace("-", "").upper() for lead in LEADS}


def feature_names():
    names = []
    for lead in LEADS:
        region = lead[0].upper()
        token = LEAD_TOKEN[lead]
        names.extend(name.replace(f"/{region}/", f"/{token}/", 1)
                     for name in DS.FEATURE_NAMES if f"/{region}/" in name)
    return names


FEATURE_NAMES = feature_names()
supplement_derivations = DS.supplement_derivations


def signature_features(derivations, stages):
    """Compute the fixed schema without left/right regional averaging."""
    output = {}
    derivations = derivations or {}
    for lead in LEADS:
        if lead not in derivations:
            continue
        region = lead[0].upper()
        token = LEAD_TOKEN[lead]
        one = DS.signature_features({lead: derivations[lead]}, stages)
        for name, value in one.items():
            marker = f"/{region}/"
            if marker in name:
                output[name.replace(marker, f"/{token}/", 1)] = value
    return output


def selftest():
    rng = np.random.default_rng(391)
    rate = 128.0
    seconds = 30 * 12
    t = np.arange(int(rate * seconds)) / rate
    signal = (np.sin(2 * np.pi * 2.1 * t) +
              .3 * np.sin(2 * np.pi * 13.2 * t) +
              .03 * rng.standard_normal(len(t)))
    stages = np.tile([2, 1, 4, 5], 3)
    derivation = {"c3-m2": (signal, rate, False)}
    pooled = DS.signature_features(derivation, stages)
    unpooled = signature_features(derivation, stages)
    assert len(FEATURE_NAMES) == 6 * 323 == len(set(FEATURE_NAMES))
    assert unpooled and set(unpooled).issubset(FEATURE_NAMES)
    for name, value in pooled.items():
        if "/C/" in name:
            renamed = name.replace("/C/", "/C3M2/", 1)
            assert np.isclose(value, unpooled[renamed], equal_nan=True)


if __name__ == "__main__":
    selftest()
    print(f"unpooled signature selftest passed: {len(FEATURE_NAMES)} features")
