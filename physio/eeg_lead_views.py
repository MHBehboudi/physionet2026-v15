#!/usr/bin/env python3
"""Hemisphere-preserving and common-mode-resistant EEG lead views."""
from __future__ import annotations

import re

import numpy as np


LEADS = ("F3M2", "F4M1", "C3M2", "C4M1", "O1M2", "O2M1")
LEAD_PATTERN = re.compile(r"/(F3M2|F4M1|C3M2|C4M1|O1M2|O2M1)/")
LATERAL_PAIRS = (("F3M2", "F4M1"), ("C3M2", "C4M1"),
                 ("O1M2", "O2M1"))
REGIONS = {"F": ("F3M2", "F4M1"), "C": ("C3M2", "C4M1"),
           "O": ("O1M2", "O2M1")}


def lead_groups(names):
    groups = {}
    for column, name in enumerate(np.asarray(names).astype(str)):
        match = LEAD_PATTERN.search(name)
        if match is None:
            continue
        lead = match.group(1)
        neutral = LEAD_PATTERN.sub("/{LEAD}/", name, count=1)
        groups.setdefault(neutral, {})[lead] = column
    return groups


def _mean(stack):
    count = np.isfinite(stack).sum(axis=2)
    return np.divide(np.nansum(stack, axis=2), count,
                     out=np.full(count.shape, np.nan), where=count > 0)


def _contrast(a, b, normalized):
    finite = np.isfinite(a) & np.isfinite(b)
    output = np.full(a.shape, np.nan, float)
    if normalized:
        denominator = np.abs(a) + np.abs(b)
        regular = finite & (denominator > 1e-8)
        output[regular] = (a[regular] - b[regular]) / denominator[regular]
        output[finite & ~regular] = 0.0
    else:
        output[finite] = a[finite] - b[finite]
    return output


def lateral_contrasts(X, names, normalized=True):
    """Concatenate left-minus-right homologues within F, C, and O."""
    X, groups = np.asarray(X, float), lead_groups(names)
    blocks, output_names = [], []
    for left, right in LATERAL_PAIRS:
        eligible = [(neutral, mapping) for neutral, mapping in sorted(groups.items())
                    if left in mapping and right in mapping]
        a = np.stack([X[:, mapping[left]] for _, mapping in eligible], axis=1)
        b = np.stack([X[:, mapping[right]] for _, mapping in eligible], axis=1)
        blocks.append(_contrast(a, b, normalized))
        suffix = "normalized_lateral" if normalized else "lateral"
        output_names.extend(neutral.replace("{LEAD}", f"{left}-{right}") +
                            f"/{suffix}" for neutral, _ in eligible)
    return np.hstack(blocks).astype(np.float32), np.asarray(output_names, dtype="U200")


def topographic_contrasts(X, names, normalized=True):
    """Contrasts of bilateral regional summaries: C-O and F-O."""
    X, groups = np.asarray(X, float), lead_groups(names)
    eligible = [(neutral, mapping) for neutral, mapping in sorted(groups.items())
                if all(lead in mapping for lead in LEADS)]
    regional = {}
    for region, leads in REGIONS.items():
        stack = np.stack([
            np.stack([X[:, mapping[lead]] for lead in leads], axis=1)
            for _, mapping in eligible], axis=1)
        regional[region] = _mean(stack)
    blocks, output_names = [], []
    suffix = "normalized_topography" if normalized else "topography"
    for left, right in (("C", "O"), ("F", "O")):
        blocks.append(_contrast(regional[left], regional[right], normalized))
        output_names.extend(neutral.replace("{LEAD}", f"{left}-{right}") +
                            f"/{suffix}" for neutral, _ in eligible)
    return np.hstack(blocks).astype(np.float32), np.asarray(output_names, dtype="U200")


def selftest():
    names = []
    for lead in LEADS:
        names.extend((f"sig5/n2/{lead}/delta/q50",
                      f"sig5shape/n2/{lead}/kurt/q90"))
    X = np.arange(24, dtype=float).reshape(2, 12)
    lateral, lateral_names = lateral_contrasts(X, names)
    topo, topo_names = topographic_contrasts(X, names)
    assert lateral.shape == (2, 6) and len(lateral_names) == 6
    assert topo.shape == (2, 4) and len(topo_names) == 4
    assert np.nanmax(np.abs(lateral)) <= 1 and np.nanmax(np.abs(topo)) <= 1


if __name__ == "__main__":
    selftest()
    print("EEG lead view selftest passed")
