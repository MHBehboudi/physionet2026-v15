#!/usr/bin/env python
"""Assemble the twenty-column design matrix for one record or one cohort.

All feature code in this entry is our own (see ``night_features.py``).  Nothing
here reads ``Cognitive_Impairment``, ``Time_to_Event``, ``Last_Known_Visit_Date``
or ``Time_to_Last_Visit`` at inference time -- those columns do not exist in the
hidden demographics, and ``assert_no_training_only_columns`` enforces it.

The calendar coordinates are assembled at cohort level because they need the
whole demographics table of the folder being scored, which is exactly what the
organizers hand to ``train_model`` and ``run_model``.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from helper_code import (ALGORITHMIC_ANNOTATIONS_SUBFOLDER, HEADERS,  # noqa: E402
                         PHYSIOLOGICAL_DATA_SUBFOLDER, load_signal_data)
import night_features as nf  # noqa: E402

TRAINING_ONLY_COLUMNS = ("Cognitive_Impairment", "Time_to_Event",
                         "Last_Known_Visit_Date", "Time_to_Last_Visit")

_demographics_cache = {}


def feature_names():
    return list(nf.FEATURE_NAMES)


def assert_no_training_only_columns(names):
    bad = [n for n in names
           if any(c.lower() in str(n).lower() for c in TRAINING_ONLY_COLUMNS)]
    if bad:
        raise RuntimeError(f"training-only columns in the feature list: {bad}")


def _demographics(path):
    if path not in _demographics_cache:
        frame = pd.read_csv(path, dtype={"SessionID": str})
        frame["_key"] = frame["BidsFolder"].astype(str)
        _demographics_cache[path] = frame.set_index("_key")
    return _demographics_cache[path]


def calendar_table(demographics_file):
    """Per-record calendar coordinates, from CreationTime alone.

    Site extremes come from the visible cohort -- the folder being trained on or
    scored -- which is the same convention at train and inference time.
    """
    demo = pd.read_csv(demographics_file, dtype={"SessionID": str})
    stamp = pd.to_datetime(demo["CreationTime"], format="mixed", errors="coerce")
    year = stamp.dt.year + stamp.dt.dayofyear / 366.0
    out = pd.DataFrame({"bids": demo["BidsFolder"].astype(str),
                        "site": demo["SiteID"].astype(str),
                        "rec_year": year.astype(float)})
    low = out.groupby("site")["rec_year"].transform("min")
    high = out.groupby("site")["rec_year"].transform("max")
    span = (high - low).replace(0.0, np.nan)
    out["followup_avail"] = high + 6.0 - out["rec_year"]
    out["site_position"] = ((out["rec_year"] - low) / span).fillna(0.5)
    return out.set_index("bids")


def _load_record(data_folder, site_id, patient_id, session_id):
    """Physiological channels and CAISR annotations as label -> (array, rate)."""
    def read(path):
        if not os.path.exists(path):
            return {}
        arrays, rates = load_signal_data(path)
        return {label: (arrays[label], rates.get(label, np.nan)) for label in arrays}

    physiology = read(os.path.join(
        data_folder, PHYSIOLOGICAL_DATA_SUBFOLDER, site_id,
        f"{patient_id}_ses-{session_id}.edf"))
    annotations = read(os.path.join(
        data_folder, ALGORITHMIC_ANNOTATIONS_SUBFOLDER, site_id,
        f"{patient_id}_ses-{session_id}_caisr_annotations.edf"))
    return physiology, annotations


def _metadata(row):
    def number(value):
        try:
            return float(value)
        except (TypeError, ValueError):
            return np.nan

    sex = str(row.get("Sex", "")).strip().lower()
    race = str(row.get("Race", "")).strip().lower()
    return {
        "age": number(row.get("Age")),
        "sex_female": 1.0 if sex.startswith("f") else (0.0 if sex.startswith("m") else np.nan),
        "race_unavail": 1.0 if race in ("", "nan", "unknown", "not available") else 0.0,
    }


def extract_one(data_folder, record, demographics_file, require_label):
    """Features (and label when present) for one record, or None on failure.

    ``require_label`` must be False at inference: the hidden demographics carry
    no ``Cognitive_Impairment`` column, and demanding one there rejects every
    record, leaving a constant prediction.
    """
    try:
        patient_id = str(record[HEADERS["bids_folder"]])
        site_id = str(record[HEADERS["site_id"]])
        session_id = str(record[HEADERS["session_id"]])

        demo = _demographics(demographics_file)
        if patient_id not in demo.index:
            return None
        row = demo.loc[patient_id]
        if isinstance(row, pd.DataFrame):
            row = row.iloc[0]

        label = np.nan
        if "Cognitive_Impairment" in demo.columns:
            raw = str(row.get("Cognitive_Impairment", "")).strip().lower()
            if raw in ("true", "1", "1.0"):
                label = 1
            elif raw in ("false", "0", "0.0"):
                label = 0
        if require_label and label not in (0, 1):
            return None

        physiology, annotations = _load_record(
            data_folder, site_id, patient_id, session_id)
        values = _metadata(row)
        values.update(nf.night_features(physiology, annotations))

        age = float(values.get("age", np.nan))
        del physiology, annotations
        return values, label, age, site_id, patient_id, session_id
    except Exception:
        return None


def assemble(rows, calendar, names):
    """Stack extracted records into a design matrix, filling calendar columns.

    Absent features become NaN, never zero: zero-filling places a record at a
    real and usually extreme position in feature space, which is how a missing
    modality turns into a confident wrong answer.
    """
    matrix = np.full((len(rows), len(names)), np.nan)
    for i, row in enumerate(rows):
        values = dict(row[0])
        key = str(row[4])
        if key in calendar.index:
            entry = calendar.loc[key]
            if isinstance(entry, pd.DataFrame):
                entry = entry.iloc[0]
            for column in ("rec_year", "followup_avail", "site_position"):
                values[column] = float(entry[column])
        matrix[i] = [values.get(name, np.nan) for name in names]
    return matrix
