#!/usr/bin/env python
"""End-to-end cross-site sleep-physiology model for the 2026 Challenge.

All fitted state is created by :func:`train_model` from the supplied training
folder.  Inference re-extracts the same features from physiological EDFs,
algorithmic annotation EDFs, and the inference demographics table.  No stored
predictions or inference labels are used.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import RobustScaler, StandardScaler

from helper_code import DEMOGRAPHICS_FILE, HEADERS, find_patients


ROOT = Path(__file__).resolve().parent
for directory in (ROOT, ROOT / "pipeline", ROOT / "physio"):
    value = str(directory)
    if value not in sys.path:
        sys.path.insert(0, value)

from pipeline import features as F  # noqa: E402
import caisr_dynamics as CD  # noqa: E402
import eeg_lead_views as EL  # noqa: E402
import modality_features as MF  # noqa: E402
import orp_features as OF  # noqa: E402
import rich_assemble as RA  # noqa: E402
import rich_features as RF  # noqa: E402
import unpooled_distribution_signature as UDS  # noqa: E402


MODEL_FILE = "model.joblib"
DIAGNOSTICS_FILE = "training_diagnostics.json"
TABPFN_CHECKPOINT = str(ROOT / "pretrained" / "tabpfn" / "model.ckpt")

RICH_COLUMNS = 128
LATERAL_COLUMNS = 32
ORP_COLUMNS = 4
CAISR_COLUMNS = 12
BASE_TABPFN_ESTIMATORS = 4
LATERAL_TABPFN_ESTIMATORS = 16
LATERAL_SEEDS = (3926, 4926, 5926)
CAISR_SEEDS = (2026, 3026, 4026, 5026, 6026)
NUISANCE_PREFIXES = ("qc/", "avail/")
PREVALENCE_FLOOR = 0.05
PREVALENCE_CEILING = 0.15
GIB_PER_WORKER = 7.5


def _available_cpus() -> int:
    limits = []
    try:
        limits.append(len(os.sched_getaffinity(0)))
    except (AttributeError, OSError):
        pass
    try:
        quota, period = Path("/sys/fs/cgroup/cpu.max").read_text().split()
        if quota != "max":
            limits.append(max(1, int(int(quota) / int(period))))
    except Exception:  # noqa: BLE001
        pass
    limits.append(os.cpu_count() or 1)
    return max(1, min(limits))


def _available_gib() -> float:
    limits = []
    for name, scale in (("SLURM_MEM_PER_NODE", 1 / 1024.0),
                        ("MEM_LIMIT_GIB", 1.0)):
        try:
            value = os.environ.get(name)
            if value:
                limits.append(float(value) * scale)
        except Exception:  # noqa: BLE001
            pass
    try:
        value = os.environ.get("SLURM_MEM_PER_CPU")
        if value:
            limits.append(float(value) / 1024.0 * _available_cpus())
    except Exception:  # noqa: BLE001
        pass
    for path in ("/sys/fs/cgroup/memory.max",
                 "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
        try:
            value = Path(path).read_text().strip()
            if value not in ("", "max") and int(value) < (1 << 62):
                limits.append(int(value) / (1 << 30))
        except Exception:  # noqa: BLE001
            pass
    return min(limits) if limits else 60.0


def _n_jobs() -> int:
    requested = os.environ.get("CHALLENGE_N_JOBS")
    if requested:
        return max(1, min(int(requested), 16))
    by_memory = max(1, int((_available_gib() * 0.8) // GIB_PER_WORKER))
    by_cpu = max(1, _available_cpus() - 1)
    return max(1, min(by_memory, by_cpu, 8))


def _label(value):
    raw = str(value).strip().lower()
    if raw in ("true", "1", "1.0"):
        return 1
    if raw in ("false", "0", "0.0"):
        return 0
    return None


def _orp_names() -> list[str]:
    names = []
    for quantity in ("depth", "band0", "band1", "band2", "band3"):
        names.extend(f"orp/{quantity}_{stat}"
                     for stat in ("mean", "p10", "p90", "sd"))
    for stage, _ in RF.STAGE_ORDER:
        names.extend(f"orp/depth_{stage}_{stat}"
                     for stat in ("mean", "p10", "p90", "sd"))
    names.extend(("orp/depth_wake_after_onset_mean",
                  "orp/depth_wake_after_onset_p10",
                  "orp/depth_wake_after_onset_p90",
                  "orp/depth_wake_after_onset_sd",
                  "orp/range_n2", "orp/range_n3",
                  "orp/wake_like_fraction", "orp/depth_trend"))
    return sorted(names)


ORP_NAMES = _orp_names()


def _extract_one(data_folder, record, demographics_file, require_label):
    patient = str(record[HEADERS["bids_folder"]])
    site = str(record[HEADERS["site_id"]])
    session = str(record[HEADERS["session_id"]])
    demographics = F._demographics(demographics_file)
    if patient not in demographics.index:
        return None
    row = demographics.loc[patient]
    if isinstance(row, pd.DataFrame):
        row = row.iloc[0]
    y = _label(row.get("Cognitive_Impairment", ""))
    if require_label and y is None:
        return None

    metadata = F._metadata(row)
    base = dict(metadata)
    rich = dict(metadata)
    orp = {}
    unpooled = {}
    caisr = {}
    error = None
    try:
        physiology, annotations = F._load_record(
            data_folder, site, patient, session)
        base.update(F.nf.night_features(physiology, annotations))
        rich.update(RA.record_features(physiology, annotations))
        rich.update(MF.record_features(physiology, annotations))
        stages = RF.stage_sequence(annotations)
        orp_derivations = RA.resolve_all(
            physiology, channel_table=str(ROOT / "channel_table.csv"))
        orp.update(OF.orp_features(orp_derivations, stages))
        distribution_derivations = RA.resolve_all(physiology)
        distribution_derivations = UDS.supplement_derivations(
            distribution_derivations, physiology)
        unpooled.update(UDS.signature_features(
            distribution_derivations, stages))
        caisr.update(CD.dynamics_features(annotations))
        del physiology, annotations, orp_derivations
        del distribution_derivations
    except Exception as exc:  # preserve demographics when a signal is unusable
        error = f"{type(exc).__name__}: {exc}"

    return {
        "base": base, "rich": rich, "orp": orp,
        "unpooled": unpooled, "caisr": caisr,
        "label": y, "age": float(metadata.get("age", np.nan)),
        "site": site, "patient": patient, "session": session,
        "error": error,
    }


def _extract_cohort(data_folder, require_label, verbose):
    demographics_file = os.path.join(data_folder, DEMOGRAPHICS_FILE)
    records = find_patients(demographics_file)
    if not records:
        raise FileNotFoundError("No Challenge records were found.")
    workers = _n_jobs()
    if verbose:
        print(f"Extracting {len(records)} records with {workers} workers ",
              f"({_available_cpus()} CPUs, {_available_gib():.1f} GiB).",
              flush=True)
    from joblib import Parallel, delayed, parallel_backend
    with parallel_backend("loky", inner_max_num_threads=1):
        extracted = Parallel(n_jobs=workers, verbose=1)(
            delayed(_extract_one)(data_folder, record, demographics_file,
                                  require_label)
            for record in records)
    rows = [row for row in extracted if row is not None]
    return rows, len(extracted) - len(rows)


def _rich_names(rows) -> list[str]:
    names = sorted({name for row in rows for name in row["rich"]
                    if not name.startswith(NUISANCE_PREFIXES)})
    for name in ("rec_year", "followup_avail", "site_position"):
        if name in names:
            names.remove(name)
        names.append(name)
    return names


def _matrix(rows, block, names, calendar=None):
    values = np.full((len(rows), len(names)), np.nan, np.float32)
    for index, row in enumerate(rows):
        source = dict(row[block])
        if calendar is not None and row["patient"] in calendar.index:
            entry = calendar.loc[row["patient"]]
            if isinstance(entry, pd.DataFrame):
                entry = entry.iloc[0]
            for name in ("rec_year", "followup_avail", "site_position"):
                source[name] = float(entry[name])
        values[index] = [source.get(name, np.nan) for name in names]
    return values


def _assemble(rows, data_folder, rich_names):
    calendar = F.calendar_table(os.path.join(data_folder, DEMOGRAPHICS_FILE))
    base_names = F.feature_names()
    X_base = _matrix(rows, "base", base_names, calendar)
    X_rich = _matrix(rows, "rich", rich_names, calendar)
    X_orp = _matrix(rows, "orp", ORP_NAMES)
    X_unpooled = _matrix(rows, "unpooled", UDS.FEATURE_NAMES)
    X_lateral, lateral_names = EL.lateral_contrasts(
        X_unpooled, UDS.FEATURE_NAMES, normalized=False)
    X_caisr = _matrix(rows, "caisr", CD.FEATURE_NAMES)
    return {
        "base": X_base, "base_names": np.asarray(base_names),
        "rich": X_rich, "rich_names": np.asarray(rich_names),
        "orp": X_orp, "orp_names": np.asarray(ORP_NAMES),
        "lateral": X_lateral, "lateral_names": lateral_names,
        "caisr": X_caisr, "caisr_names": np.asarray(CD.FEATURE_NAMES),
    }


def _fast_age_auc(labels, predictions, ages):
    labels = np.asarray(labels)
    predictions = np.asarray(predictions, float)
    ages = np.asarray(ages, float)
    positive = np.flatnonzero(labels == 1)
    negative = np.flatnonzero(labels == 0)
    if not len(positive) or not len(negative):
        return np.nan
    eligible = np.abs(ages[positive, None] - ages[negative][None, :]) <= 2
    if not eligible.any():
        return np.nan
    p = predictions[positive, None]
    n = predictions[negative][None, :]
    numerator = np.sum((p > n) & eligible) + 0.5 * np.sum((p == n) & eligible)
    return float(numerator / eligible.sum())


def _stable_order(X, y, age, site):
    sources = sorted(np.unique(site))
    effects = np.full((len(sources), X.shape[1]), np.nan)
    for row, source in enumerate(sources):
        source_mask = site == source
        for column in range(X.shape[1]):
            valid = source_mask & np.isfinite(X[:, column]) & np.isfinite(age)
            if valid.sum() < 20 or len(np.unique(y[valid])) < 2:
                continue
            effects[row, column] = _fast_age_auc(
                y[valid], X[valid, column], age[valid]) - 0.5
    finite = np.isfinite(effects).all(axis=0)
    positive = (effects > 0).all(axis=0)
    negative = (effects < 0).all(axis=0)
    stable = finite & (positive | negative)
    direction = np.sign(np.nanmean(effects, axis=0))
    direction[~stable] = 0
    strength = np.zeros(X.shape[1])
    strength[stable] = np.min(np.abs(effects[:, stable]), axis=0)
    eligible = np.flatnonzero(strength > 0)
    order = eligible[np.argsort(strength[eligible])[::-1]]
    return order, direction, strength, effects


def _select_l1(X, y, count):
    valid = np.isfinite(X).any(axis=0)
    columns = np.flatnonzero(valid)
    imputer = SimpleImputer(strategy="median")
    A = imputer.fit_transform(X[:, columns])
    scaler = StandardScaler().fit(A)
    A = scaler.transform(A)
    selector = LogisticRegression(
        C=0.01, penalty="l1", solver="liblinear", class_weight="balanced",
        max_iter=4000).fit(A, y)
    magnitude = np.abs(selector.coef_[0])
    ranked = np.argsort(magnitude)[::-1]
    return columns[ranked[:min(count, len(columns))]]


def _fit_preprocessor(X, columns):
    columns = np.asarray(columns, int)
    imputer = SimpleImputer(strategy="median")
    scaler = RobustScaler(quantile_range=(25, 75))
    A = imputer.fit_transform(X[:, columns])
    A = np.clip(scaler.fit_transform(A), -8, 8).astype(np.float32)
    return A, imputer, scaler


def _transform_preprocessor(X, columns, imputer, scaler):
    A = imputer.transform(X[:, np.asarray(columns, int)])
    return np.clip(scaler.transform(A), -8, 8).astype(np.float32)


def _make_pairs(Z, y, age, site, max_negatives, seed):
    rng = np.random.default_rng(seed)
    differences = []
    for source in np.unique(site):
        positive = np.flatnonzero((site == source) & (y == 1))
        negative = np.flatnonzero((site == source) & (y == 0))
        for index in positive:
            candidates = negative[np.abs(age[negative] - age[index]) <= 2]
            if len(candidates) > max_negatives:
                candidates = rng.choice(candidates, max_negatives, replace=False)
            if len(candidates):
                differences.append(Z[index] - Z[candidates])
    if not differences:
        raise RuntimeError("No age-matched training pairs were available.")
    D = np.concatenate(differences).astype(np.float32)
    return np.vstack([D, -D]), np.r_[np.ones(len(D)), np.zeros(len(D))], len(D)


def _require_gpu():
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError(
            "This entry requires the optional Challenge GPU for TabPFN inference.")
    if not os.path.isfile(TABPFN_CHECKPOINT):
        raise FileNotFoundError(TABPFN_CHECKPOINT)
    return torch


def _fit_tabpfn(X, y, estimators, seed, output):
    torch = _require_gpu()
    from tabpfn import TabPFNClassifier
    classifier = TabPFNClassifier(
        device="cuda", n_estimators=estimators, random_state=seed,
        model_path=TABPFN_CHECKPOINT, ignore_pretraining_limits=True)
    classifier.fit(np.asarray(X, np.float32), np.asarray(y, int))
    classifier.save_fit_state(output)
    del classifier
    torch.cuda.empty_cache()


def _predict_tabpfn(path, X):
    torch = _require_gpu()
    from tabpfn import TabPFNClassifier
    classifier = TabPFNClassifier.load_from_fit_state(path, device="cuda")
    prediction = classifier.predict_proba(np.asarray(X, np.float32))[:, 1]
    del classifier
    torch.cuda.empty_cache()
    return np.asarray(prediction, float)


def _selection_report(names, order, strength, effects, count):
    return [{
        "name": str(names[column]),
        "strength": float(strength[column]),
        "source_effects": [float(value) for value in effects[:, column]],
    } for column in order[:count]]


def train_model(data_folder, model_folder, verbose):
    """Extract raw inputs, fit every branch, and save the resulting state."""
    _require_gpu()
    os.makedirs(model_folder, exist_ok=True)
    rows, dropped = _extract_cohort(
        data_folder, require_label=True, verbose=verbose)
    if not rows:
        raise RuntimeError("No labelled training records could be extracted.")
    y = np.asarray([row["label"] for row in rows], int)
    age = np.asarray([row["age"] for row in rows], float)
    site = np.asarray([row["site"] for row in rows], str)
    prior = float(y.mean())
    rich_names = _rich_names(rows)
    data = _assemble(rows, data_folder, rich_names)

    diagnostics = {
        "n_records": int(len(rows)), "n_dropped": int(dropped),
        "n_signal_errors": int(sum(row["error"] is not None for row in rows)),
        "positives": int(y.sum()), "prevalence": prior,
        "sites": {source: int(np.sum(site == source))
                  for source in sorted(np.unique(site))},
        "feature_dimensions": {
            key: int(data[key].shape[1])
            for key in ("base", "rich", "orp", "lateral", "caisr")},
    }

    if len(np.unique(y)) < 2:
        model = {"kind": "constant", "prior": prior,
                 "rich_names": rich_names}
        joblib.dump(model, os.path.join(model_folder, MODEL_FILE))
        with open(os.path.join(model_folder, DIAGNOSTICS_FILE), "w") as handle:
            json.dump(diagnostics, handle, indent=2)
        return

    rich_columns = _select_l1(data["rich"], y, RICH_COLUMNS)
    common = np.hstack([data["base"], data["rich"][:, rich_columns]])

    base_imputer = SimpleImputer(strategy="median")
    base_design = base_imputer.fit_transform(common).astype(np.float32)
    base_state = "base.tabpfn_fit"
    if verbose:
        print("Fitting the tabular base.", flush=True)
    _fit_tabpfn(base_design, y, BASE_TABPFN_ESTIMATORS, 2026,
                os.path.join(model_folder, base_state))

    from lightgbm import LGBMClassifier
    lgbm = LGBMClassifier(
        n_estimators=300, learning_rate=0.025, num_leaves=5,
        min_child_samples=60, reg_lambda=5, reg_alpha=1, verbosity=-1,
        n_jobs=_available_cpus(), random_state=2026)
    lgbm.fit(common, y)

    orp_order, _, orp_strength, orp_effects = _stable_order(
        data["orp"], y, age, site)
    if len(orp_order) < ORP_COLUMNS:
        raise RuntimeError("Too few cross-site-stable ORP features.")
    orp_columns = orp_order[:ORP_COLUMNS]
    A_orp, orp_imputer, orp_scaler = _fit_preprocessor(
        data["orp"], orp_columns)
    orp_model = LogisticRegression(
        C=0.01, penalty="l1", solver="liblinear", class_weight="balanced",
        max_iter=4000).fit(A_orp, y)
    orp_source_score = orp_model.decision_function(A_orp)
    orp_center = float(np.median(orp_source_score))
    orp_scale = float(max(np.percentile(orp_source_score, 75) -
                          np.percentile(orp_source_score, 25), 1e-4))

    lateral_order, _, lateral_strength, lateral_effects = _stable_order(
        data["lateral"], y, age, site)
    if len(lateral_order) < LATERAL_COLUMNS:
        raise RuntimeError("Too few cross-site-stable lateral EEG features.")
    lateral_columns = lateral_order[:LATERAL_COLUMNS]
    lateral_imputer = SimpleImputer(strategy="median")
    lateral_design = lateral_imputer.fit_transform(np.hstack([
        common, data["lateral"][:, lateral_columns]])).astype(np.float32)
    lateral_states = []
    for index, seed in enumerate(LATERAL_SEEDS):
        state = f"lateral_{index}.tabpfn_fit"
        if verbose:
            print(f"Fitting lateral EEG repeat {index + 1}/{len(LATERAL_SEEDS)}.",
                  flush=True)
        _fit_tabpfn(lateral_design, y, LATERAL_TABPFN_ESTIMATORS, seed,
                    os.path.join(model_folder, state))
        lateral_states.append(state)

    caisr_order, _, caisr_strength, caisr_effects = _stable_order(
        data["caisr"], y, age, site)
    if len(caisr_order) < CAISR_COLUMNS:
        raise RuntimeError("Too few cross-site-stable CAISR features.")
    caisr_columns = caisr_order[:CAISR_COLUMNS]
    A_caisr, caisr_imputer, caisr_scaler = _fit_preprocessor(
        data["caisr"], caisr_columns)
    caisr_models = []
    for seed in CAISR_SEEDS:
        D, pair_y, n_pairs = _make_pairs(
            A_caisr, y, age, site, max_negatives=32, seed=seed)
        estimator = LogisticRegression(
            C=0.03, fit_intercept=False, max_iter=4000).fit(D, pair_y)
        source_score = estimator.decision_function(A_caisr)
        center = float(np.median(source_score))
        scale = float(max(np.percentile(source_score, 75) -
                          np.percentile(source_score, 25), 1e-4))
        caisr_models.append({"estimator": estimator, "center": center,
                             "scale": scale, "n_pairs": int(n_pairs)})

    diagnostics["selection"] = {
        "rich": [str(data["rich_names"][column]) for column in rich_columns],
        "orp": _selection_report(data["orp_names"], orp_order, orp_strength,
                                 orp_effects, ORP_COLUMNS),
        "lateral": _selection_report(
            data["lateral_names"], lateral_order, lateral_strength,
            lateral_effects, LATERAL_COLUMNS),
        "caisr": _selection_report(
            data["caisr_names"], caisr_order, caisr_strength,
            caisr_effects, CAISR_COLUMNS),
    }
    diagnostics["pair_counts"] = [item["n_pairs"] for item in caisr_models]

    model = {
        "kind": "fusion", "prior": prior, "rich_names": rich_names,
        "rich_columns": rich_columns, "base_imputer": base_imputer,
        "base_state": base_state, "lgbm": lgbm,
        "orp_columns": orp_columns, "orp_imputer": orp_imputer,
        "orp_scaler": orp_scaler, "orp_model": orp_model,
        "orp_center": orp_center, "orp_scale": orp_scale,
        "lateral_columns": lateral_columns,
        "lateral_imputer": lateral_imputer,
        "lateral_states": lateral_states,
        "caisr_columns": caisr_columns, "caisr_imputer": caisr_imputer,
        "caisr_scaler": caisr_scaler, "caisr_models": caisr_models,
    }
    joblib.dump(model, os.path.join(model_folder, MODEL_FILE))
    with open(os.path.join(model_folder, DIAGNOSTICS_FILE), "w") as handle:
        json.dump(diagnostics, handle, indent=2)
    if verbose:
        print(f"Saved fitted model to {model_folder}.", flush=True)


def load_model(model_folder, verbose):
    model = joblib.load(os.path.join(model_folder, MODEL_FILE))
    model["_model_folder"] = os.path.abspath(model_folder)
    model["_cohort"] = None
    if verbose:
        print(f"Loaded {model['kind']} model.", flush=True)
    return model


def _score_cohort(model, data_folder, verbose):
    rows, dropped = _extract_cohort(
        data_folder, require_label=False, verbose=verbose)
    scores = {}
    if not rows:
        return {"scores": scores, "threshold": 1.0}
    if model["kind"] == "constant":
        scores = {row["patient"]: float(model["prior"]) for row in rows}
    else:
        data = _assemble(rows, data_folder, model["rich_names"])
        common = np.hstack([
            data["base"], data["rich"][:, model["rich_columns"]]])
        base_design = model["base_imputer"].transform(common).astype(np.float32)
        folder = model["_model_folder"]
        tabular = _predict_tabpfn(
            os.path.join(folder, model["base_state"]), base_design)
        boosted = model["lgbm"].predict_proba(common)[:, 1]
        base = 0.75 * tabular + 0.25 * boosted
        base = np.clip(base, 1e-5, 1 - 1e-5)

        A_orp = _transform_preprocessor(
            data["orp"], model["orp_columns"], model["orp_imputer"],
            model["orp_scaler"])
        orp_score = ((model["orp_model"].decision_function(A_orp) -
                      model["orp_center"]) / model["orp_scale"])
        orp_score = np.clip(orp_score, -8, 8)
        orp_probability = expit(logit(base) + 0.5 * orp_score)

        lateral_design = model["lateral_imputer"].transform(np.hstack([
            common, data["lateral"][:, model["lateral_columns"]]
        ])).astype(np.float32)
        lateral_probability = np.mean([
            _predict_tabpfn(os.path.join(folder, state), lateral_design)
            for state in model["lateral_states"]
        ], axis=0)
        eeg_probability = 0.5 * orp_probability + 0.5 * lateral_probability

        A_caisr = _transform_preprocessor(
            data["caisr"], model["caisr_columns"], model["caisr_imputer"],
            model["caisr_scaler"])
        caisr_scores = []
        for item in model["caisr_models"]:
            score = ((item["estimator"].decision_function(A_caisr) -
                      item["center"]) / item["scale"])
            caisr_scores.append(np.clip(score, -8, 8))
        caisr_probability = expit(
            logit(base) + 0.75 * np.mean(caisr_scores, axis=0))
        probability = np.clip(
            0.5 * eeg_probability + 0.5 * caisr_probability, 0, 1)
        scores = {row["patient"]: float(value)
                  for row, value in zip(rows, probability)}

    ordered = list(scores.values())
    rate = float(np.clip(model["prior"], PREVALENCE_FLOOR,
                         PREVALENCE_CEILING))
    threshold = float(np.quantile(ordered, 1 - rate)) if ordered else 1.0
    if verbose:
        print(json.dumps({
            "records_scored": len(scores), "records_dropped": int(dropped),
            "signal_errors": int(sum(row["error"] is not None for row in rows)),
            "threshold": threshold,
        }, indent=2), flush=True)
    return {"scores": scores, "threshold": threshold}


def run_model(model, record, data_folder, verbose):
    if model.get("_cohort") is None:
        model["_cohort"] = _score_cohort(model, data_folder, verbose)
    patient = str(record[HEADERS["bids_folder"]])
    if patient not in model["_cohort"]["scores"]:
        return False, float(model["prior"])
    probability = float(model["_cohort"]["scores"][patient])
    binary = bool(probability >= model["_cohort"]["threshold"])
    return binary, probability
