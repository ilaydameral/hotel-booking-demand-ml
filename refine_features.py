"""Compare three feature sets for the same D−1 Random Forest."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

from final_experiment import choose_threshold
from final_test import TEST_END, summarize
from final_validate import CALENDAR_FEATURES, TARGET, check_outcome_timing, default_estimators, time_windows
from phase1_hotel_bookings import (
    FEATURES,
    SEED,
    TEST_START,
    annotate_bookings,
    eligible_bookings,
    known_before,
    load_bookings,
)


MODEL_NAME = "Random Forest"
BOOKING_FIELDS = ["distribution_channel", "market_segment", "reserved_room_type"]
HISTORY_FIELDS = ["recent_hotel_rate", "recent_hotel_segment_rate"]
LOOKBACK = pd.Timedelta(days=90)
PRIOR_BOOKINGS = 50
BOOTSTRAPS = 1000


def window_counts(events, cutoffs):
    """Count resolved outcomes in [cutoff − 90 days, cutoff)."""
    ordered = events.sort_values("status_date")
    dates = ordered["status_date"].to_numpy(dtype="datetime64[ns]")
    ends = cutoffs.to_numpy(dtype="datetime64[ns]")
    first = np.searchsorted(dates, ends - LOOKBACK.to_timedelta64(), side="left")
    stop = np.searchsorted(dates, ends, side="left")
    positives = np.r_[0, ordered[TARGET].to_numpy().cumsum()]
    return stop - first, positives[stop] - positives[first]


def recent_rates(bookings, history, fold_cutoff):
    # The training matrix uses its own D−1 dates. Validation and test use the
    # last history snapshot available before the first prediction of the period.
    cutoffs = bookings["prediction_date"].clip(upper=fold_cutoff)
    counts, positives = window_counts(history, cutoffs)
    global_rates = np.divide(positives, counts, out=np.full(len(bookings), np.nan), where=counts > 0)
    result = bookings.copy()
    for keys, column in ((["hotel"], "recent_hotel_rate"),
                         (["hotel", "market_segment"], "recent_hotel_segment_rate")):
        historic_groups = history.groupby(keys).indices
        rates = global_rates.copy()
        for group, positions in bookings.groupby(keys).indices.items():
            if group in historic_groups:
                group_history = history.iloc[historic_groups[group]]
                n, y = window_counts(group_history, cutoffs.iloc[positions])
                rates[positions] = (y + PRIOR_BOOKINGS * global_rates[positions]) / (n + PRIOR_BOOKINGS)
        result[column] = rates
    return result


def fit_and_score(train, evaluation, start, variants, parameters):
    cutoff = start - pd.Timedelta(days=1)
    train = recent_rates(train, train, cutoff)
    evaluation = recent_rates(evaluation, train, cutoff)
    return fit_feature_variants(train, evaluation, variants, parameters)


def fit_feature_variants(train, evaluation, variants, parameters):
    scores = {}
    for name, features in variants.items():
        categorical = [col for col in features if col in (*CALENDAR_FEATURES, "hotel", *BOOKING_FIELDS)]
        steps = [("categories", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical)]
        if all(col in features for col in HISTORY_FIELDS):
            steps.append(("risk_history", SimpleImputer(strategy="median", add_indicator=True), HISTORY_FIELDS))
        encoder = ColumnTransformer(steps, remainder="passthrough")
        model = make_pipeline(encoder, default_estimators()[MODEL_NAME].set_params(**parameters))
        model.fit(train[features], train[TARGET])
        scores[name] = model.predict_proba(evaluation[features])[:, 1]
    return scores


def paired_weekly_intervals(test, scores):
    target = test[TARGET].to_numpy()
    weeks = list(test.groupby(test["arrival_date"].dt.to_period("W-SUN")).indices.values())
    reference = "Prior features"
    pairs = [(reference, "Booking context"), ("Booking context", "Booking context + recent rates"),
             (reference, "Booking context + recent rates")]
    rng = np.random.default_rng(SEED)
    differences = {pair: [] for pair in pairs}
    for _ in range(BOOTSTRAPS):
        indices = np.concatenate([weeks[i] for i in rng.integers(len(weeks), size=len(weeks))])
        labels = target[indices]
        if not labels.any() or labels.all():
            continue
        sample_ap = {name: average_precision_score(labels, p[indices]) for name, p in scores.items()}
        for reference, candidate in pairs:
            differences[reference, candidate].append(sample_ap[candidate] - sample_ap[reference])

    test_ap = {name: average_precision_score(target, p) for name, p in scores.items()}
    rows = []
    for (reference, candidate), distribution in differences.items():
        lower, upper = np.percentile(distribution, [2.5, 97.5])
        rows.append({"reference": reference, "candidate": candidate, "delta_ap": test_ap[candidate] - test_ap[reference],
                     "lower_95": lower, "upper_95": upper, "weeks": len(weeks), "resamples": len(distribution)})
    return pd.DataFrame(rows)


def run(input_path, prior_path, output):
    plan = json.loads(prior_path.read_text(encoding="utf-8"))
    raw, fingerprint = load_bookings(input_path)
    if fingerprint != plan["dataset_sha256"] or TEST_START.date().isoformat() != plan["test_start"]:
        raise ValueError("The prior model and dataset split do not match.")
    prior = plan["models"][MODEL_NAME]
    if prior["features"] != [*FEATURES, "hotel"]:
        raise ValueError("The prior feature list has changed.")
    variants = {
        "Prior features": prior["features"],
        "Booking context": [*prior["features"], *BOOKING_FIELDS],
        "Booking context + recent rates": [*prior["features"], *BOOKING_FIELDS, *HISTORY_FIELDS],
    }
    records, _ = annotate_bookings(raw)
    eligible = eligible_bookings(records)
    if eligible[BOOKING_FIELDS].isna().any().any():
        raise ValueError("Unexpected missing values in booking context.")
    development = known_before(eligible, TEST_START)
    check_outcome_timing(development)

    fold_rows = []
    validation_predictions = {name: [] for name in variants}
    for fold, (start, _, train, valid) in enumerate(time_windows(development), 1):
        target = valid[TARGET].to_numpy()
        scores = fit_and_score(train, valid, start, variants, prior["parameters"])
        for name, values in scores.items():
            validation_predictions[name].append((target, values))
            fold_rows.append({"features": name, "fold": fold, "validation_start": start.date(),
                              "average_precision": average_precision_score(target, values),
                              "roc_auc": roc_auc_score(target, values)})
    folds = pd.DataFrame(fold_rows)
    mean_ap = folds.groupby("features", sort=False)["average_precision"].mean()
    selection = {"selected_features": mean_ap.idxmax(), "models": {
        name: choose_threshold(predictions) for name, predictions in validation_predictions.items()
    }}

    # The final period was already evaluated in the first project iteration.
    test = eligible.loc[eligible["arrival_date"].ge(TEST_START) & eligible["arrival_date"].lt(TEST_END)]
    check_outcome_timing(test)
    target = test[TARGET].to_numpy()
    scores = fit_and_score(development, test, TEST_START, variants, prior["parameters"])
    test_rows = []
    for name, values in scores.items():
        threshold = selection["models"][name]["threshold"]
        row = summarize(name, "All hotels", target, values, values >= threshold)
        test_rows.append({**row, "threshold": threshold, "brier_score": brier_score_loss(target, values)})
    metrics = pd.DataFrame(test_rows)
    intervals = paired_weekly_intervals(test, scores)

    output.mkdir(parents=True, exist_ok=True)
    folds.to_csv(output / "validation.csv", index=False)
    (output / "validation_selection.json").write_text(json.dumps(selection, indent=2) + "\n", encoding="utf-8")
    metrics.to_csv(output / "test_metrics.csv", index=False)
    intervals.to_csv(output / "paired_weekly_ap.csv", index=False)
    print(mean_ap.to_string(float_format=lambda value: f"{value:.5f}"))
    print(metrics[["model", "average_precision", "roc_auc", "tp", "fp"]].to_string(index=False))
    print(intervals.to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Hotel Booking Demand ZIP or extracted CSV.")
    parser.add_argument("--prior", type=Path, default=Path(__file__).with_name("model_selection.json"))
    parser.add_argument("--output", type=Path, default=Path("final_outputs/refinement"))
    args = parser.parse_args()
    for path in (args.input, args.prior):
        if not path.is_file():
            parser.error(f"File not found at {path}.")
    run(args.input, args.prior, args.output)


if __name__ == "__main__":
    main()
