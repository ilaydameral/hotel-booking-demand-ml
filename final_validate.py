"""Compare the untuned classifiers using the Phase 1 development data."""

import argparse
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier

from phase1_hotel_bookings import (
    FEATURES,
    SEED,
    TEST_START,
    TRAIN_START_OF_VALIDATION,
    annotate_bookings,
    eligible_bookings,
    known_before,
    load_bookings,
)


TARGET = "is_canceled"
CALENDAR_FEATURES = ["arrival_month", "arrival_weekday"]


def default_estimators():
    return {
        "Historical prevalence": DummyClassifier(strategy="prior"),
        "Decision Tree": DecisionTreeClassifier(random_state=SEED),
        # A single worker keeps probability summation stable for tied scores.
        "Random Forest": RandomForestClassifier(random_state=SEED, n_jobs=1),
        "Gaussian Naive Bayes": GaussianNB(),
    }


def make_classifier(estimator, features):
    categorical = [name for name in features if name in CALENDAR_FEATURES or name == "hotel"]
    encoder = ColumnTransformer(
        [("categories", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical)],
        remainder="passthrough",
    )
    return make_pipeline(encoder, estimator)


def check_outcome_timing(bookings):
    positives = bookings.loc[bookings[TARGET].eq(1)]
    if not positives["status_date"].eq(positives["arrival_date"]).all():
        raise ValueError("Eligible positive outcomes must be recorded on their arrival day.")


def time_windows(development):
    boundaries = pd.date_range(TRAIN_START_OF_VALIDATION, TEST_START, freq="QS")
    for start, stop in zip(boundaries[:-1], boundaries[1:]):
        train = known_before(development, start)
        valid = development.loc[development["arrival_date"].ge(start)
                                & development["arrival_date"].lt(stop)]
        if train[TARGET].nunique() != 2 or valid[TARGET].nunique() != 2:
            raise ValueError(f"The fold starting {start.date()} requires both classes in each split.")
        yield start, stop, train, valid


def evaluate_defaults(development):
    support_rows = []
    metric_rows = []
    for fold, (start, stop, train, valid) in enumerate(time_windows(development), 1):
        y_train = train[TARGET]
        y_valid = valid[TARGET]
        support_rows.append({
            "fold": fold,
            "validation_start": start.date(),
            "validation_end": (stop - pd.Timedelta(days=1)).date(),
            "train_rows": len(train),
            "train_positive": y_train.sum(),
            "validation_rows": len(valid),
            "validation_positive": y_valid.sum(),
            "validation_prevalence": y_valid.mean(),
        })

        for name, estimator in default_estimators().items():
            model = make_classifier(estimator, FEATURES)
            model.fit(train[FEATURES], y_train)
            scores = model.predict_proba(valid[FEATURES])[:, 1]
            metric_rows.append({
                "fold": fold,
                "model": name,
                "average_precision": average_precision_score(y_valid, scores),
                "roc_auc": roc_auc_score(y_valid, scores),
            })

    return pd.DataFrame(support_rows), pd.DataFrame(metric_rows)


def run(input_path, output):
    raw, _ = load_bookings(input_path)
    records, _ = annotate_bookings(raw)
    development = known_before(eligible_bookings(records), TEST_START)

    check_outcome_timing(development)

    support, metrics = evaluate_defaults(development)
    summary = metrics.groupby("model", sort=False).agg(
        mean_average_precision=("average_precision", "mean"),
        mean_roc_auc=("roc_auc", "mean"),
    )
    summary = summary.sort_values("mean_average_precision", ascending=False)
    output.mkdir(parents=True, exist_ok=True)
    support.to_csv(output / "fold_support.csv", index=False)
    metrics.to_csv(output / "default_cv_metrics.csv", index=False)
    summary.to_csv(output / "default_cv_summary.csv")
    print(summary.to_string(float_format=lambda value: f"{value:.5f}"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Hotel Booking Demand ZIP or extracted CSV.")
    parser.add_argument("--output", type=Path, default=Path("final_outputs"))
    args = parser.parse_args()
    if not args.input.is_file():
        parser.error(f"Dataset not found at {args.input}.")
    run(args.input, args.output)


if __name__ == "__main__":
    main()
