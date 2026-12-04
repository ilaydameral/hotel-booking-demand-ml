"""Compare candidate feature sets on the chronological development folds."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from final_validate import TARGET, check_outcome_timing, time_windows
from phase1_hotel_bookings import SEED, TEST_START, annotate_bookings, eligible_bookings, known_before, load_bookings
from refine_features import BOOKING_FIELDS, BOOTSTRAPS, MODEL_NAME, fit_feature_variants


REFERENCE = "Booking context"
GUEST_HISTORY = ["previous_cancellations", "previous_bookings_not_canceled"]
REQUEST_FLAG = "has_special_request"
EXCLUSIONS = {
    "Without distribution channel": {"distribution_channel"},
    "Without market segment": {"market_segment"},
    "Without reserved room type": {"reserved_room_type"},
    "Without channel and segment": {"distribution_channel", "market_segment"},
}


def feature_sets(prior_features, *, special_requests=False):
    context = [*prior_features, *BOOKING_FIELDS]
    variants = {REFERENCE: context}
    if special_requests:
        variants["With special request flag"] = [*context, REQUEST_FLAG]
        return variants

    variants.update({
        name: [feature for feature in context if feature not in omitted]
        for name, omitted in EXCLUSIONS.items()
    })
    variants["With guest history"] = [*context, *GUEST_HISTORY]
    return variants


def evaluate(development, variants, parameters, *, score_fold=fit_feature_variants):
    metric_rows = []
    predictions = []
    for fold, (start, stop, train, valid) in enumerate(time_windows(development), 1):
        target = valid[TARGET].to_numpy()
        scores = score_fold(train, valid, variants, parameters)
        weeks = list(valid.groupby(valid["arrival_date"].dt.to_period("W-SUN")).indices.values())
        predictions.append((target, scores, weeks))

        for name, probabilities in scores.items():
            metric_rows.append({
                "features": name, "fold": fold, "validation_start": start.date(),
                "validation_stop_exclusive": stop.date(),
                "train_bookings": len(train), "validation_bookings": len(valid),
                "validation_positives": int(target.sum()),
                "average_precision": average_precision_score(target, probabilities),
                "roc_auc": roc_auc_score(target, probabilities),
            })
    return pd.DataFrame(metric_rows), predictions


def paired_ap_intervals(predictions, variants):
    """Resample the same arrival-week blocks for all variants within each fold."""
    rng = np.random.default_rng(SEED)
    draws = []
    for _ in range(BOOTSTRAPS):
        fold_scores = []
        for target, scores, weeks in predictions:
            indices = np.concatenate([weeks[i] for i in rng.integers(len(weeks), size=len(weeks))])
            labels = target[indices]
            if not labels.any() or labels.all():
                break
            fold_scores.append([average_precision_score(labels, scores[name][indices]) for name in variants])
        if len(fold_scores) == len(predictions):
            mean_scores = np.mean(fold_scores, axis=0)
            draws.append(mean_scores - mean_scores[0])
    if not draws:
        raise ValueError("No bootstrap sample retained both classes in every fold.")
    intervals = np.percentile(draws, [2.5, 97.5], axis=0)
    return pd.DataFrame({
        "features": list(variants), "delta_ap_lower_95": intervals[0], "delta_ap_upper_95": intervals[1],
        "resamples": len(draws),
    })


def load_development(input_path, prior_path):
    plan = json.loads(prior_path.read_text(encoding="utf-8"))
    raw, fingerprint = load_bookings(input_path)
    if fingerprint != plan["dataset_sha256"] or plan["test_start"] != TEST_START.date().isoformat():
        raise ValueError("The reference model selection and dataset split do not match.")
    records, _ = annotate_bookings(raw)
    development = known_before(eligible_bookings(records), TEST_START)
    check_outcome_timing(development)
    return development, plan["models"][MODEL_NAME]


def summarize_validation(scores, predictions, variants):
    reference_name = next(iter(variants))
    reference = scores.loc[scores["features"].eq(reference_name)].set_index("fold")["average_precision"]
    scores = scores.assign(delta_ap=scores["average_precision"] - scores["fold"].map(reference))
    overview = scores.groupby("features", sort=False).agg(
        mean_ap=("average_precision", "mean"), mean_roc_auc=("roc_auc", "mean"),
        mean_delta_ap=("delta_ap", "mean"), folds_with_higher_ap=("delta_ap", lambda values: values.gt(0).sum()),
    ).reset_index()
    return scores, overview.merge(paired_ap_intervals(predictions, variants), on="features", validate="one_to_one")


def run(input_path, prior_path, output, *, special_requests=False):
    development, prior = load_development(input_path, prior_path)
    variants = feature_sets(prior["features"], special_requests=special_requests)
    if special_requests:
        counts = development["total_of_special_requests"]
        if counts.isna().any() or counts.lt(0).any():
            raise ValueError("Special request counts must be present and nonnegative.")
        development = development.assign(has_special_request=counts.gt(0).astype("int8"))

    input_fields = sorted({field for fields in variants.values() for field in fields})
    if development[input_fields].isna().any().any():
        raise ValueError("Unexpected missing values in the development inputs.")

    scores, predictions = evaluate(development, variants, prior["parameters"])
    scores, overview = summarize_validation(scores, predictions, variants)

    output.mkdir(parents=True, exist_ok=True)
    scores.to_csv(output / "validation.csv", index=False)
    overview.to_csv(output / "summary.csv", index=False)
    if special_requests:
        support = development.groupby(REQUEST_FLAG)[TARGET].agg(bookings="size", positives="sum").reset_index()
        support.to_csv(output / "special_request_support.csv", index=False)
    else:
        support = []
        for name in GUEST_HISTORY:
            has_history = development[name].gt(0)
            support.append({"field": name, "bookings_with_nonzero_value": int(has_history.sum()),
                            "positive_bookings_with_nonzero_value": int(development.loc[has_history, TARGET].sum())})
        pd.DataFrame(support).to_csv(output / "guest_history_support.csv", index=False)
    print(overview.to_string(index=False, float_format=lambda value: f"{value:.5f}"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Hotel Booking Demand ZIP or extracted CSV.")
    parser.add_argument("--prior", type=Path, default=Path(__file__).with_name("model_selection.json"))
    parser.add_argument("--special-requests", action="store_true",
                        help="Compare the eight-field reference with a binary special-request flag.")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    for path in (args.input, args.prior):
        if not path.is_file():
            parser.error(f"File not found at {path}.")
    default_output = Path("final_outputs") / ("special_requests" if args.special_requests else "feature_selection")
    run(args.input, args.prior, args.output or default_output, special_requests=args.special_requests)


if __name__ == "__main__":
    main()
