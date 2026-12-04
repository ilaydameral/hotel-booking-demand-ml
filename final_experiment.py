"""Tune the classifiers and choose input variables using the development data."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from sklearn.model_selection import ParameterGrid

from final_validate import (
    TARGET,
    check_outcome_timing,
    default_estimators,
    make_classifier,
    time_windows,
)
from phase1_hotel_bookings import (
    FEATURES,
    TEST_START,
    annotate_bookings,
    eligible_bookings,
    known_before,
    load_bookings,
)


GRIDS = {
    "Decision Tree": {"max_depth": [None, 3, 6, 10], "min_samples_leaf": [1, 10, 50]},
    "Random Forest": {"n_estimators": [100, 200], "min_samples_leaf": [1, 10, 50]},
    "Gaussian Naive Bayes": {"var_smoothing": [1e-11, 1e-9, 1e-7, 1e-5, 1e-3, 1e-1]},
}


def score_configuration(estimator, parameters, features, windows):
    folds = []
    predictions = []
    for fold, (_, _, train, valid) in enumerate(windows, 1):
        model = make_classifier(clone(estimator).set_params(**parameters), features)
        model.fit(train[features], train[TARGET])
        scores = model.predict_proba(valid[features])[:, 1]
        target = valid[TARGET].to_numpy()
        predictions.append((target, scores))
        folds.append({
            "fold": fold,
            "average_precision": average_precision_score(target, scores),
            "roc_auc": roc_auc_score(target, scores),
        })
    return folds, predictions


def mean_ap(folds):
    return float(np.mean([fold["average_precision"] for fold in folds]))


def choose_threshold(predictions):
    target = np.concatenate([target for target, _ in predictions])
    scores = np.concatenate([scores for _, scores in predictions])
    precision, recall, thresholds = precision_recall_curve(target, scores)
    precision, recall = precision[:-1], recall[:-1]
    f1 = np.divide(2 * precision * recall, precision + recall,
                   out=np.zeros_like(precision), where=precision + recall > 0)
    # Search from the highest threshold so exact F1 ties yield fewer alerts.
    best = len(f1) - 1 - int(np.argmax(f1[::-1]))
    return {"threshold": float(thresholds[best]), "validation_f1": float(f1[best])}


def compare_configurations(development):
    windows = list(time_windows(development))
    estimators = default_estimators()
    hotel_features = [*FEATURES, "hotel"]
    search_rows = []
    comparison_rows = []
    choices = {}
    for name, grid in GRIDS.items():
        estimator = estimators[name]
        defaults = {key: estimator.get_params()[key] for key in grid}
        # Keep defaults first so they win exact ties in mean validation AP.
        candidates = [defaults, *(params for params in ParameterGrid(grid) if params != defaults)]
        results = []
        for parameters in candidates:
            folds, predictions = score_configuration(estimator, parameters, FEATURES, windows)
            results.append((parameters, folds, predictions))
            parameter_text = json.dumps(parameters, sort_keys=True)
            search_rows.extend({"model": name, "parameters": parameter_text, **fold} for fold in folds)

        parameters, base_folds, base_predictions = max(results, key=lambda result: mean_ap(result[1]))
        hotel_folds, hotel_predictions = score_configuration(estimator, parameters, hotel_features, windows)
        include_hotel = mean_ap(hotel_folds) > mean_ap(base_folds)
        choices[name] = {
            "parameters": parameters,
            "features": hotel_features if include_hotel else FEATURES,
            **choose_threshold(hotel_predictions if include_hotel else base_predictions),
        }
        for variant, folds in (
            ("default", results[0][1]),
            ("tuned", base_folds),
            ("tuned_with_hotel", hotel_folds),
        ):
            comparison_rows.extend({"model": name, "variant": variant, **fold} for fold in folds)

    return pd.DataFrame(search_rows), pd.DataFrame(comparison_rows), choices


def run(input_path, output):
    raw, fingerprint = load_bookings(input_path)
    records, _ = annotate_bookings(raw)
    development = known_before(eligible_bookings(records), TEST_START)
    check_outcome_timing(development)
    search, comparison, choices = compare_configurations(development)
    output.mkdir(parents=True, exist_ok=True)
    search.to_csv(output / "parameter_search.csv", index=False)
    comparison.to_csv(output / "hotel_feature_comparison.csv", index=False)
    plan = {"dataset_sha256": fingerprint, "test_start": TEST_START.date().isoformat(), "models": choices}
    (output / "model_selection.json").write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    summary = comparison.pivot_table(index="model", columns="variant", values="average_precision")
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
