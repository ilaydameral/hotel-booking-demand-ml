"""Score the frozen model choices on April through August 2017 arrivals."""

import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from final_validate import TARGET, check_outcome_timing, default_estimators, make_classifier
from phase1_hotel_bookings import (
    FEATURES,
    TEST_START,
    annotate_bookings,
    eligible_bookings,
    known_before,
    load_bookings,
)

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


TEST_END = pd.Timestamp("2017-09-01")
BASELINE = "Historical prevalence"
CASE_TYPES = ["Canceled", "No-Show"]


def summarize(name, group, target, scores, predictions):
    tn, fp, fn, tp = confusion_matrix(target, predictions, labels=[0, 1]).ravel()
    return {
        "model": name, "group": group, "bookings": len(target), "positives": int(target.sum()),
        "average_precision": average_precision_score(target, scores),
        "roc_auc": roc_auc_score(target, scores),
        "accuracy": accuracy_score(target, predictions),
        "precision": precision_score(target, predictions, zero_division=0),
        "recall": recall_score(target, predictions),
        "f1": f1_score(target, predictions),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def plot_curves(target, probabilities, output):
    fig, (pr_axis, roc_axis) = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    peak_precision = float(target.mean())
    for name, scores in probabilities.items():
        precision, recall, _ = precision_recall_curve(target, scores)
        fpr, tpr, _ = roc_curve(target, scores)
        # The appended (recall=0, precision=1) endpoint represents no alerts.
        peak_precision = max(peak_precision, float(precision[:-1].max()))
        pr_axis.step(recall[:-1], precision[:-1], where="post",
                     label=f"{name} (AP {average_precision_score(target, scores):.4f})")
        roc_axis.plot(fpr, tpr, label=f"{name} (AUC {roc_auc_score(target, scores):.3f})")
    pr_axis.axhline(target.mean(), color="#666666", linestyle="--", label="Positive share")
    roc_axis.plot([0, 1], [0, 1], color="#666666", linestyle="--", label="Chance")
    pr_axis.set(xlabel="Recall", ylabel="Precision", xlim=(0, 1),
                ylim=(0, min(1.02, peak_precision * 1.15)),
                title="Precision–recall")
    pr_axis.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    roc_axis.set(xlabel="False positive rate", ylabel="True positive rate", xlim=(0, 1), ylim=(0, 1.02),
                 title="ROC")
    pr_axis.legend(loc="upper right", fontsize=8, frameon=False)
    roc_axis.legend(loc="lower right", fontsize=8, frameon=False)
    for axis in (pr_axis, roc_axis):
        axis.grid(alpha=0.2)
    fig.savefig(output / "test_curves.png", dpi=180)
    plt.close(fig)


def evaluate(train, test, choices):
    target = test[TARGET].to_numpy()
    details = []
    cases = []
    probabilities = {}
    hotels = test["hotel"].to_numpy()
    statuses = test["reservation_status"].to_numpy()
    settings = {BASELINE: {"parameters": {}, "features": FEATURES, "threshold": 0.5}, **choices}

    for name, estimator in default_estimators().items():
        config = settings[name]
        features = config["features"]
        model = make_classifier(estimator.set_params(**config["parameters"]), features)
        model.fit(train[features], train[TARGET])
        scores = model.predict_proba(test[features])[:, 1]
        predictions = scores >= config["threshold"]
        details.append(summarize(name, "All hotels", target, scores, predictions))
        for hotel in sorted(set(hotels)):
            group = hotels == hotel
            details.append(summarize(name, hotel, target[group], scores[group], predictions[group]))
        for status in CASE_TYPES:
            group = statuses == status
            cases.append({
                "model": name, "outcome": status, "cases": int(group.sum()),
                "detected": int(predictions[group].sum()),
            })
        if name != BASELINE:
            probabilities[name] = scores
    return pd.DataFrame(details), pd.DataFrame(cases), probabilities


def run(input_path, selection_path, output):
    plan = json.loads(selection_path.read_text(encoding="utf-8"))
    raw, fingerprint = load_bookings(input_path)
    if plan["dataset_sha256"] != fingerprint or plan["test_start"] != TEST_START.date().isoformat():
        raise ValueError("The frozen model choices do not match this dataset and split.")
    choices = plan["models"]
    if set(choices) != set(default_estimators()) - {BASELINE}:
        raise ValueError("The model selection must include every trained classifier.")
    for config in choices.values():
        if config["features"] not in (FEATURES, [*FEATURES, "hotel"]) or not 0 <= config["threshold"] <= 1:
            raise ValueError("Invalid feature list or threshold in the model selection.")

    records, _ = annotate_bookings(raw)
    eligible = eligible_bookings(records)
    train = known_before(eligible, TEST_START)
    test = eligible.loc[eligible["arrival_date"].ge(TEST_START) & eligible["arrival_date"].lt(TEST_END)]
    check_outcome_timing(train)
    check_outcome_timing(test)
    details, cases, probabilities = evaluate(train, test, choices)
    output.mkdir(parents=True, exist_ok=True)
    details.to_csv(output / "test_metrics.csv", index=False)
    cases.to_csv(output / "test_outcomes.csv", index=False)
    plot_curves(test[TARGET].to_numpy(), probabilities, output)
    overall = details.loc[details["group"].eq("All hotels")]
    metrics = ["average_precision", "roc_auc", "accuracy", "precision", "recall", "f1"]
    print(overall.set_index("model")[metrics].to_string(float_format=lambda value: f"{value:.5f}"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Hotel Booking Demand ZIP or extracted CSV.")
    parser.add_argument("--selection", type=Path, default=Path(__file__).with_name("model_selection.json"))
    parser.add_argument("--output", type=Path, default=Path("final_outputs"))
    args = parser.parse_args()
    for path in (args.input, args.selection):
        if not path.is_file():
            parser.error(f"File not found at {path}.")
    run(args.input, args.selection, args.output)


if __name__ == "__main__":
    main()
