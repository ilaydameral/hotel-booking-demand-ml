"""Compare logistic regression and Random Forest using the same eight D−1 inputs."""

import argparse
from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from final_validate import CALENDAR_FEATURES, TARGET
from refine_features import BOOKING_FIELDS, MODEL_NAME, fit_feature_variants
from select_features import evaluate, load_development, summarize_validation


LOGISTIC_NAME = "Logistic Regression"


def score_models(train, valid, variants, parameters):
    features = variants[LOGISTIC_NAME]
    scores = fit_feature_variants(train, valid, {MODEL_NAME: variants[MODEL_NAME]}, parameters)
    categorical = [name for name in features if name in (*CALENDAR_FEATURES, "hotel", *BOOKING_FIELDS)]
    preprocessing = ColumnTransformer(
        [
            ("categories", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical),
            ("lead_time", StandardScaler(), ["lead_time"]),
        ],
        remainder="passthrough",
    )
    model = make_pipeline(preprocessing, LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000))
    model.fit(train[features], train[TARGET])
    scores[LOGISTIC_NAME] = model.predict_proba(valid[features])[:, 1]
    return scores


def run(input_path, prior_path, output):
    development, prior = load_development(input_path, prior_path)
    features = [*prior["features"], *BOOKING_FIELDS]
    variants = {MODEL_NAME: features, LOGISTIC_NAME: features}
    if development[features].isna().any().any():
        raise ValueError("The comparison requires complete values for the eight inputs.")

    scores, predictions = evaluate(development, variants, prior["parameters"], score_fold=score_models)
    scores, overview = summarize_validation(scores, predictions, variants)
    output.mkdir(parents=True, exist_ok=True)
    scores.rename(columns={"features": "model"}).to_csv(output / "validation.csv", index=False)
    overview = overview.rename(columns={"features": "model"})
    overview.to_csv(output / "summary.csv", index=False)
    print(overview.to_string(index=False, float_format=lambda value: f"{value:.5f}"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Hotel Booking Demand ZIP or extracted CSV.")
    parser.add_argument("--prior", type=Path, default=Path(__file__).with_name("model_selection.json"))
    parser.add_argument("--output", type=Path, default=Path("final_outputs/logistic_comparison"))
    args = parser.parse_args()
    for path in (args.input, args.prior):
        if not path.is_file():
            parser.error(f"File not found at {path}.")
    run(args.input, args.prior, args.output)


if __name__ == "__main__":
    main()
