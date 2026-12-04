"""Reproduce CME 4403 Phase 1 tables, figures, and preparation checks.

Setup: python -m pip install pandas numpy scikit-learn "matplotlib>=3.10"
Run:   python phase1_hotel_bookings.py [hotel_bookings.csv or Kaggle ZIP]
Without an input path, look for the Kaggle ZIP beside the script or under data/.
"""

import argparse
import json
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import matplotlib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import MinMaxScaler, StandardScaler

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MaxNLocator

MONTHS = {
    name: index for index, name in enumerate(
        ("January", "February", "March", "April", "May", "June", "July",
         "August", "September", "October", "November", "December"), start=1
    )
}
NUMERIC = (
    "lead_time", "stays_in_weekend_nights", "stays_in_week_nights", "adults", "children",
    "babies", "previous_cancellations", "previous_bookings_not_canceled", "booking_changes",
    "days_in_waiting_list", "adr", "required_car_parking_spaces", "total_of_special_requests",
)
CATEGORICAL = (
    "hotel", "is_canceled", "arrival_date_year", "arrival_date_month", "arrival_date_week_number",
    "arrival_date_day_of_month", "meal", "country", "market_segment", "distribution_channel",
    "is_repeated_guest", "reserved_room_type", "assigned_room_type", "deposit_type", "agent",
    "company", "customer_type", "reservation_status",
)
DATE = "reservation_status_date"
LABEL_BY_STATUS = {"Check-Out": 0, "Canceled": 1, "No-Show": 1}
FEATURES = ["lead_time", "arrival_month", "arrival_weekday", "is_repeated_guest"]
TRAIN_START_OF_VALIDATION = pd.Timestamp("2016-04-01")
TEST_START = pd.Timestamp("2017-04-01")
SEED = 42
HOTELS = ("City Hotel", "Resort Hotel")
COLORS = ("tab:blue", "tab:orange")
LEAD_BINS = [1, 7, 30, 90, 180, float("inf")]
LEAD_LABELS = ["2–7", "8–30", "31–90", "91–180", "181+"]


def load_bookings(path):
    if path.suffix.lower() == ".zip":
        with ZipFile(path) as archive:
            content = archive.read("hotel_bookings.csv")
    else:
        content = path.read_bytes()
    raw = pd.read_csv(BytesIO(content))
    required = set(NUMERIC + CATEGORICAL + (DATE,))
    missing_columns = required.difference(raw.columns)
    if missing_columns:
        raise ValueError(f"Missing dataset columns: {', '.join(sorted(missing_columns))}")
    return raw, sha256(content).hexdigest()


def quality_tables(raw):
    """Profile original values before any preparation."""
    numeric = raw[list(NUMERIC)]
    summary = numeric.describe().T
    summary.insert(1, "missing_pct", numeric.isna().mean() * 100)
    summary.insert(2, "distinct", numeric.nunique())
    summary = summary[["count", "missing_pct", "distinct", "min", "25%", "mean", "50%", "75%", "max", "std"]]
    summary = summary.assign(
        skewness=numeric.skew(),
        p99=numeric.quantile(.99),
        zero_pct=100 * numeric.eq(0).sum() / summary["count"],
    )
    categorical = []
    for column in CATEGORICAL:
        values = raw[column]
        counts = values.value_counts()
        row = {
            "column": column, "non_null": int(values.count()),
            "missing_pct": float(values.isna().mean() * 100), "distinct": len(counts)
        }
        for rank, (category, count) in enumerate(counts.head(2).items(), start=1):
            row[f"mode_{rank}"] = str(category)
            row[f"count_{rank}"] = int(count)
            row[f"pct_{rank}"] = float(count / values.count() * 100)
        categorical.append(row)
    return summary, pd.DataFrame(categorical).set_index("column")


def annotate_bookings(raw):
    records = raw.copy()
    records["arrival_date"] = pd.to_datetime({
        "year": raw["arrival_date_year"], "month": raw["arrival_date_month"].map(MONTHS),
        "day": raw["arrival_date_day_of_month"],
    }, errors="coerce")
    records["status_date"] = pd.to_datetime(raw[DATE], format="%Y-%m-%d", errors="coerce")
    records["prediction_date"] = records["arrival_date"] - pd.Timedelta(days=1)
    inferred_booking_date = records["arrival_date"] - pd.to_timedelta(raw["lead_time"], unit="D")
    expected_label = raw["reservation_status"].map(LABEL_BY_STATUS)
    checks = {
        "invalid_arrival_date": int(records["arrival_date"].isna().sum()),
        "invalid_status_date": int(records["status_date"].isna().sum()),
        "missing_lead_time": int(raw["lead_time"].isna().sum()),
        "negative_lead_time": int(raw["lead_time"].lt(0).sum()),
        "status_before_inferred_booking": int(records["status_date"].lt(inferred_booking_date).sum()),
        "label_status_mismatch": int(raw["is_canceled"].ne(expected_label).sum()),
    }
    if any(checks.values()):
        raise ValueError(f"Input failed date or target consistency checks: {checks}")
    records["arrival_month"] = records["arrival_date"].dt.month
    records["arrival_weekday"] = records["arrival_date"].dt.day_of_week
    records["repeated_row"] = raw.duplicated()
    guests = raw[["adults", "children", "babies"]].sum(axis=1, min_count=3)
    nights = raw["stays_in_weekend_nights"] + raw["stays_in_week_nights"]
    records["zero_guests"] = guests.eq(0)
    records["zero_nights"] = nights.eq(0)
    records["negative_adr"] = raw["adr"].lt(0)
    return records, checks


def eligible_bookings(records, minimum_lead=2):
    # The retrospective eligibility rule is an approximation at calendar-day resolution.
    return records.loc[
        records["lead_time"].ge(minimum_lead) & records["status_date"].ge(records["arrival_date"])
    ]


def known_before(cohort, first_validation_arrival):
    first_prediction = first_validation_arrival - pd.Timedelta(days=1)
    return cohort.loc[
        cohort["arrival_date"].lt(first_validation_arrival) & cohort["status_date"].lt(first_prediction)
    ]


def count_outcomes(frame):
    return {"rows": len(frame), "positive": int(frame["is_canceled"].sum())}


def iqr_summary(values):
    # LAB3: detect outliers with the interquartile range (IQR).
    q1 = values.quantile(0.25)
    q3 = values.quantile(0.75)
    iqr = q3 - q1
    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr
    outliers = (values < lower_bound) | (values > upper_bound)
    return {
        "q1": q1, "q3": q3,
        "lower": lower_bound, "upper": upper_bound,
        "flagged": int(outliers.sum()),
    }


def sampling_examples(first_train, output):
    # LAB3: draw class samples using NumPy; only sample training observations.
    positives = first_train[first_train["is_canceled"] == 1]
    negatives = first_train[first_train["is_canceled"] == 0]
    if positives.empty or negatives.empty:
        raise ValueError("Sampling comparison requires both classes in the training window.")

    rng = np.random.default_rng(SEED)
    target_size = min(2000, len(first_train))
    n_positive = round(target_size * len(positives) / len(first_train))
    n_negative = target_size - n_positive

    positive_index = rng.choice(positives.index.to_numpy(), size=n_positive, replace=False)
    negative_index = rng.choice(negatives.index.to_numpy(), size=n_negative, replace=False)
    stratified = first_train.loc[np.concatenate([positive_index, negative_index])]

    # Random under-sampling: reduce the majority class.
    minority = positives if len(positives) < len(negatives) else negatives
    majority = negatives if len(positives) < len(negatives) else positives
    under_index = rng.choice(majority.index.to_numpy(), size=len(minority), replace=False)
    undersampled = pd.concat([minority, majority.loc[under_index]])

    # Random over-sampling: repeat minority rows with replacement.
    extra_index = rng.choice(
        minority.index.to_numpy(), size=len(majority) - len(minority), replace=True
    )
    oversampled = pd.concat([first_train, minority.loc[extra_index]])

    examples = {
        "Original training": first_train,
        "Stratified sample": stratified,
        "Random under-sampling": undersampled,
        "Random over-sampling": oversampled,
    }
    counts = pd.DataFrame.from_dict(
        {method: count_outcomes(data) for method, data in examples.items()}, orient="index"
    )
    counts["negative"] = counts["rows"] - counts["positive"]
    counts["positive_pct"] = 100 * counts["positive"] / counts["rows"]
    counts[["negative", "positive", "rows", "positive_pct"]].to_csv(
        output / "sampling_comparison.csv", index_label="method", float_format="%.8f"
    )
    return count_outcomes(stratified)


def preparation_examples(first_train, development, output):
    """Show LAB3 preprocessing methods, fitted only on the first training window."""
    prepared = development[FEATURES + ["country", "children", "agent", "company"]].copy()

    # Categorical missing values: use an explicit category.
    prepared["country"] = development["country"].fillna("Unknown")
    for column in ("agent", "company"):
        prepared[column] = development[column].astype("Int64").astype("string").fillna("Not applicable")

    # LAB3: fit the median imputer using training data only.
    imputer = SimpleImputer(strategy="median")
    imputer.fit(first_train[["children"]])
    prepared["children"] = imputer.transform(development[["children"]]).ravel()
    children_median = float(imputer.statistics_[0])

    # LAB3: learn scaling parameters from training, apply to development.
    lead = first_train["lead_time"]
    minmax_scaler = MinMaxScaler()
    standard_scaler = StandardScaler()
    minmax_scaler.fit(first_train[["lead_time"]])
    standard_scaler.fit(first_train[["lead_time"]])
    prepared["lead_time_minmax"] = minmax_scaler.transform(
        development[["lead_time"]]
    ).ravel()
    prepared["lead_time_z"] = standard_scaler.transform(
        development[["lead_time"]]
    ).ravel()

    low = int(minmax_scaler.data_min_[0])
    high = int(minmax_scaler.data_max_[0])
    mean = float(standard_scaler.mean_[0])
    std = float(standard_scaler.scale_[0])
    lead_median = float(lead.median())

    # LAB3: IQR outliers; demonstrate clipping without changing raw lead time.
    lead_outliers = iqr_summary(lead)
    prepared["lead_time_clamped_example"] = prepared["lead_time"].clip(
        lead_outliers["lower"], lead_outliers["upper"]
    )

    # Binning: fixed ranges and two alternative binning methods.
    prepared["lead_time_band"] = pd.cut(prepared["lead_time"], LEAD_BINS, labels=LEAD_LABELS)
    prepared.head(12).to_csv(output / "prepared_example.csv", index=False)
    bins_by_method = {
        "Fixed days": pd.cut(lead, LEAD_BINS, labels=LEAD_LABELS),
        "Equal width": pd.cut(lead, bins=5),
        "Equal frequency": pd.qcut(lead, q=5, duplicates="drop"),
    }
    bin_counts = {method: bins.value_counts(sort=False) for method, bins in bins_by_method.items()}
    pd.concat([
        counts.rename("rows").to_frame().assign(method=method)
        for method, counts in bin_counts.items()
    ]).to_csv(output / "bin_comparison.csv", index_label="interval")

    return {
        "lead_min": low, "lead_max": high, "lead_median": lead_median,
        "scaled_median": float((lead_median - low) / (high - low)),
        "standardized_median": float((lead_median - mean) / std),
        "lead_train_mean": mean, "lead_train_std": std,
        "lead_clip_upper": float(lead_outliers["upper"]),
        "lead_clip_changed_train": lead_outliers["flagged"],
        "children_train_median": children_median,
        "first_train": count_outcomes(first_train), "sample": sampling_examples(first_train, output),
        "development_missing_before": {c: int(development[c].isna().sum()) for c in
                                       ("country", "children", "agent", "company")},
        "development_missing_after": {c: int(prepared[c].isna().sum()) for c in
                                      ("country", "children", "agent", "company")},
        "fixed_bin_rows": bin_counts["Fixed days"].astype(int).tolist(),
        "equal_width_bin_rows": bin_counts["Equal width"].astype(int).tolist(),
        "equal_frequency_bin_rows": bin_counts["Equal frequency"].astype(int).tolist(),
    }


def plot_figures(raw, hotel_outcomes, lead_rates, output):
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9.5, "axes.titleweight": "bold",
        "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
    })
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 2.7), layout="constrained")
    histogram, box = axes
    histogram.hist(raw["lead_time"].dropna(), bins=range(0, 751, 25), color=COLORS[0],
                   edgecolor="white", linewidth=.35)
    histogram.set(title="Booking lead time", xlabel="Days (25-day bins)", ylabel="Bookings")
    histogram.set_xticks(range(0, 751, 150))
    group_adr = [raw.loc[raw["hotel"].eq(hotel), "adr"].dropna() for hotel in HOTELS]
    boxplot = box.boxplot(group_adr, orientation="horizontal", showfliers=False, patch_artist=True,
                          medianprops={"color": "black", "linewidth": 1.7})
    for patch, color in zip(boxplot["boxes"], COLORS):
        patch.set_facecolor(color)
    box.set_yticks([1, 2], HOTELS)
    box.set(title="Average daily rate by hotel", xlabel="ADR", xlim=(0, 300))
    histogram.grid(axis="y", alpha=.23)
    box.grid(axis="x", alpha=.23)
    fig.savefig(output / "fig1_distributions.png", dpi=220)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(8.5, 2.9), layout="constrained")
    outcomes, rates = axes
    for hotel, color, offset in zip(HOTELS, COLORS, (-.19, .19)):
        values = hotel_outcomes.loc[hotel, ["arrival_cancel_pct", "no_show_pct"]]
        bars = outcomes.bar([offset, 1 + offset], values, width=.34, color=color)
        outcomes.bar_label(bars, labels=[f"{value:.2f}" for value in values], padding=2, fontsize=8)
        bands = lead_rates.loc[hotel].reindex(LEAD_LABELS)
        rates.bar([i + offset for i in range(len(LEAD_LABELS))], bands["rate_pct"],
                  width=.34, color=color, label=hotel)
    outcomes.set_xticks([0, 1], ["Arrival-day cancellation", "No-show"])
    outcomes.set(title="Outcomes by hotel", ylabel="Share of eligible bookings (%)", ylim=(0, 2.5))
    rates.set_xticks(range(len(LEAD_LABELS)), LEAD_LABELS)
    rates.set(title="Combined risk by lead time", ylabel="Positive outcomes (%)", xlabel="Days")
    rates.legend(frameon=False, fontsize=8, loc="upper right")
    for axis in axes:
        axis.grid(axis="y", alpha=.23)
    fig.savefig(output / "fig2_relationships.png", dpi=220)
    plt.close(fig)


def plot_numeric_relationship(development, output):
    # Use one stated viewing range for the scatter and correlation; retain these
    # records in the cohort regardless of whether they are within that range.
    visible = development.loc[development["adr"].between(0, 300)]
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 2.15), sharex=True, sharey=True, layout="constrained")
    results = {}
    for axis, hotel, color in zip(axes, HOTELS, COLORS):
        pairs = visible.loc[visible["hotel"].eq(hotel), ["lead_time", "adr"]].dropna()
        sample = pairs.sample(n=min(1800, len(pairs)), random_state=SEED)
        results[hotel] = {
            "pairs": len(pairs), "plotted": len(sample),
            "pearson_r": pairs["lead_time"].corr(pairs["adr"]),
        }
        axis.scatter(sample["lead_time"], sample["adr"], color=color, s=7, alpha=.25, linewidths=0)
        axis.set(title=hotel, xlabel="Lead time (days)", ylim=(0, 300))
        axis.grid(alpha=.2)
    axes[0].set_ylabel("Average daily rate")
    fig.savefig(output / "fig3_lead_time_and_adr.png", dpi=220)
    plt.close(fig)
    return pd.DataFrame.from_dict(results, orient="index").rename_axis("hotel")


def plot_correlation_matrix(development, output):
    labels = {
        "lead_time": "Lead time",
        "is_repeated_guest": "Repeat guest",
        "previous_cancellations": "Prior cancellations",
        "previous_bookings_not_canceled": "Prior non-cancels",
        "stays_in_weekend_nights": "Weekend nights",
        "stays_in_week_nights": "Weekday nights",
        "adults": "Adults",
        "children": "Children",
        "babies": "Babies",
        "is_canceled": "Target",
    }
    # The matrix uses original values and natural class proportions.
    complete = development[list(labels)].dropna()
    correlation = complete.corr(method="pearson")
    correlation.to_csv(output / "pearson_correlation.csv", index_label="feature", float_format="%.8f")

    fig, axis = plt.subplots(figsize=(8.5, 6.9), layout="constrained")
    image = axis.imshow(correlation, cmap="coolwarm", vmin=-1, vmax=1)
    ticks = range(len(labels))
    axis.set_xticks(ticks, labels.values(), rotation=38, ha="right", rotation_mode="anchor")
    axis.set_yticks(ticks, labels.values())
    axis.tick_params(axis="both", length=0, labelsize=9)
    for i, row in enumerate(correlation.to_numpy()):
        for j, value in enumerate(row):
            axis.text(j, i, f"{value:.3f}", ha="center", va="center",
                      fontsize=8, color="white" if abs(value) > .65 else "black")
    fig.colorbar(image, ax=axis, fraction=.042, pad=.035, label="Pearson r")
    fig.savefig(output / "fig4_pearson_correlation.png", dpi=220)
    plt.close(fig)
    return len(complete)


def plot_quality_distributions(raw, output):
    """Make the single-feature plots that accompany the quality tables."""
    fig, axes = plt.subplots(5, 3, figsize=(9, 9.5), layout="constrained")
    for axis, column in zip(axes.flat, NUMERIC):
        axis.hist(raw[column].dropna(), bins=20, color=COLORS[0], edgecolor="white", linewidth=.4)
        axis.set_title(column.replace("_", " "), fontsize=9)
        axis.tick_params(labelsize=8)
        axis.grid(axis="y", alpha=.19)
    for axis in axes.flat[len(NUMERIC):]:
        axis.set_visible(False)
    fig.supylabel("Bookings", fontsize=10)
    fig.savefig(output / "appendix_numeric_distributions.png", dpi=200)
    plt.close(fig)

    for start in range(0, len(CATEGORICAL), 9):
        fig, axes = plt.subplots(3, 3, figsize=(9, 7.65), layout="constrained")
        for axis, column in zip(axes.flat, CATEGORICAL[start:start + 9]):
            counts = raw[column].value_counts()
            top = counts.head(5).copy()
            top.index = [str(value).removesuffix(".0") for value in top.index]
            other = counts.iloc[5:].sum()
            missing = raw[column].isna().sum()
            if other:
                top.loc["Other observed"] = other
            if missing:
                top.loc["Not applicable" if column in {"agent", "company"} else "Missing"] = missing
            axis.barh(top.index, top.values, color=COLORS[0])
            axis.invert_yaxis()
            axis.set_title(column.replace("_", " "), fontsize=9)
            axis.tick_params(labelsize=7.5)
            axis.xaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
            axis.xaxis.set_major_formatter(FuncFormatter(
                lambda value, _: f"{value / 1000:g}k" if value >= 1000 else f"{value:g}"
            ))
            axis.grid(axis="x", alpha=.19)
        fig.supxlabel("Bookings (k = 1,000)", fontsize=10)
        fig.savefig(output / f"appendix_categorical_distributions_{start // 9 + 1}.png", dpi=200)
        plt.close(fig)


def run(path, output):
    output.mkdir(parents=True, exist_ok=True)
    raw, fingerprint = load_bookings(path)
    numeric, categorical = quality_tables(raw)
    records, checks = annotate_bookings(raw)
    cohort = eligible_bookings(records)
    first_train = known_before(cohort, TRAIN_START_OF_VALIDATION)
    development = known_before(cohort, TEST_START)
    heldout = cohort.loc[cohort["arrival_date"].ge(TEST_START)]
    splits = {
        "Raw bookings": raw, "Raw, exact rows counted once": records.loc[~records["repeated_row"]],
        "D-1 cohort": cohort, "D-1, exact rows counted once": cohort.loc[~cohort["repeated_row"]],
        "D-1, including one-day lead": eligible_bookings(records, minimum_lead=1),
        "First training window": first_train, "Development, labels known": development,
        "Earlier arrivals, label not yet known": cohort.loc[
            cohort["arrival_date"].lt(TEST_START) & cohort["status_date"].ge(TEST_START - pd.Timedelta(days=1))
        ], "Final test window (support only)": heldout,
    }
    split_summary = pd.DataFrame({name: count_outcomes(frame) for name, frame in splits.items()}).T
    split_summary["positive_pct"] = split_summary["positive"] / split_summary["rows"] * 100
    status_counts = pd.crosstab(cohort["hotel"], cohort["reservation_status"])
    support = pd.concat({
        "Raw": raw.groupby("hotel")["is_canceled"].agg(rows="size", positive="sum"),
        "D-1": cohort.groupby("hotel")["is_canceled"].agg(rows="size", positive="sum"),
        "Development": development.groupby("hotel")["is_canceled"].agg(rows="size", positive="sum"),
    }, names=["dataset"])
    support["positive_pct"] = support["positive"] / support["rows"] * 100

    iqr = pd.DataFrame({column: iqr_summary(raw[column]) for column in ("lead_time", "adr")}).T

    outcomes = pd.crosstab(development["hotel"], development["reservation_status"]).reindex(
        columns=["Canceled", "No-Show", "Check-Out"], fill_value=0
    )
    bookings_per_hotel = outcomes.sum(axis=1)
    outcomes["arrival_cancel_pct"] = 100 * outcomes["Canceled"] / bookings_per_hotel
    outcomes["no_show_pct"] = 100 * outcomes["No-Show"] / bookings_per_hotel
    bands = pd.cut(development["lead_time"], LEAD_BINS, labels=LEAD_LABELS).rename("lead_band")
    lead_rates = development.groupby(["hotel", bands], observed=True)["is_canceled"].agg(
        rows="size", positive="sum"
    )
    lead_rates["rate_pct"] = 100 * lead_rates["positive"] / lead_rates["rows"]

    tables = {
        "numeric_quality": numeric, "categorical_quality": categorical, "split_summary": split_summary,
        "hotel_support": support, "status_by_label": pd.crosstab(raw["reservation_status"], raw["is_canceled"]),
        "cohort_status": status_counts, "iqr_flags": iqr, "hotel_outcomes": outcomes,
        "lead_time_rates": lead_rates, "deposit_check": pd.crosstab(raw["deposit_type"], raw["is_canceled"]),
    }
    for name, table in tables.items():
        table.to_csv(output / f"{name}.csv", float_format="%.8f")
    measured = {
        "csv_sha256": fingerprint, "rows": len(raw), "columns": len(raw.columns),
        "arrival_min": str(records["arrival_date"].min().date()),
        "arrival_max": str(records["arrival_date"].max().date()),
        "status_date_distinct": int(records["status_date"].nunique()),
        "status_date_min": str(records["status_date"].min().date()),
        "status_date_max": str(records["status_date"].max().date()),
        "missing_raw": {c: int(n) for c, n in raw.isna().sum().items() if n},
        "consistency_checks": checks, "extra_matching_rows": int(records["repeated_row"].sum()),
        "negative_adr": int(records["negative_adr"].sum()), "zero_adr": int(raw["adr"].eq(0).sum()),
        "adr_above_chart_limit": int(raw["adr"].gt(300).sum()),
        "arrival_day_positives": int((cohort["is_canceled"].eq(1)
                                     & cohort["status_date"].eq(cohort["arrival_date"])).sum()),
        "zero_guests": int(records["zero_guests"].sum()), "zero_nights": int(records["zero_nights"].sum()),
        "preparation": preparation_examples(first_train, development, output),
    }
    plot_figures(raw, outcomes, lead_rates, output)
    plot_numeric_relationship(development, output).to_csv(
        output / "numeric_relationship.csv", float_format="%.8f"
    )
    measured["correlation_rows"] = plot_correlation_matrix(development, output)
    plot_quality_distributions(raw, output)
    (output / "measurements.json").write_text(json.dumps(measured, indent=2), encoding="utf-8")
    print(split_summary.round(3).to_string())
    print(f"\nReports and figures saved to {output.resolve()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", nargs="?", type=Path)
    parser.add_argument("--output", type=Path, default=Path("phase1_outputs"))
    args = parser.parse_args()
    root = Path(__file__).parent
    archive = root / "data" / "hotel-booking-demand.zip"
    if args.input is None and not archive.is_file():
        archive = root / archive.name
    path = args.input if args.input is not None else archive
    if not path.is_file():
        parser.error(f"Dataset not found at {path}. Pass the path to the Kaggle ZIP or extracted CSV.")
    run(path, args.output)


if __name__ == "__main__":
    main()
