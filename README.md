# Hotel Booking Demand

CME 4403 · Introduction to Machine Learning

The project estimates the risk of arrival-day cancellation or no-show among bookings that appear open one day before scheduled arrival. The Phase 1 rule uses bookings made at least two days earlier whose final status date is on or after arrival. The data contain two Portuguese hotels.

## Run Phase 1

Download [Hotel Booking Demand](https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand) and place the ZIP in `data/hotel-booking-demand.zip`. The script also accepts an explicit path to the ZIP or the extracted CSV.

```sh
python -m pip install -r requirements.txt
python phase1_hotel_bookings.py data/hotel-booking-demand.zip
```

The script writes data-quality checks, cohort counts, preprocessing examples and plots to `phase1_outputs/`. Phase 1 found 67,617 eligible bookings and 1,505 late cancellations or no-shows. The April–August 2017 test period is reserved for final evaluation.

## Run the first model comparison

```sh
python final_validate.py data/hotel-booking-demand.zip
```

The script compares a historical-prevalence baseline, Decision Tree, Random Forest and Gaussian Naive Bayes. It uses four expanding training windows with quarterly validation from April 2016 through March 2017. Bookings enter training only when their outcomes were available before the first prediction day of the validation window. Calendar encoding is fitted within each training fold. The models use lead time, arrival month, arrival weekday and previous-guest status.

`final_outputs/` contains fold counts, per-fold Average Precision and ROC AUC, and a summary with equal weight per fold. This command uses the development period.

### Untuned validation results

| Model | Apr–Jun 2016 AP | Jul–Sep 2016 AP | Oct–Dec 2016 AP | Jan–Mar 2017 AP | Mean AP | Mean ROC AUC |
|---|---:|---:|---:|---:|---:|---:|
| Historical prevalence | 0.02054 | 0.01569 | 0.01979 | 0.02968 | 0.02142 | 0.50000 |
| Decision Tree | 0.02242 | 0.01637 | 0.02046 | 0.05647 | 0.02893 | 0.53824 |
| Random Forest | 0.02275 | 0.01790 | 0.02053 | 0.08923 | 0.03760 | 0.54324 |
| Gaussian Naive Bayes | 0.02725 | 0.01835 | 0.02354 | 0.02596 | 0.02378 | 0.54181 |

Gaussian Naive Bayes has the highest AP in the first three iterations. Random Forest leads in mean AP because of the final iteration. The January–March 2017 window excludes the 479 bookings whose outcomes had yet to be recorded at the final development cutoff. These results use Python 3.14, pandas 3.1.0 and scikit-learn 1.9.1.

## Tune the models and compare the hotel feature

```sh
python final_experiment.py data/hotel-booking-demand.zip
```

The search uses the same four chronological folds and selects parameters by mean Average Precision. It then fits the same selected parameters with and without the one-hot encoded hotel field. The model uses the hotel field if mean AP increases. The F1 threshold for each chosen model comes from pooled out-of-fold predictions. Exact F1 ties use the highest threshold.

| Model | Selected parameters | Untuned AP | Tuned AP with four inputs | Tuned AP including hotel |
|---|---|---:|---:|---:|
| Decision Tree | `max_depth=10`, `min_samples_leaf=1` | 0.02893 | **0.03858** | 0.03832 |
| Random Forest | `n_estimators=200`, `min_samples_leaf=50` | 0.03760 | 0.04123 | **0.04143** |
| Gaussian Naive Bayes | `var_smoothing=0.00001` | 0.02378 | 0.02480 | **0.02748** |

The parameter search and hotel comparison are written to CSV. [model_selection.json](model_selection.json) records the choices made before scoring the final test set.

## Evaluate the frozen models

```sh
python final_test.py data/hotel-booking-demand.zip
```

The models are refitted on 51,627 eligible bookings with outcomes available before the test cutoff. The April–August 2017 test set contains 15,511 bookings and 269 positives. The reference assigns the training prevalence as its score and uses a 0.5 threshold. Classifiers apply the thresholds recorded in the frozen selection file.

| Model | AP | ROC AUC | Accuracy | True alerts | False alerts |
|---|---:|---:|---:|---:|---:|
| Historical prevalence | 0.01734 | 0.50000 | 98.27% | 0 | 0 |
| Decision Tree | 0.02131 | 0.56829 | 98.25% | 0 | 2 |
| Random Forest | 0.02326 | 0.58360 | 98.21% | 0 | 8 |
| Gaussian Naive Bayes | 0.02099 | 0.56735 | 98.27% | 0 | 0 |

Random Forest has the highest AP and ROC AUC for both hotels combined. At the validation-selected thresholds, all classifiers have zero recall and miss all 97 arrival-day cancellations and 172 no-shows. The group breakdown and confusion counts are in [test_metrics.csv](results/test_metrics.csv), and the outcome breakdown is in [test_outcomes.csv](results/test_outcomes.csv).

![Precision–recall and ROC curves on the 2017 test set](results/test_curves.png)

## Refine the Random Forest inputs

```sh
python refine_features.py data/hotel-booking-demand.zip
```

This follow-up keeps the D−1 target, eligible bookings, four validation windows and the previously chosen Random Forest settings (200 trees, at least 50 samples per leaf). Each row of the comparison uses the same bookings. Preprocessing is fitted within the training split.

1. **Prior features.** Lead time, arrival month, weekday, repeated-guest flag and hotel.
2. **Booking context.** Add distribution channel, market segment and reserved room type. The [dataset documentation](https://doi.org/10.1016/j.dib.2018.11.126) describes these fields and the use of booking change logs where available when reconstructing the record before arrival. Assigned room type, deposit type, booking changes and the reservation outcome fields are excluded.
3. **Booking context + recent rates.** Add the positive share among eligible bookings resolved in the previous 90 days, for the same hotel and for the same hotel and market segment. Each group rate is shrunk toward the pooled rate with a weight equivalent to 50 bookings. A training row uses outcomes strictly before its D−1 date. Validation and test use the history available before the period's first prediction date, held fixed across that period.

| Features | Apr–Jun 2016 AP | Jul–Sep 2016 AP | Oct–Dec 2016 AP | Jan–Mar 2017 AP | Mean validation AP | Follow-up AP | Follow-up ROC AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| Prior features | 0.02894 | 0.02541 | 0.02642 | 0.08495 | 0.04143 | 0.02326 | 0.58360 |
| **Booking context** | 0.06952 | 0.03047 | 0.02990 | 0.06748 | **0.04934** | 0.02563 | 0.59736 |
| Booking context + recent rates | 0.06070 | 0.03147 | 0.03055 | 0.03387 | 0.03915 | 0.02746 | 0.60585 |

Booking context alone leads on mean validation AP and improves on the prior features in three of four windows. The validation-selected threshold for this variant catches 1 of 269 positive cases and generates 20 false alerts in the follow-up. The paired AP gain over the prior features is 0.00238. Its 95% interval is −0.00772 to 0.01170, based on 1,000 paired resamples of the 23 arrival-week blocks from April through August 2017. This period was already evaluated in the original study, so the follow-up is exploratory. The validation results support choosing booking context for this comparison. The follow-up provides limited evidence of a repeatable gain and shows weak alert performance.

The [fold scores](results/refinement/validation.csv), [validation choices](results/refinement/validation_selection.json), [follow-up metrics](results/refinement/test_metrics.csv) and [paired intervals](results/refinement/paired_weekly_ap.csv) contain the underlying results.

## Check individual booking fields and guest history

```sh
python select_features.py data/hotel-booking-demand.zip
```

This comparison refits the same Random Forest on the same four development splits for each feature set. The reference uses eight booking fields. The ablations remove distribution channel, market segment, reserved room type, or channel and segment together. A separate comparison adds the published counts of previous cancellations and previous uncanceled bookings to the eight-field reference. These counts describe previous booking behavior. The CSV has no event timestamps for the individual prior bookings from which the counts were derived.

The primary metric is Average Precision, with equal weight per quarter. Each bootstrap draw samples whole arrival weeks within each quarter and uses the same sampled rows for all variants. The intervals describe paired differences on these development predictions. The April–August 2017 test period remains outside this comparison.

| Feature set | Mean validation AP | AP change vs. reference | Quarters with higher AP |
|---|---:|---:|---:|
| Eight booking fields | 0.04934 | Reference | — |
| Remove distribution channel | 0.03951 | −0.00983 | 0 of 4 |
| Remove market segment | 0.04925 | −0.00010 | 1 of 4 |
| Remove reserved room type | 0.04276 | −0.00658 | 1 of 4 |
| Remove channel and segment together | 0.04167 | −0.00768 | 1 of 4 |
| Add guest history | 0.04669 | −0.00265 | 1 of 4 |

Removing distribution channel lowers AP in all four quarters. Removing reserved room type lowers it in three. Removing market segment alone has a near-zero mean AP change and lowers mean ROC AUC from 0.63469 to 0.61225. Guest history lowers mean AP and has no consistent gain across quarters. The eight-field model is preferred within this exploratory comparison.

[Quarterly results](results/feature_selection/validation.csv), [paired intervals](results/feature_selection/summary.csv) and [guest-history coverage](results/feature_selection/guest_history_support.csv) are available as CSV.

### Special-request sensitivity analysis

```sh
python select_features.py data/hotel-booking-demand.zip --special-requests
```

This run adds one binary input, whether `total_of_special_requests` is greater than zero, to the same eight fields. In the development set, 495 of 26,064 bookings with a request were positive (1.90%), compared with 741 of 25,563 without a request (2.90%). The published data do not provide a timestamp for each request. The comparison therefore tests the reported field as a sensitivity analysis of feature availability at D−1.

| Features | Apr–Jun 2016 AP | Jul–Sep 2016 AP | Oct–Dec 2016 AP | Jan–Mar 2017 AP | Mean AP | Mean ROC AUC |
|---|---:|---:|---:|---:|---:|---:|
| Eight booking fields | 0.06952 | 0.03047 | 0.02990 | 0.06748 | **0.04934** | 0.63469 |
| Add the special-request flag | 0.05629 | 0.03185 | 0.03129 | 0.06826 | 0.04692 | 0.64171 |

The flag slightly improved AP in three quarters and produced a larger drop in April–June 2016. Mean AP decreased by 0.00242, with a paired 95% bootstrap interval of −0.01051 to 0.00368. The eight booking fields remain the preferred inputs for this comparison. All results are from development folds.

[Quarterly results](results/special_requests/validation.csv), [paired intervals](results/special_requests/summary.csv) and [request counts](results/special_requests/special_request_support.csv) are available as CSV.

## Compare Logistic Regression with Random Forest

```sh
python compare_logistic.py data/hotel-booking-demand.zip
```

The two models use the same eight booking fields, training rows and four chronological validation windows. Random Forest retains its selected settings. Logistic Regression uses L2 regularization with `C=1` and the LBFGS solver. Within each training split, it fits the categorical encoding and standardizes lead time. Both models use the observed class proportions.

| Model | Apr–Jun 2016 AP | Jul–Sep 2016 AP | Oct–Dec 2016 AP | Jan–Mar 2017 AP | Mean AP | Mean ROC AUC |
|---|---:|---:|---:|---:|---:|---:|
| **Random Forest** | 0.06952 | 0.03047 | 0.02990 | 0.06748 | **0.04934** | **0.63469** |
| Logistic Regression | 0.04164 | 0.02316 | 0.03834 | 0.03032 | 0.03337 | 0.58607 |

Logistic Regression leads on AP in one window. Its mean AP difference relative to Random Forest is −0.01598, with a paired 95% arrival-week bootstrap interval of −0.04025 to 0.00211. The observed development scores favor Random Forest. This follow-up uses development folds only.

[Quarterly scores](results/logistic_comparison/validation.csv) and the [summary](results/logistic_comparison/summary.csv) are available as CSV.
