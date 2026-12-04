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
