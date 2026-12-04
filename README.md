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
