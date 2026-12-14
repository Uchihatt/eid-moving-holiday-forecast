# Forecasting around Eid

**Problem.** Eid moves about 11 days earlier each year. Seasonality learned on the January-December calendar cannot follow it.

**Method.** Simulation with known ground truth (no real company data): daily unit sales of a clothing retailer, 2018-2025, with weekday pattern, mild yearly season, 8% growth, noise, a Ramadan build-up, a peak of 3x the night before Eid al-Fitr, a slump after, and a smaller Eid al-Adha effect. Each method forecasts a full year from earlier years only, for 2022-2025.

| Method | 10 days before Eid | Days 3-12 after Eid | Average weekly error |
|---|---|---|---|
| Same week last year, grown | -47% | +125% | 12% |
| Calendar model (trend, weekday, Fourier yearly terms) | -51% | +48% | 9% |
| Last year aligned by days to Eid, grown | -5% | -1% | 7% |
| Calendar model plus a term per Eid day | +1% | +0% | 4% |

Forecast minus actual, average of four test years.

**Robustness.** 300 random settings (Eid peak, slump, noise, growth): the aligned rule beat the calendar model before Eid in 100%; the full model beat the rule before Eid in 83% and on weekly error in 100%.

**Run.** `pip install -r requirements.txt`, then `python model.py`. Writes `results.json`, `simulated_sales.csv`, `carousel.pdf` and `png/`.

**Caveats.** The size of the Eid effect is my choice and its shape repeats every year. The full model matches how the data was generated, so its score is a best case. The aligned rule ignores the weekday Eid falls on. Eid dates are approximate Pakistan dates; moon sighting can move them by a day.
