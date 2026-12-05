# Pre-specified Confirmatory Test: Wind and Aircraft-Day Events

Written: 2026-12-03, before any analysis of the non-pilot years.

**Save this file, and record the data fingerprint below, before running `confirm_wind.py`.** The test only counts as confirmatory if the plan was fixed before the data were examined.

## 1. Background

- The pilot used five years (2000, 2005, 2010, 2016, 2019): 113 positive aircraft-days and 5,650 sampled negatives.
- In the pilot's bucket table, event share was highest in the top wind bucket (above 30 kt: 1.32 times the overall share, interval 0.018 to 0.038) and in the top gust-spread bucket (above 13 kt: 1.52 times). Nothing else in the weather results was notable, and the models showed no signal. With about 33 buckets examined, these two were treated as hints, not findings.
- Because the pilot years motivated this hypothesis, they are **excluded** from the test.

## 2. Hypothesis

**H1.** Aircraft-days with an NTSB accident or incident (scheduled US Part 121 flights) have stronger wind at their first-leg airports than comparable aircraft-days without one.

Direction is fixed in advance: higher wind means more events (one-sided).

## 3. Data

- `aircraft_day\aircraft_day_weather.csv.gz`: all rows from years other than 2000, 2005, 2010, 2016 and 2019.
- Unit: one aircraft-day (tail number and date). Label 1 means an NTSB event matched that tail and date.
- Negatives were sampled at about 50 per positive within each year, stratified by carrier.
- Exposure: `fl_max_wind`, the highest effective wind (sustained wind or gust, in knots) at the first leg's origin and destination over the 36 hours starting 00:00 UTC on the flight date.

## 4. Primary analysis

1. Strata are year by carrier.
2. Inside each stratum, give every aircraft-day the percentile rank of `fl_max_wind` (ties share the average rank).
3. Statistic: the average percentile of the positives. It equals 0.5 when there is no association.
4. One-sided p-value from a Monte Carlo permutation of the labels within strata (5,000 permutations, seed 1).
5. Significance level: **0.05**.

**Decision rule:** the null hypothesis is rejected only if the primary one-sided p-value is below 0.05. The effect size and its 95% interval are reported either way.

## 5. Secondary and sensitivity analyses (robustness only; no new claims)

| Label | What changes |
|---|---|
| S0 | Gust spread (`fl_max_gustiness`) instead of wind. Descriptive; no claim is made from it |
| S1 | Exclude 2020 and 2021 (pandemic operations) |
| S2 | Exclude 2022 onward (NTSB records may still be preliminary) |
| S3 | Positives limited to fatal, serious and minor injury events |
| S4 | Only aircraft-days with weather at both first-leg airports |
| S5 | Strata also split by terciles of the number of weather observations (more observations can mean a higher maximum) |
| S6 | Wind relative to the usual wind at that airport (mean of the negatives at the same origin, leave-one-out), to remove the effect of windy airports |

If the primary test and several sensitivity analyses disagree, report all of them. Do not choose the favorable one after the fact.

## 6. What will not be done

- No other weather variable will be tested as a primary hypothesis.
- No change of threshold, variable, strata or subset after seeing results.
- The pilot years will not be added back into the primary test.
- No claim of causation: an association between conditions and events is the most this can show.

## 7. Power

With about 540 to 570 positives, the minimum detectable shift in the average percentile is about 0.03 above 0.5 at 80% power (one-sided 5%). This is my approximation, not tested on your data. My arithmetic from the pilot's quintile table suggests a shift of about 0.04, but with 113 positives that estimate is itself about 1.5 standard errors from 0.5, so it is not reliable.

## 8. What a null result means

A null result means no association of the size above was detectable with this design. It does not prove that wind never matters: the first-leg scope may miss events on later legs, and many NTSB events are not weather-related.

## 9. Data fingerprint

Record the hash of the file the test will use, so the plan is tied to a specific dataset. In PowerShell, from the project folder:

```powershell
certutil -hashfile aircraft_day\aircraft_day_weather.csv.gz SHA256
```

Hash: ______________________________

Date and time of hash: ______________________________

---

## Addendum (written after the primary result was known)

**Primary result (pre-specified test, executed as planned):** 570 positives outside the pilot years. Average percentile of the positives 0.544, 95% interval of the shift +0.020 to +0.068, one-sided Monte Carlo p = 0.0002. The null was rejected under the decision rule in section 4. Sensitivity analyses S1 to S6 gave shifts of +0.035 to +0.056, all with p below 0.01. S0 (gust spread) gave +0.046; it is secondary and counted as no new claim, since it is derived from the same wind reports.

**Post-hoc checks added after seeing this result** (`python confirm_wind.py --posthoc`). They are labeled post-hoc and do not change the decision above:

| Label | What changes |
|---|---|
| S7 | Strata also split by season (December to February, March to May, June to August, September to November). Wind has a strong seasonal cycle, so this checks whether events simply cluster in windier seasons |
| S8 | Wind measured relative to the usual wind at that airport in that season (mean of the negatives at the same origin and season, leave-one-out) |

If the effect shrinks substantially in S7 or S8, the primary association is at least partly seasonal. Report both outcomes.
