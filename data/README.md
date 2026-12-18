# Dataset description and provenance

Source: user-supplied India_Dataset_Overview.xlsx, raw dataset worksheet and
three normalized/engineered worksheets. The accompanying presentation and
report attribute weather information to NASA POWER (New Delhi, 2019) and
EV demand to Indian multi-class fleet profiles. The Excel file contains
processed hourly values, not raw NASA response metadata, measured individual
EV sessions or ingestion code. The empirical/simulated status of individual
EV observations and exact regulatory source for each tariff cannot be independently
established from these attachments.

## Input: india_hourly_2019.csv

8,760 hourly observations, 13 fields; unique continuous timestamps from
2019-01-01 00:00 through 2019-12-31 23:00; zero missing values in the supplied
raw sheet. Timezone unspecified by workbook. Treat as the supplied station clock.

| Column | Meaning / unit |
|---|---|
| timestamp | Local/unspecified hourly station time |
| irradiance_wm2 | Solar irradiance in W/m² |
| cloud_cover | Cloud fraction, 0–1 |
| temperature_c | Ambient temperature, °C |
| humidity | Relative humidity fraction, 0–1 |
| wind_speed_ms | Wind speed, m/s |
| solar_output_kw | Modeled/provided PV output, kW |
| num_evs_arrived | Hourly vehicle arrivals |
| ev_demand_kw | Hour-average charging demand, kW |
| grid_price_inr_per_kwh | Indian tariff, INR/kWh; renamed from original grid_price_usd_per_kwh |
| is_weekend | Weekend indicator |
| hour | Hour of day, 0–23 |
| month | Month of year, 1–12 |

Annual raw average PV output: 18.45 kW; average demand: 51.84 kW.
The price column contains five levels: 5.50, 6.50, 8.00, 9.50, 11.20 INR/kWh.

## Archived workbook sheets

- legacy_train_normalized.csv: 6,098 rows × 49 columns
- legacy_validation_normalized.csv: 1,306 rows × 49 columns
- legacy_test_normalized.csv: 1,308 rows × 49 columns
- workbook_summary_as_supplied.csv: original summary values and labels

The unnamed timestamp column has been renamed. Other archived columns and values
are preserved. Archived numerical targets are normalized, but the scaler and
exact preprocessing code were not supplied. Rolling statistics may include the
current value, so using them to predict the same timestamp could leak the target.
This reconstruction instead derives causal features from raw values and splits
by forecast target time. The summary sheet's date labels differ slightly from
actual normalized timestamps, which are taken as authoritative.

## Redistribution

Confirm permission to publish the extracted data and source attribution with
project partners and source providers. A public original NASA POWER source is
https://power.larc.nasa.gov/ ; that alone does not establish permission to share
the combined workbook-derived EV data. The Boulder US data was not provided.
No additional invented or synthetic rows have been inserted into the CSV.

The CSV extraction can be repeated with the original workbook: install openpyxl
and run `python scripts/extract_workbook.py /path/to/India_Dataset_Overview.xlsx`.
The data_audit.json file records dataset checks and SHA-256 hashes.
