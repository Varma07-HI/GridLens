<div align="center">

# ⚡ GridLens
### Smart Building Energy Analytics & Carbon Dashboard

*Forecast hourly electricity demand, flag abnormal consumption, and turn the excess into ₹ and CO₂, with actions to fix it.*

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![XGBoost](https://img.shields.io/badge/Model-XGBoost-EC6B23)
![scikit-learn](https://img.shields.io/badge/Anomaly-Isolation_Forest-F7931E?logo=scikitlearn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Dashboard-Streamlit-FF4B4B?logo=streamlit&logoColor=white)

**[🔗 Live app](https://gridlens.streamlit.app/)** · **[📄 One-page summary](docs/GridLens_Summary.pdf)**

![GridLens dashboard: forecast vs actual with anomaly markers](docs/forecast_tab.png)

</div>

---

## Results at a glance

Out-of-sample test period: **1 Apr to 26 Nov 2010** (5,173 hours the model never saw during training or tuning).

| Metric | Result |
|---|---|
| Forecast error vs. "same hour yesterday" baseline | **MAE −17.3%**, **RMSE −24.1%** |
| Abnormal consumption events detected | **26 events** (52 flagged hours) |
| Excess energy above forecast | **95.6 kWh** |
| Estimated cost of that excess | **₹765** (at an assumed ₹8.00/kWh) |
| Estimated emissions of that excess | **64.5 kg CO₂** (at 0.675 kg CO₂/kWh) |

> ⚠️ **Read this first.** The dataset is a *French household* from 2006 to 2010. The ₹ tariff and India-grid CO₂ factor are applied as an illustrative **"what if this load profile sat on the Indian grid"** simulation. They are not claims about a real Indian building.

---

## Why this matters

Energy waste is invisible in a monthly bill. Hourly forecasting shows what a building *should* be using; anomaly detection shows when and by how much it used more. Converting that gap into rupees and kilograms of CO₂ turns raw meter data into operational decisions, which is the core loop of energy-management and sustainability services: **analyse data → structure the problem → recommend actions**.

## What the dashboard does

| Tab | What you get |
|---|---|
| **Forecast vs actual** | Interactive hourly chart for any date range, with anomaly markers and the naive baseline one click away |
| **Abnormal events** | Every event with type, likely driver, excess kWh, ₹ and CO₂, plus CSV download |
| **Usage patterns** | Average load by hour and a weekday × hour heatmap |
| **Recommendations** | Three rule-based actions with quantified yearly savings |
| **Method & assumptions** | Baseline vs model table, assumptions, limitations |

The sidebar lets a viewer change the **anomaly threshold, tariff, emission factor and peak premium**, and every metric recomputes live.

---

## Pipeline

```mermaid
flowchart LR
    A[Raw minute data<br/>2.07M rows] --> B[Clean + resample<br/>hourly kWh]
    B --> C[EDA<br/>patterns + baseline]
    B --> D[Features<br/>calendar, lags, rolling]
    D --> E[XGBoost<br/>day-ahead forecast]
    E --> F[Residual z-score<br/>+ Isolation Forest]
    F --> G[Events<br/>type + likely driver]
    G --> H[Impact<br/>kWh → ₹ → kg CO₂]
    H --> I[Streamlit dashboard<br/>+ recommendations]
```

## Data

**UCI Individual Household Electric Power Consumption**: one household, 2,075,259 one-minute readings (Dec 2006 to Nov 2010), resampled to **34,589 hourly kWh** intervals.

- Hours with fewer than 45 valid minutes were set to missing; hours with 45 to 59 valid minutes were scaled to a full hour.
- Gaps of up to 3 hours were linearly interpolated (**29 hours imputed**). Longer outages (**409 hours**) were left missing rather than filled with synthetic flat lines.
- This leaves **34,180 valid hours**. Hours without a complete 7-day history are dropped from modelling, which is why the model splits below total fewer rows.
- Energy is derived from power correctly: kW averaged over a minute ÷ 60 = kWh, and sub-meter Wh ÷ 1000 = kWh.

## Exploratory findings

Average load **1.09 kWh/h (26.19 kWh/day)**.

- **Evening peak 19:00 to 21:00**, highest at 20:00 (**1.90 kWh/h**).
- **Weekends run heavier**: 1.23 kWh/h vs 1.04 kWh/h on weekdays.
- **Always-on baseline**: median overnight (01:00 to 05:00) load is **0.33 kWh/h**, about **30.3% of daily consumption**. This is the standby floor that efficiency work targets.

<table>
<tr>
<td width="50%"><img src="outputs/figures/2_hourly_profile.png" alt="Average load by hour, weekday vs weekend"></td>
<td width="50%"><img src="outputs/figures/3_heatmap.png" alt="Average kWh by weekday and hour"></td>
</tr>
</table>

## Method

### 1. Day-ahead forecast
`XGBRegressor` predicts every hour of the next day from calendar features (hour, weekday, month, weekend flag), **lagged load (24, 48, 168 h)** and **rolling means/std**.

**Chronological split, no shuffling:**

| Split | Period | Hours |
|---|---|---|
| Train | Dec 2006 to Dec 2009 | 25,793 |
| Validation | Jan to Mar 2010 | 1,698 |
| Test | Apr to Nov 2010 | 5,173 |

**Design choices that keep the result honest**
- **No leakage.** Every lag is at least 24 hours old and rolling windows are shifted by 24 h first, so the forecast uses only information available at midnight before the target day.
- **Two baselines**, not one: same hour yesterday and same hour last week.
- **Tuning on validation only.** `max_depth` was searched over 3, 4, 5, 6, 8 for XGBoost and 8, 12, 16, None for Random Forest. The test set was scored once.

### 2. Anomaly detection
- **Primary rule:** residual (actual − forecast) converted to a z-score using the **standard deviation of the validation residuals for that hour of day**, flagging **z > 3.0** on the high side. Per-hour σ stops noisy evening hours from dominating the flags.
- **Cross-check:** an unsupervised **Isolation Forest** (`contamination=0.01`) on load, residual, z-score, hour and weekday.
- **Events:** flagged hours within 2 hours of each other are merged into one event, typed by rule, and attributed to a likely driver by comparing each sub-meter with its normal level for that weekday and hour.

### 3. Impact quantification

```
excess_kWh = Σ max(actual − forecast, 0)   over flagged hours
cost (₹)   = excess_kWh × tariff
CO₂ (kg)   = excess_kWh × grid emission factor
```

---

## Results

### Forecast accuracy (test period)

| Model | MAE (kWh/h) | RMSE (kWh/h) |
|---|---|---|
| Naive: same hour yesterday | 0.509 | 0.755 |
| Naive: same hour last week | 0.547 | 0.792 |
| Random Forest (`max_depth=12`) | 0.424 | 0.582 |
| **XGBoost (`max_depth=8`)** | **0.421** | **0.573** |

- XGBoost cut MAE by **17.3%** and RMSE by **24.1%** against the 24-hour baseline. The larger RMSE gain shows it is especially good at avoiding big misses.
- XGBoost was chosen on **validation MAE** (0.5128 vs Random Forest's 0.5161). The two models are within about 1% on MAE, so this is a narrow win, and depth tuning moved the test MAE by less than 0.001. The gains come from the features and the baseline comparison, not from fine-tuning.

<p align="center"><img src="outputs/figures/5_feature_importance.png" alt="XGBoost feature importance" width="55%"></p>

### Abnormal consumption (`z > 3.0`)

**52 high-side hours** were flagged (**32** also flagged independently by Isolation Forest), merged into **26 events** across 218 days with data in the test window.

| Event type | Count | Likely meaning (hypothesis, not confirmed cause) |
|---|---|---|
| Short spike | 13 | Brief high-power appliance use outside the normal pattern |
| Night-time load | 11 | Equipment or heating left running overnight |
| Extended peak-period excess | 2 | Several hours of elevated daytime or evening use |

**Total excess: 95.6 kWh = ₹765 = 64.5 kg CO₂.**

![Abnormal events table](docs/events_tab.png)

### Sensitivity to the threshold

| z-threshold (`k`) | Events | Excess energy (kWh) |
|---|---|---|
| 2.0 | 95 | 222.5 |
| 2.5 | 49 | 146.2 |
| **3.0 (default)** | **26** | **95.6** |
| 3.5 | 17 | 56.3 |
| 4.0 | 10 | 27.9 |

A lower threshold catches more, but also more false alarms. The dashboard slider lets a user choose their own trade-off.

---

## Recommendations

| # | Rule found in the data | Action | Indicative yearly saving |
|---|---|---|---|
| 1 | Night-time (01:00 to 05:00) median load is **0.36 kWh/h** vs **0.31 kWh/h** on the best quarter of nights | Audit and schedule overnight standby devices, timers and setpoints | **383 kWh · ₹3,065 · 259 kg CO₂** |
| 2 | In the test window the highest-load hours were **21:00, 20:00 and 07:00**, where laundry and water heating/AC use **1.74 kWh/day** | Move 20% of that flexible load off-peak under a ₹2.00/kWh time-of-use premium | **₹254** (saves money, not kWh) |
| 3 | The 3 largest of 26 events cause **29%** of the excess, driven mainly by lighting, electronics and space heating | Alert when use exceeds forecast for 2+ hours and fix the biggest first (assumes 50% preventable) | **80 kWh · ₹640 · 54 kg CO₂** |

*Annual figures scale the Apr to Nov test window to 365 days and are indicative, not measured.*

![Recommendations tab](docs/recommendations_tab.png)

## Assumptions

Everything below is editable in the dashboard sidebar or in `src/config.py`.

| Assumption | Value | Basis |
|---|---|---|
| Tariff | ₹8.00 / kWh | Illustrative flat rate (assumption) |
| Peak-hour premium | ₹2.00 / kWh | Illustrative time-of-use premium (assumption) |
| Grid emission factor | **0.675 kg CO₂ / kWh** | All-India weighted average, FY 2025-26, Central Electricity Authority, *CO₂ Baseline Database for the Indian Power Sector*, User Guide v22.0 ([source](https://cea.nic.in/api/cdm-report-version/view-pdf/en/82)) |
| Anomaly threshold | z > 3.0 | Per-hour σ from validation residuals |
| Shiftable peak load | 20% | Assumption |
| Preventable excess | 50% | Assumption |

## Limitations

- **One household, not an Indian building.** ₹ and CO₂ figures are an illustrative simulation (see the warning above).
- **Backtest, not live forecasting.** The data ends in 2010, so the app replays the day-ahead forecast on held-out months.
- **Anomaly σ comes from winter validation months** (Jan to Mar) and is applied to Apr to Nov. Seasonal differences in variability may shift the flag count.
- **Event labels are hypotheses.** There are no appliance logs to confirm causes.
- **Flat tariff.** Real tariffs have slabs, demand charges and time-of-use bands.
- **Annualised savings** extrapolate an 8-month window.

## Next steps

- Run the pipeline on commercial office smart-meter data (e.g. Building Data Genome 2).
- Add weather and occupancy features.
- Use the real tariff structure of a target distribution company.
- Overlay rooftop-solar generation to model peak shaving.
- Schedule retraining and push anomaly alerts to a facilities team.

---

## Project structure

```
gridlens/
├── app.py                  # Streamlit dashboard
├── requirements.txt
├── data/processed/hourly.csv
├── models/xgb_model.json
├── outputs/
│   ├── figures/            # EDA and model charts
│   ├── predictions.csv
│   ├── metrics.json
│   ├── eda_summary.json
│   └── events.csv
├── docs/                   # dashboard screenshots
└── src/
    ├── config.py           # paths, splits, assumptions
    ├── data_prep.py        # clean + resample to hourly
    ├── eda.py
    ├── features.py         # leakage-safe feature builder
    ├── forecast.py         # train, tune, evaluate
    ├── anomaly.py          # z-score + Isolation Forest + events
    └── impact.py           # ₹ / CO₂ + recommendations
```

## Run it yourself

Download `household_power_consumption.txt` from the [UCI repository](https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption) into `data/raw/`, then:

```bash
pip install -r requirements.txt
python -m src.data_prep     # clean + resample to hourly
python -m src.eda           # charts + eda_summary.json
python -m src.forecast      # train, tune, evaluate → metrics.json
python -m src.anomaly       # events.csv
python -m src.impact        # ₹ / CO₂ summary + sensitivity table
streamlit run app.py        # launch the dashboard
```

Seeds are fixed (`random_state=42`), and every number in this README can be reproduced from `outputs/metrics.json`, `outputs/events.csv` and the output of `python -m src.impact`.

## Author

**Vishnu Varma Datla**, Hyderabad, India · [GitHub](https://github.com/Varma07-HI) · [LinkedIn](ADD-YOUR-LINKEDIN-URL)

*Data: UCI Machine Learning Repository. Emission factor: Central Electricity Authority, Government of India.*
