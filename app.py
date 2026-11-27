import json

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src import config as C
from src.anomaly import MEANING, build_typical, detect, group_events
from src.impact import excess_impact, recommendations

st.set_page_config(page_title='Smart Building Energy & Carbon Dashboard', layout='wide')


@st.cache_data
def load_data():
    hourly = pd.read_csv(C.HOURLY_FILE, index_col=0, parse_dates=True)
    pred = pd.read_csv(C.PRED_FILE, index_col=0, parse_dates=True)
    metrics = json.loads(C.METRICS_FILE.read_text())
    eda = json.loads(C.EDA_FILE.read_text())
    return hourly, pred, metrics, eda


@st.cache_data
def run_detection(pred, k):
    return detect(pred, k=k)


hourly, pred, metrics, eda = load_data()
typical = build_typical(hourly)

st.title('Smart Building Energy Analytics & Carbon Dashboard')
st.caption('Forecasts hourly demand, flags abnormal consumption and converts the excess into cost and CO₂. '
           'Data: UCI household power consumption (one French home, 2006-2010). '
           'The ₹ and India-grid CO₂ figures are an illustrative what-if framing.')

# ---------- sidebar: editable assumptions ----------
st.sidebar.header('Assumptions (editable)')
k = st.sidebar.slider('Anomaly threshold (std. deviations)', 2.0, 4.0, C.Z_THRESHOLD, 0.5)
tariff = st.sidebar.number_input('Tariff (₹ per kWh)', 1.0, 25.0, C.TARIFF, 0.5)
ef = st.sidebar.number_input('Grid emission factor (kg CO₂ per kWh)', 0.10, 1.50, C.EMISSION_FACTOR, 0.005, format='%.3f')
premium = st.sidebar.number_input('Peak-hour premium (₹ per kWh)', 0.0, 10.0, C.PEAK_PREMIUM, 0.5)
st.sidebar.caption('Default emission factor: CEA CO2 Baseline Database v22.0, FY2025-26 weighted average. '
                   'Tariff and premium are assumptions.')

t = run_detection(pred, k)
events = group_events(t, typical)
imp = excess_impact(t, tariff=tariff, ef=ef)

# ---------- headline metrics ----------
mae_model = metrics['xgboost']['MAE']
gain = metrics['mae_improvement_vs_naive_24_pct']
kwh_x, cost_x, co2_x = imp['excess_kwh'], imp['cost_inr'], imp['co2_kg']

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric('Forecast error (MAE)', f'{mae_model:.3f} kWh/h', f'{gain:.1f}% vs naive')
c2.metric('Abnormal events', len(events))
c3.metric('Excess energy', f'{kwh_x:,.0f} kWh')
c4.metric('Excess cost', f'₹{cost_x:,.0f}')
c5.metric('Excess CO₂', f'{co2_x:,.0f} kg')

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ['Forecast vs actual', 'Abnormal events', 'Usage patterns', 'Recommendations', 'Method & assumptions'])

# ---------- tab 1: forecast vs actual ----------
with tab1:
    lo, hi = t.index.min().date(), t.index.max().date()
    if len(events):
        centre = events.sort_values('excess_kwh', ascending=False).iloc[0]['start'].date()
    else:
        centre = lo
    default_start = max(lo, centre - pd.Timedelta(days=3))
    default_end = min(hi, default_start + pd.Timedelta(days=7))
    rng = st.date_input('Date range', value=(default_start, default_end), min_value=lo, max_value=hi)
    if isinstance(rng, (tuple, list)) and len(rng) == 2:
        s, e = rng
    else:
        s, e = default_start, default_end
    view = t.loc[pd.Timestamp(s):pd.Timestamp(e) + pd.Timedelta(hours=23)]

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=view.index, y=view['energy_kwh'], name='Actual', mode='lines'))
    fig.add_trace(go.Scatter(x=view.index, y=view['pred_xgb'], name='Forecast (XGBoost)',
                             mode='lines', line=dict(dash='dot')))
    fig.add_trace(go.Scatter(x=view.index, y=view['naive_24'], name='Naive: same hour yesterday',
                             mode='lines', visible='legendonly'))
    bad = view[view['flag_high']]
    fig.add_trace(go.Scatter(x=bad.index, y=bad['energy_kwh'], name='Abnormal (high)',
                             mode='markers', marker=dict(color='red', size=10, symbol='x')))
    fig.update_layout(height=450, yaxis_title='kWh per hour', hovermode='x unified',
                      legend=dict(orientation='h'))
    st.plotly_chart(fig)
    st.caption(f'Red crosses: hours where actual use exceeded the forecast by more than {k} standard deviations.')

# ---------- tab 2: events ----------
with tab2:
    if events.empty:
        st.info('No abnormal events at this threshold.')
    else:
        ev = events.copy()
        ev['cost_inr'] = ev['excess_kwh'] * tariff
        ev['co2_kg'] = ev['excess_kwh'] * ef
        cols = ['event_id', 'start', 'end', 'hours_flagged', 'type', 'likely_driver',
                'excess_kwh', 'cost_inr', 'co2_kg', 'iforest_agrees']
        st.dataframe(ev.sort_values('excess_kwh', ascending=False)[cols].round(2), hide_index=True)
        agree = int(ev['iforest_agrees'].sum())
        st.caption(f'Isolation Forest independently flags {agree} of {len(ev)} events.')
        st.download_button('Download events (CSV)', ev.to_csv(index=False), 'events.csv')
        st.bar_chart(ev['type'].value_counts())
        st.markdown('**What each type likely represents** (hypotheses from the data, not confirmed causes)')
        for kind in ev['type'].unique():
            st.markdown(f'- **{kind}**: {MEANING[kind]}')

# ---------- tab 3: patterns ----------
with tab3:
    h = hourly.dropna(subset=['energy_kwh']).copy()
    h['hour'] = h.index.hour
    h['dow'] = h.index.dayofweek
    prof = h.groupby('hour')['energy_kwh'].mean()
    f1 = go.Figure(go.Bar(x=prof.index, y=prof.values))
    f1.update_layout(title='Average load by hour of day', xaxis_title='Hour', yaxis_title='kWh per hour', height=350)
    st.plotly_chart(f1)
    piv = h.pivot_table(values='energy_kwh', index='dow', columns='hour', aggfunc='mean')
    days = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']
    f2 = go.Figure(go.Heatmap(z=piv.values, x=piv.columns, y=days, colorscale='YlOrRd'))
    f2.update_layout(title='Average kWh by weekday and hour', height=350)
    st.plotly_chart(f2)
    st.write(f'Peak hours: {eda["peak_hours"]}.')
    st.write(f'Overnight standby load (median 1-5 am): {eda["baseline_kwh_per_hour_1to5am_median"]:.2f} kWh/h, '
             f'about {eda["baseline_share_of_daily_pct"]:.0f}% of an average day.')

# ---------- tab 4: recommendations ----------
with tab4:
    for r in recommendations(t, events, tariff, ef, premium):
        st.subheader(r['title'])
        st.write('**Why:** ' + r['rule'])
        st.write('**Action:** ' + r['action'])
        kwh_y, inr_y, co2_y = r['kwh_year'], r['inr_year'], r['co2_kg_year']
        a, b, c = st.columns(3)
        a.metric('Energy / year', f'{kwh_y:,.0f} kWh')
        b.metric('Cost / year', f'₹{inr_y:,.0f}')
        c.metric('CO₂ / year', f'{co2_y:,.0f} kg')
    st.caption('Annual figures are indicative: scaled from the Apr-Nov test period using the assumptions in the sidebar.')

# ---------- tab 5: method ----------
with tab5:
    rows = pd.DataFrame(
        [metrics['naive_24'], metrics['naive_168'], metrics['xgboost']],
        index=['Naive: same hour yesterday', 'Naive: same hour last week', 'XGBoost'])
    st.table(rows.round(3))
    st.markdown('''
**Data.** UCI Individual Household Electric Power Consumption: one household, minute readings, Dec 2006 to Nov 2010, resampled to hourly kWh.

**Forecast.** XGBoost on hour, weekday, month, weekend flag, lags of 24/48/168 hours and rolling means (all at least 24 hours old, so it is a true day-ahead forecast). Train: to Dec 2009. Validation: Jan-Mar 2010. Test: Apr-Nov 2010.

**Anomalies.** An hour is abnormal if actual minus forecast is more than k standard deviations above zero, where the deviation is estimated per hour of day on the validation months. Flags within 2 hours are merged into events. Isolation Forest is a cross-check.

**Impact.** Excess kWh = actual minus forecast over flagged hours. Cost = kWh x tariff. CO2 = kWh x grid emission factor (CEA v22.0, FY2025-26 weighted average, 0.675 kg per kWh).

**Limits.** One home, not an Indian building. Tariff and savings shares are assumptions. Event labels are hypotheses. Annual figures extrapolate an 8-month test window.
''')