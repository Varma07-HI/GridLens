import pandas as pd

from src import config as C
from src.anomaly import detect, group_events, build_typical


def excess_impact(t, flag_col='flag_high', tariff=C.TARIFF, ef=C.EMISSION_FACTOR):
    kwh = float(t.loc[t[flag_col], 'resid'].clip(lower=0).sum())
    return {'excess_kwh': kwh, 'cost_inr': kwh * tariff, 'co2_kg': kwh * ef}


def recommendations(t, events, tariff, ef, premium,
                    shiftable=C.SHIFTABLE_SHARE, preventable=C.PREVENTABLE_SHARE):
    days = t.index.normalize().nunique()
    per_year = 365 / days
    recs = []

    # Rule 1: standby / night-time baseline
    night = t[t.index.hour.isin([1, 2, 3, 4, 5])]['energy_kwh']
    now, target = float(night.median()), float(night.quantile(0.25))
    kwh = max(now - target, 0) * 24 * 365
    recs.append({
        'title': '1. Cut the always-on standby load',
        'rule': f'Night-time (1-5 am) load is {now:.2f} kWh/h at the median, versus {target:.2f} kWh/h on the best quarter of nights.',
        'action': 'Audit what runs overnight (standby devices, water-heater timers, AC or heating setpoints) and switch it off or schedule it.',
        'kwh_year': kwh, 'inr_year': kwh * tariff, 'co2_kg_year': kwh * ef,
    })

    # Rule 2: shift flexible load out of peak hours
    prof = t.groupby(t.index.hour)['energy_kwh'].mean()
    peak = [int(h) for h in prof.nlargest(3).index]
    flex = t[t.index.hour.isin(peak)][['sub2_kwh', 'sub3_kwh']].sum().sum() / days    # kWh per day
    moved = flex * shiftable * 365
    recs.append({
        'title': '2. Shift flexible loads out of peak hours',
        'rule': f'Peak hours are {peak}. Laundry and water heating / AC use {flex:.2f} kWh per day inside them.',
        'action': f'Run laundry and water heating outside those hours. Assuming {shiftable:.0%} of that load can move and a peak premium of Rs {premium:.1f}/kWh under a time-of-use tariff, this saves money but no kWh.',
        'kwh_year': 0.0, 'inr_year': moved * premium, 'co2_kg_year': 0.0,
    })

    # Rule 3: alert on anomalies, fix the biggest first
    if len(events):
        top = events.sort_values('excess_kwh', ascending=False).head(3)
        total = float(events['excess_kwh'].sum())
        share = float(top['excess_kwh'].sum()) / total if total else 0.0
        driver = events.groupby('likely_driver')['excess_kwh'].sum().idxmax()
        kwh = total * preventable * per_year
        recs.append({
            'title': '3. Alert on abnormal events and fix the biggest first',
            'rule': f'{len(events)} abnormal events in {days} days. The 3 largest cause {share:.0%} of the excess, and the main driver is {driver}.',
            'action': f'Send an alert when actual use exceeds the forecast threshold for 2+ hours and inspect the main driver first. Assumes {preventable:.0%} of the excess is avoidable.',
            'kwh_year': kwh, 'inr_year': kwh * tariff, 'co2_kg_year': kwh * ef,
        })
    return recs


if __name__ == '__main__':
    pred = pd.read_csv(C.PRED_FILE, index_col=0, parse_dates=True)
    hourly = pd.read_csv(C.HOURLY_FILE, index_col=0, parse_dates=True)
    typical = build_typical(hourly)

    t = detect(pred, k=C.Z_THRESHOLD)
    events = group_events(t, typical)
    imp = excess_impact(t)
    print('--- Impact at k =', C.Z_THRESHOLD, '---')
    print('Events:', len(events))
    print('Excess kWh:', round(imp['excess_kwh'], 1))
    print('Cost (INR):', round(imp['cost_inr']))
    print('CO2 (kg):', round(imp['co2_kg'], 1))

    for r in recommendations(t, events, C.TARIFF, C.EMISSION_FACTOR, C.PEAK_PREMIUM):
        print('\n' + r['title'])
        print('  Rule  :', r['rule'])
        print('  Action:', r['action'])
        print('  Saving per year: %.0f kWh | Rs %.0f | %.0f kg CO2' % (r['kwh_year'], r['inr_year'], r['co2_kg_year']))

    print('\n--- Sensitivity to the threshold ---')
    for k in [2.0, 2.5, 3.0, 3.5, 4.0]:
        tk = detect(pred, k=k)
        ik = excess_impact(tk)
        print(k, '| events:', len(group_events(tk, typical)), '| excess kWh:', round(ik['excess_kwh'], 1))