import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from src import config as C

SOURCES = ['sub1_kwh', 'sub2_kwh', 'sub3_kwh', 'other_kwh']
SOURCE_NAMES = {
    'sub1_kwh': 'kitchen appliances',
    'sub2_kwh': 'laundry room appliances',
    'sub3_kwh': 'water heater / air-conditioning',
    'other_kwh': 'other loads (lighting, electronics, space heating)',
}
MEANING = {
    'Sustained high load': 'Load stayed above normal for 6+ hours, e.g. heating, AC or water heating running continuously, or the building occupied differently than usual.',
    'Night-time load': 'Unexpected use between midnight and 6 am, e.g. equipment or heating left on overnight.',
    'Short spike': 'A brief burst of 1-2 hours, e.g. a high-power appliance such as an oven, dryer or heater used outside the usual pattern.',
    'Extended peak-period excess': 'Several hours of elevated use in the daytime or evening, e.g. extra occupancy or appliances running longer than usual.',
}


def add_zscores(pred):
    d = pred.copy()
    d['resid'] = d['energy_kwh'] - d['pred_xgb']
    val = d[d['split'] == 'val']
    sigma = val.groupby(val.index.hour)['resid'].std()          # typical miss, per hour of day
    d['sigma'] = d.index.hour.map(sigma).to_numpy()
    d['z'] = d['resid'] / d['sigma']
    return d


def detect(pred, k=3.0, contamination=0.01):
    d = add_zscores(pred)
    t = d[d['split'] == 'test'].copy()
    t['flag_high'] = t['z'] > k          # used more than expected
    t['flag_low'] = t['z'] < -k          # used far less than expected (not counted as waste)
    X = pd.DataFrame({
        'energy': t['energy_kwh'], 'resid': t['resid'], 'z': t['z'],
        'hour': t.index.hour, 'dow': t.index.dayofweek,
    }, index=t.index)
    iso = IsolationForest(n_estimators=300, contamination=contamination, random_state=42)
    t['iforest_flag'] = iso.fit_predict(X) == -1
    return t


def build_typical(hourly):
    train = hourly.loc[:C.TRAIN_END]
    return train.groupby([train.index.dayofweek, train.index.hour])[SOURCES].mean()


def group_events(t, typical, flag_col='flag_high', max_gap_hours=2):
    f = t[t[flag_col]]
    if f.empty:
        return pd.DataFrame()
    new_event = f.index.to_series().diff() > pd.Timedelta(hours=max_gap_hours)
    ids = new_event.cumsum()
    rows = []
    for _, g in f.groupby(ids):
        hours = len(g)
        med_hour = int(np.median(g.index.hour))
        if hours >= 6:
            kind = 'Sustained high load'
        elif med_hour <= 5:
            kind = 'Night-time load'
        elif hours <= 2:
            kind = 'Short spike'
        else:
            kind = 'Extended peak-period excess'
        keys = list(zip(g.index.dayofweek, g.index.hour))
        expected = typical.loc[keys].to_numpy()
        extra = pd.Series((g[SOURCES].to_numpy() - expected).sum(axis=0), index=SOURCES)
        rows.append({
            'start': g.index[0],
            'end': g.index[-1] + pd.Timedelta(hours=1),
            'hours_flagged': hours,
            'excess_kwh': float(g['resid'].clip(lower=0).sum()),
            'peak_z': float(g['z'].max()),
            'type': kind,
            'likely_driver': SOURCE_NAMES[extra.idxmax()],
            'interpretation': MEANING[kind],
            'iforest_agrees': bool(g['iforest_flag'].any()),
        })
    ev = pd.DataFrame(rows)
    ev.insert(0, 'event_id', range(1, len(ev) + 1))
    return ev


if __name__ == '__main__':
    pred = pd.read_csv(C.PRED_FILE, index_col=0, parse_dates=True)
    hourly = pd.read_csv(C.HOURLY_FILE, index_col=0, parse_dates=True)
    t = detect(pred, k=C.Z_THRESHOLD)
    events = group_events(t, build_typical(hourly))
    events.to_csv(C.EVENTS_FILE, index=False)
    print('Test hours:', len(t))
    print('Hours flagged by residual rule (high side):', int(t['flag_high'].sum()))
    print('Hours flagged by Isolation Forest:', int(t['iforest_flag'].sum()))
    print('Hours flagged by both:', int((t['flag_high'] & t['iforest_flag']).sum()))
    print('Unusually LOW hours (not waste):', int(t['flag_low'].sum()))
    print('Events:', len(events))
    print(events['type'].value_counts())
    top = events.sort_values('excess_kwh', ascending=False).head(5)
    print(top[['event_id', 'start', 'hours_flagged', 'excess_kwh', 'type', 'likely_driver']])