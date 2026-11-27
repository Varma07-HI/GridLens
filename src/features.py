import pandas as pd

FEATURES = [
    'hour', 'dayofweek', 'month', 'is_weekend',
    'lag_24', 'lag_48', 'lag_168',
    'roll24_mean', 'roll24_std', 'roll168_mean',
]


def make_features(df):
    out = df.copy()
    y = out['energy_kwh']
    out['hour'] = out.index.hour
    out['dayofweek'] = out.index.dayofweek
    out['month'] = out.index.month
    out['is_weekend'] = (out['dayofweek'] >= 5).astype(int)

    out['lag_24'] = y.shift(24)      # same hour yesterday
    out['lag_48'] = y.shift(48)      # same hour two days ago
    out['lag_168'] = y.shift(168)    # same hour last week

    past = y.shift(24)               # only data known at forecast time
    out['roll24_mean'] = past.rolling(24).mean()
    out['roll24_std'] = past.rolling(24).std()
    out['roll168_mean'] = past.rolling(168).mean()
    return out