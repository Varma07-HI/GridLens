import json

import matplotlib
matplotlib.use('Agg')
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error
from xgboost import XGBRegressor
from sklearn.ensemble import RandomForestRegressor

from src import config as C
from src.features import FEATURES, make_features


def score(y, p):
    return {'MAE': float(mean_absolute_error(y, p)),
            'RMSE': float(np.sqrt(mean_squared_error(y, p)))}


hourly = pd.read_csv(C.HOURLY_FILE, index_col=0, parse_dates=True)
data = make_features(hourly).dropna(subset=FEATURES + ['energy_kwh'])

train = data.loc[:C.TRAIN_END]
val = data.loc[C.VAL_START:C.VAL_END]
test = data.loc[C.TEST_START:]
print('Rows -> train:', len(train), '| val:', len(val), '| test:', len(test))

def fit_xgb(depth):
    m = XGBRegressor(
        n_estimators=2000, learning_rate=0.03, max_depth=depth,
        subsample=0.8, colsample_bytree=0.8,
        early_stopping_rounds=50, random_state=42,
    )
    m.fit(train[FEATURES], train['energy_kwh'],
          eval_set=[(val[FEATURES], val['energy_kwh'])], verbose=False)
    return m


def fit_rf(depth):
    m = RandomForestRegressor(n_estimators=300, max_depth=depth,
                              min_samples_leaf=5, n_jobs=-1, random_state=42)
    m.fit(train[FEATURES], train['energy_kwh'])
    return m


def val_mae(m):
    return float(mean_absolute_error(val['energy_kwh'], m.predict(val[FEATURES])))


xgb_runs = {d: fit_xgb(d) for d in [3, 4, 5, 6, 8]}
xgb_val = {d: val_mae(m) for d, m in xgb_runs.items()}
best_xgb_depth = min(xgb_val, key=xgb_val.get)
model = xgb_runs[best_xgb_depth]

rf_runs = {d: fit_rf(d) for d in [8, 12, 16, None]}
rf_val = {d: val_mae(m) for d, m in rf_runs.items()}
best_rf_depth = min(rf_val, key=rf_val.get)
rf = rf_runs[best_rf_depth]

print('XGBoost validation MAE by max_depth:', {d: round(v, 4) for d, v in xgb_val.items()})
print('RandomForest validation MAE by max_depth:', {str(d): round(v, 4) for d, v in rf_val.items()})
print('Chosen -> XGBoost depth', best_xgb_depth, '| RandomForest depth', best_rf_depth)
print('Best validation MAE -> XGBoost:', round(xgb_val[best_xgb_depth], 4), '| RandomForest:', round(rf_val[best_rf_depth], 4))

out = pd.concat([val.assign(split='val'), test.assign(split='test')])
out['pred_xgb'] = np.clip(model.predict(out[FEATURES]), 0, None)
out['pred_rf'] = np.clip(rf.predict(out[FEATURES]), 0, None)
out['naive_24'] = out['lag_24']       # baseline 1: same hour yesterday
out['naive_168'] = out['lag_168']     # baseline 2: same hour last week

t = out[out['split'] == 'test']
res = {
    'test_period': [str(t.index.min()), str(t.index.max())],
    'n_test_hours': int(len(t)),
    'naive_24': score(t['energy_kwh'], t['naive_24']),
    'naive_168': score(t['energy_kwh'], t['naive_168']),
    'xgboost': score(t['energy_kwh'], t['pred_xgb']),
    'random_forest': score(t['energy_kwh'], t['pred_rf']),
    'chosen_depths': {'xgboost': int(best_xgb_depth), 'random_forest': str(best_rf_depth)},
}
res['mae_improvement_vs_naive_24_pct'] = 100 * (res['naive_24']['MAE'] - res['xgboost']['MAE']) / res['naive_24']['MAE']
res['rmse_improvement_vs_naive_24_pct'] = 100 * (res['naive_24']['RMSE'] - res['xgboost']['RMSE']) / res['naive_24']['RMSE']
res['mae_improvement_vs_naive_168_pct'] = 100 * (res['naive_168']['MAE'] - res['xgboost']['MAE']) / res['naive_168']['MAE']
print(json.dumps(res, indent=2))

C.PRED_FILE.parent.mkdir(parents=True, exist_ok=True)
C.MODEL_FILE.parent.mkdir(parents=True, exist_ok=True)
C.FIG_DIR.mkdir(parents=True, exist_ok=True)
keep = ['energy_kwh', 'pred_xgb', 'naive_24', 'naive_168', 'split',
        'sub1_kwh', 'sub2_kwh', 'sub3_kwh', 'other_kwh', 'pred_rf']
out[keep].to_csv(C.PRED_FILE)
C.METRICS_FILE.write_text(json.dumps(res, indent=2))
model.save_model(str(C.MODEL_FILE))

fi = pd.Series(model.feature_importances_, index=FEATURES).sort_values()
ax = fi.plot.barh(figsize=(7, 4), title='XGBoost feature importance')
ax.figure.tight_layout()
ax.figure.savefig(C.FIG_DIR / '5_feature_importance.png', dpi=150)