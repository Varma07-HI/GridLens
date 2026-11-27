import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

from src.config import HOURLY_FILE, FIG_DIR, EDA_FILE

df = pd.read_csv(HOURLY_FILE, index_col=0, parse_dates=True).dropna(subset=['energy_kwh'])
df['hour'] = df.index.hour
df['weekday'] = df.index.dayofweek          # Monday=0 ... Sunday=6
df['month'] = df.index.month
FIG_DIR.mkdir(parents=True, exist_ok=True)

# ---------- numbers we need later ----------
profile = df.groupby('hour')['energy_kwh'].mean()
peak_hours = [int(h) for h in profile.nlargest(3).index]
baseline = float(df[df['hour'].between(1, 5)]['energy_kwh'].median())   # night-time standby proxy
idle = float(df['energy_kwh'].quantile(0.05))                           # lowest 5% of hours
counts = df['energy_kwh'].resample('D').count()
daily = df['energy_kwh'].resample('D').sum()[counts == 24]              # complete days only
weekend_mean = float(df[df['weekday'] >= 5]['energy_kwh'].mean())
weekday_mean = float(df[df['weekday'] < 5]['energy_kwh'].mean())

summary = {
    'hours_analysed': int(len(df)),
    'avg_hourly_kwh': float(df['energy_kwh'].mean()),
    'avg_daily_kwh': float(daily.mean()),
    'peak_hours': peak_hours,
    'peak_hour_avg_kwh': float(profile.max()),
    'lowest_hour_avg_kwh': float(profile.min()),
    'baseline_kwh_per_hour_1to5am_median': baseline,
    'idle_kwh_per_hour_p5': idle,
    'baseline_share_of_daily_pct': float(baseline * 24 / daily.mean() * 100),
    'weekday_avg_hourly_kwh': weekday_mean,
    'weekend_avg_hourly_kwh': weekend_mean,
}
EDA_FILE.parent.mkdir(parents=True, exist_ok=True)
EDA_FILE.write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2))

# ---------- charts ----------
fig, ax = plt.subplots(figsize=(11, 3.5))
daily.plot(ax=ax, lw=0.6)
daily.rolling(30).mean().plot(ax=ax, lw=2, color='red')
ax.set_title('Daily consumption (kWh) with 30-day average')
ax.set_ylabel('kWh per day')
fig.tight_layout()
fig.savefig(FIG_DIR / '1_daily_trend.png', dpi=150)
plt.close(fig)

fig, ax = plt.subplots(figsize=(8, 4))
df[df['weekday'] < 5].groupby('hour')['energy_kwh'].mean().plot(ax=ax, label='Weekday')
df[df['weekday'] >= 5].groupby('hour')['energy_kwh'].mean().plot(ax=ax, label='Weekend')
ax.set_title('Average load by hour of day')
ax.set_xlabel('Hour')
ax.set_ylabel('kWh per hour')
ax.legend()
fig.tight_layout()
fig.savefig(FIG_DIR / '2_hourly_profile.png', dpi=150)
plt.close(fig)

pivot = df.pivot_table(values='energy_kwh', index='weekday', columns='hour', aggfunc='mean')
fig, ax = plt.subplots(figsize=(10, 3.5))
im = ax.imshow(pivot.values, aspect='auto', cmap='YlOrRd')
ax.set_yticks(range(7))
ax.set_yticklabels(['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun'])
ax.set_xticks(range(0, 24, 2))
ax.set_xlabel('Hour of day')
ax.set_title('Average kWh by weekday and hour')
fig.colorbar(im, ax=ax)
fig.tight_layout()
fig.savefig(FIG_DIR / '3_heatmap.png', dpi=150)
plt.close(fig)

fig, ax = plt.subplots(figsize=(8, 3.5))
df.groupby('month')['energy_kwh'].mean().mul(24).plot.bar(ax=ax)
ax.set_title('Average daily kWh by calendar month')
ax.set_xlabel('Month')
ax.set_ylabel('kWh per day')
fig.tight_layout()
fig.savefig(FIG_DIR / '4_monthly.png', dpi=150)
plt.close(fig)