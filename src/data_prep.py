import pandas as pd

from src.config import RAW_FILE, HOURLY_FILE


def load_raw():
    df = pd.read_csv(RAW_FILE, sep=';', na_values=['?'], low_memory=False)
    df['datetime'] = pd.to_datetime(df['Date'] + ' ' + df['Time'], format='%d/%m/%Y %H:%M:%S')
    df = df.drop(columns=['Date', 'Time']).set_index('datetime').sort_index()
    return df.astype(float)


def to_hourly(df, min_minutes=45):
    m = pd.DataFrame(index=df.index)
    m['energy_kwh'] = df['Global_active_power'] / 60      # kW averaged over 1 minute -> kWh
    m['sub1_kwh'] = df['Sub_metering_1'] / 1000           # Wh -> kWh (kitchen)
    m['sub2_kwh'] = df['Sub_metering_2'] / 1000           # laundry
    m['sub3_kwh'] = df['Sub_metering_3'] / 1000           # water heater + air-conditioning

    present = df['Global_active_power'].notna().resample('h').sum()   # valid minutes in each hour
    hourly = m.resample('h').sum(min_count=1)
    ok = present >= min_minutes
    hourly.loc[~ok, :] = float('nan')                                  # too many minutes missing
    hourly = hourly.mul(60 / present.where(ok), axis=0)                # scale partial hours up to 60 min

    metered = hourly[['sub1_kwh', 'sub2_kwh', 'sub3_kwh']].sum(axis=1)
    hourly['other_kwh'] = (hourly['energy_kwh'] - metered).clip(lower=0)   # lights, electronics, heating, etc.

    cols = ['energy_kwh', 'sub1_kwh', 'sub2_kwh', 'sub3_kwh', 'other_kwh']
    was_missing = hourly['energy_kwh'].isna()
    hourly[cols] = hourly[cols].interpolate(limit=3, limit_area='inside')   # fill gaps of up to 3 hours only
    hourly['imputed'] = was_missing & hourly['energy_kwh'].notna()
    return hourly


if __name__ == '__main__':
    raw = load_raw()
    print('Raw rows:', len(raw), '| first:', raw.index.min(), '| last:', raw.index.max())
    print('Missing % of Global_active_power:', round(raw['Global_active_power'].isna().mean() * 100, 2))
    hourly = to_hourly(raw)
    HOURLY_FILE.parent.mkdir(parents=True, exist_ok=True)
    hourly.to_csv(HOURLY_FILE)
    print('Hourly rows:', len(hourly))
    print('Hours still missing after gap-fill:', int(hourly['energy_kwh'].isna().sum()))
    print('Hours gap-filled (imputed):', int(hourly['imputed'].sum()))
    print('Mean hourly kWh:', round(hourly['energy_kwh'].mean(), 3))