"""Load Open-Meteo daily weather at each station: archive from 2022, and the 16-day forecast.

Usage: python -m ingest.load_openmeteo [--stations U122401001,...]
"""

from datetime import date, timedelta

import pandas as pd

from ingest.ch import client
from ingest.common import get_json, station_args

ARCHIVE = "https://archive-api.open-meteo.com/v1/archive"
FORECAST = "https://api.open-meteo.com/v1/forecast"
DAILY = "precipitation_sum,temperature_2m_mean,et0_fao_evapotranspiration"
BATCH = 5  # locations per request; larger archive requests time out


def frames(stations: list[dict], url: str, params: dict, kind: str) -> pd.DataFrame:
    out = []
    for i in range(0, len(stations), BATCH):
        batch = stations[i:i + BATCH]
        res = get_json(url, timeout=180, params=params | {
            "latitude": ",".join(f"{s['lat']:.5f}" for s in batch),
            "longitude": ",".join(f"{s['lon']:.5f}" for s in batch),
            "daily": DAILY, "timezone": "Europe/Paris",
        })
        res = res if isinstance(res, list) else [res]  # one location -> object
        for s, loc in zip(batch, res):
            d = loc["daily"]
            out.append(pd.DataFrame({
                "station_id": s["station_id"],
                "date": pd.to_datetime(d["time"]).date,
                "kind": kind,
                "precip_mm": d["precipitation_sum"],
                "temp_c": d["temperature_2m_mean"],
                "et0_mm": d["et0_fao_evapotranspiration"],
                "issued_at": date.today(),
            }))
    return pd.concat(out, ignore_index=True)


def load(ch, stations: list[dict]) -> int:
    yesterday = date.today() - timedelta(days=1)
    obs = frames(stations, ARCHIVE, {"start_date": "2022-01-01",
                                     "end_date": yesterday.isoformat()}, "observed")
    # The archive lags a few days; the trailing nulls are filled by the forecast endpoint.
    obs = obs.dropna(subset=["precip_mm", "temp_c"], how="all")
    fc = frames(stations, FORECAST, {"past_days": 7, "forecast_days": 16}, "forecast")
    recent_obs = fc[fc["date"] < date.today()].assign(kind="observed")
    recent_obs = recent_obs[~recent_obs.set_index(["station_id", "date"]).index.isin(
        obs.set_index(["station_id", "date"]).index)]
    rows = pd.concat([obs, recent_obs, fc[fc["date"] >= date.today()]], ignore_index=True)
    ch.insert_df("weather", rows)
    return len(rows)


def refresh_recent(ch, stations: list[dict], *, past_days: int = 7, forecast_days: int = 16) -> int:
    """Refresh recent observed weather and the latest forecast without redownloading the archive."""
    today = date.today()
    fc = frames(stations, FORECAST, {"past_days": past_days, "forecast_days": forecast_days}, "forecast")
    recent_obs = fc[fc["date"] < today].assign(kind="observed")
    future_fc = fc[fc["date"] >= today]
    rows = pd.concat([recent_obs, future_fc], ignore_index=True)
    ch.insert_df("weather", rows)
    return len(rows)


def main() -> None:
    stations = station_args(__doc__)
    ch = client()
    done: set[str] = set()
    if len(stations) > 1:
        done = {r[0] for r in ch.query(
            "SELECT station_id FROM weather WHERE kind = 'observed' GROUP BY station_id "
            "HAVING min(date) <= '2022-01-01'").result_rows}
    new_stations = [s for s in stations if s["station_id"] not in done]
    existing_stations = [s for s in stations if s["station_id"] in done]
    print(f"{len(existing_stations)} stations already loaded (refreshing recent forecast), "
          f"{len(new_stations)} new stations")
    total, chunk = 0, 50  # insert every 50 stations so a failure keeps earlier work
    for i in range(0, len(new_stations), chunk):
        total += load(ch, new_stations[i:i + chunk])
        print(f"  new {min(i + chunk, len(new_stations))}/{len(new_stations)} stations, {total:,} rows")
    for i in range(0, len(existing_stations), chunk):
        total += refresh_recent(ch, existing_stations[i:i + chunk])
        print(f"  refresh {min(i + chunk, len(existing_stations))}/{len(existing_stations)} stations, {total:,} rows")


if __name__ == "__main__":
    main()
