"""Download ECMWF IFS archived runs, separately from operational TWEF history.
Default pilot: 90 daily runs, 10 parks with 100 m modeled hub height.
Run locally: python scripts/backfill_weather_ai.py
Dependencies: requests, pandas. Respect Open-Meteo non-commercial limits.
"""
import argparse, json, pathlib, time
import pandas as pd
import requests
P=argparse.ArgumentParser()
P.add_argument("--start",default="2026-07-01")
P.add_argument("--end",default="2026-09-28")
args=P.parse_args()
root=pathlib.Path(__file__).resolve().parents[1]
out=root/"ai_results"/"ifs_runs"
out.mkdir(parents=True,exist_ok=True)
src=(root/"scripts/forecast.cjs").read_text()
parks=[p for p in json.loads(src.split("const inventory=",1)[1].split(";\nconst parks=",1)[0]) if p["escenario"]=="base" and p["buje_modelo_m"]==100]
variables=["wind_speed_100m","wind_direction_100m","temperature_2m","surface_pressure"]
for day in pd.date_range(args.start,args.end):
    run=day.strftime("%Y-%m-%dT00:00")
    for lat,lon in sorted({(p["latitud"],p["longitud"]) for p in parks}):
        path=out/f"{day:%Y-%m-%d}_{lat}_{lon}.json"
        if path.exists(): continue
        q=dict(latitude=lat,longitude=lon,run=run,models="ecmwf_ifs",hourly=",".join(variables),wind_speed_unit="ms",timezone="GMT",forecast_days=8)
        r=requests.get("https://single-runs-api.open-meteo.com/v1/forecast",params=q,timeout=90)
        if r.status_code==429:
            raise SystemExit("Rate limit reached; resume later. Cached runs retained.")
        r.raise_for_status()
        d=r.json()
        h=d.get("hourly",{})
        if not all(k in h for k in ["time"]+variables): raise RuntimeError(str(d))
        path.write_text(json.dumps(dict(initialization_utc=run+"Z",model="ecmwf_ifs",lat=lat,lon=lon,hourly=h)))
        time.sleep(2)
    print(run,flush=True)
print("Download complete. Archived IFS runs are not operational TWEF forecasts.")
