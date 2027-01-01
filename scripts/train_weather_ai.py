"""TWEF-IA phase 1: build matched forecast/reanalysis dataset and benchmark.
Run from repository root: pip install pandas numpy requests scikit-learn
python scripts/train_weather_ai.py
Optional: pip install xgboost
Reanalysis is a modeled reference, not an on-site measurement.
Only 100 m hub parks are included to avoid mixing reference heights.
Outputs are local; no production forecast is changed.
"""
import json, pathlib, time, argparse
import numpy as np
import pandas as pd
import requests
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.ensemble import HistGradientBoostingRegressor

ROOT = pathlib.Path(__file__).resolve().parents[1]
parser=argparse.ArgumentParser()
parser.add_argument("--source",choices=["ifs","twef"],default="ifs")
args=parser.parse_args()
OUT = ROOT / "ai_results" / args.source
OUT.mkdir(exist_ok=True)
records = []
for path in sorted((ROOT / "data/history").glob("*.json")) if args.source=="twef" else []:
    doc = json.loads(path.read_text())
    issue = pd.Timestamp(doc["generated_at"])
    for item in doc["result"]:
        p = item["p"]
        if p["buje_modelo_m"] != 100:
            continue
        for r in item["rows"]:
            valid = pd.Timestamp(r["time"])
            lead = (valid-issue).total_seconds()/3600
            if lead < 0:
                continue
            records.append(dict(park=p["parque"], lat=float(p["latitud"]),
                lon=float(p["longitud"]), issue=issue, valid=valid, lead=lead,
                wind=r["v"], direction=r["dir"], temp=r["temp"], pressure=r["pr"],
                physical_mw=r["mw"]))
if args.source=="ifs":
    src=(ROOT/"scripts/forecast.cjs").read_text()
    parks=[p for p in json.loads(src.split("const inventory=",1)[1].split(";\nconst parks=",1)[0]) if p["escenario"]=="base" and p["buje_modelo_m"]==100]
    for path in sorted((ROOT/"ai_results"/"ifs_runs").glob("*.json")):
        doc=json.loads(path.read_text())
        issue=pd.Timestamp(doc["initialization_utc"])
        h=doc["hourly"]
        for p in parks:
            if (float(p["latitud"]),float(p["longitud"]))!=(float(doc["lat"]),float(doc["lon"])): continue
            for i,t in enumerate(h["time"]):
                valid=pd.to_datetime(t,utc=True)
                lead=(valid-issue).total_seconds()/3600
                if not 0<lead<=168: continue
                vals=[h[k][i] for k in ["wind_speed_100m","wind_direction_100m","temperature_2m","surface_pressure"]]
                if any(v is None for v in vals): continue
                records.append(dict(park=p["parque"],lat=float(doc["lat"]),lon=float(doc["lon"]),issue=issue,valid=valid,lead=lead,wind=vals[0],direction=vals[1],temp=vals[2],pressure=vals[3]))
if not records:
    raise SystemExit("No archived forecasts found.")
df = pd.DataFrame(records).drop_duplicates(["park","issue","valid"])
# Conservative availability buffer; recent reanalysis can be delayed.
cutoff = pd.Timestamp.now(tz="UTC").normalize()-pd.Timedelta(days=7)
df = df[df.valid < cutoff].copy()
if df.empty:
    raise SystemExit("Not enough matured forecasts yet; retry after reanalysis becomes available.")
refs=[]
for (lat,lon), g in df.groupby(["lat","lon"]):
    start=g.valid.min().strftime("%Y-%m-%d")
    end=g.valid.max().strftime("%Y-%m-%d")
    cache=OUT / f"ref_{lat}_{lon}_{start}_{end}.json"
    if cache.exists():
        data=json.loads(cache.read_text())
    else:
        response=requests.get("https://archive-api.open-meteo.com/v1/archive",
            params=dict(latitude=lat,longitude=lon,start_date=start,end_date=end,
                hourly="wind_speed_100m",wind_speed_unit="ms",timezone="GMT",models="era5"),timeout=90)
        response.raise_for_status()
        data=response.json()
        if "hourly" not in data:
            raise RuntimeError(str(data))
        cache.write_text(json.dumps(data))
        time.sleep(1)
    h=data["hourly"]
    refs.append(pd.DataFrame(dict(lat=lat,lon=lon,valid=pd.to_datetime(h["time"],utc=True),
        reference=h["wind_speed_100m"])))
df=df.merge(pd.concat(refs),on=["lat","lon","valid"],how="inner").dropna(subset=["reference","wind","direction","temp","pressure"])
# Avoid counting colocated parks as independent weather observations.
df=df.drop_duplicates(["lat","lon","issue","valid"])
df.to_csv(OUT/"matched_weather.csv",index=False)
# Split by valid time, with a seven-day embargo and issuance after test boundary.
days=sorted(df.valid.dt.floor("D").unique())
if len(days)<60:
    raise SystemExit(f"Matched {len(df)} rows across {len(days)} days; require 60 days before benchmark.")
boundary=pd.Timestamp(days[int(len(days)*.8)])
train=df[df.valid < boundary-pd.Timedelta(days=7)].copy()
test=df[(df.valid>=boundary)&(df.issue>=boundary)].copy()
if train.empty or test.empty:
    raise SystemExit("Insufficient independent train/test data.")
def features(d):
    x=d[["lat","lon","lead","wind","temp","pressure"]].copy()
    x["sin_dir"]=np.sin(np.deg2rad(d.direction))
    x["cos_dir"]=np.cos(np.deg2rad(d.direction))
    x["sin_hour"]=np.sin(2*np.pi*d.valid.dt.hour/24)
    x["cos_hour"]=np.cos(2*np.pi*d.valid.dt.hour/24)
    x["sin_year"]=np.sin(2*np.pi*d.valid.dt.dayofyear/365.25)
    x["cos_year"]=np.cos(2*np.pi*d.valid.dt.dayofyear/365.25)
    return x
models={"MLP":make_pipeline(StandardScaler(),MLPRegressor(hidden_layer_sizes=(64,32),max_iter=200,random_state=42)),
        "HistGradientBoosting":HistGradientBoostingRegressor(random_state=42)}
try:
    from xgboost import XGBRegressor
    models["XGBoost"]=XGBRegressor(n_estimators=200,max_depth=4,learning_rate=.05,n_jobs=2,random_state=42)
except ImportError:
    pass
preds={args.source+"_weather_baseline":test.wind.to_numpy()}
for name,model in models.items():
    model.fit(features(train),train.reference-train.wind)
    preds[name]=np.maximum(0,test.wind.to_numpy()+model.predict(features(test)))
scores=[]
for name,pred in preds.items():
    for label,mask in [("all",np.ones(len(test),dtype=bool)),("0-24h",test.lead<=24),("24-72h",(test.lead>24)&(test.lead<=72)),("72-168h",test.lead>72)]:
        if not np.any(mask): continue
        y=test.reference.to_numpy()[mask]
        p=pred[mask]
        scores.append(dict(model=name,horizon=label,n=len(y),mae=mean_absolute_error(y,p),rmse=np.sqrt(mean_squared_error(y,p)),bias=float(np.mean(p-y))))
pd.DataFrame(scores).to_csv(OUT/"metrics.csv",index=False)
print(pd.DataFrame(scores).to_string(index=False))
print("Reference: ERA5 100 m wind, not measured generation. No production deployment.")
