#!/usr/bin/env python3
"""
EnergyAI Phase 2 - revised, topology-aware forecasting and anomaly screening.

Battery sign convention supplied by the system owner:
  battery_power_w < 0 : battery discharging (supplying energy)
  battery_power_w > 0 : battery charging (consuming energy)

Therefore, using the available power-flow measurements:
  estimated_supply_w = pv_power_w + grid_power_w - battery_power_w
  balance_residual_w = estimated_supply_w - load_power_w

For the fully off-grid Office, grid power is excluded from the balance equation
and separately checked for unexpected non-zero readings. For the hybrid Home,
grid power is included; grid import itself is not treated as an anomaly.

Forecasting:
  Future target = nearest observed target at t + horizon, within tolerance.
  Features are measurements available at the forecast issue timestamp only.
  No interpolation across long gaps. Chronological 75/25 split by issue time.
"""
from pathlib import Path
import argparse, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor, IsolationForest
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

TARGETS = ["pv_power_w", "load_power_w"]
FEATURES_BASE = [
    "hour_sin", "hour_cos", "dow_sin", "dow_cos",
    "pv_power_w", "load_power_w", "battery_power_w",
    "battery_soc_percent", "battery_voltage_v",
]
HOME_FEATURES = FEATURES_BASE + ["grid_power_w"]
OFFICE_FEATURES = FEATURES_BASE
MAX_TARGET_TOLERANCE_MIN = 15
LONG_GAP_MIN = 180
RANDOM_STATE = 42

def load_site(path, expected_site):
    df = pd.read_csv(path, parse_dates=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
    required = ["timestamp", "pv_power_w", "load_power_w", "battery_power_w",
                "battery_soc_percent", "battery_voltage_v", "grid_power_w"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"{path}: missing required columns {missing}")
    df["site_name"] = expected_site
    return df

def prepare_features(df):
    d = df.copy()
    ts = pd.to_datetime(d["timestamp"])
    hour = ts.dt.hour + ts.dt.minute / 60.0
    dow = ts.dt.dayofweek
    d["hour_sin"] = np.sin(2*np.pi*hour/24)
    d["hour_cos"] = np.cos(2*np.pi*hour/24)
    d["dow_sin"] = np.sin(2*np.pi*dow/7)
    d["dow_cos"] = np.cos(2*np.pi*dow/7)
    d["gap_from_previous_min"] = ts.diff().dt.total_seconds()/60
    d["long_gap_before"] = (d["gap_from_previous_min"] > LONG_GAP_MIN).astype(int)
    # Missing sensor channels are retained as missing. Only battery voltage is
    # median-imputed for modelling, with an explicit missingness indicator.
    d["battery_voltage_missing"] = d["battery_voltage_v"].isna().astype(int)
    d["battery_voltage_v"] = d["battery_voltage_v"].fillna(d["battery_voltage_v"].median())
    return d

def make_future_targets(df, horizon_min, tolerance_min=MAX_TARGET_TOLERANCE_MIN):
    """Match each issue row to the nearest future observation around t+horizon."""
    ts = pd.to_datetime(df["timestamp"]).to_numpy(dtype="datetime64[ns]")
    rows = []
    target_delta = np.timedelta64(horizon_min, "m")
    tol_ns = tolerance_min * 60 * 1_000_000_000
    for i, current_ts in enumerate(ts):
        target_ts = current_ts + target_delta
        j = int(np.searchsorted(ts, target_ts, side="left"))
        candidates = [k for k in (j-1, j) if k > i and k < len(ts)]
        if not candidates:
            continue
        k = min(candidates, key=lambda x: abs(int((ts[x]-target_ts)/np.timedelta64(1,"ns"))))
        delta_ns = abs(int((ts[k]-target_ts)/np.timedelta64(1,"ns")))
        if delta_ns > tol_ns:
            continue
        row = df.iloc[i].copy()
        row["target_timestamp"] = df.iloc[k]["timestamp"]
        row["target_offset_min"] = (pd.Timestamp(df.iloc[k]["timestamp"]) - pd.Timestamp(current_ts)).total_seconds()/60
        for target in TARGETS:
            row[f"future_{target}"] = df.iloc[k][target]
        rows.append(row)
    return pd.DataFrame(rows)

def metrics(y, pred):
    return {
        "mae_w": float(mean_absolute_error(y, pred)),
        "rmse_w": float(np.sqrt(mean_squared_error(y, pred))),
        "r2": float(r2_score(y, pred)) if len(y) > 1 else None
    }

def run_forecasts(df, site, outdir):
    features = HOME_FEATURES if site == "Home" else OFFICE_FEATURES
    # Exclude records with any missing required feature rather than fabricating
    # values for entirely absent channels.
    results = []
    for horizon in (30, 60):
        pairs = make_future_targets(df, horizon)
        if pairs.empty:
            continue
        pairs = pairs.dropna(subset=features + [f"future_{t}" for t in TARGETS]).copy()
        if len(pairs) < 12:
            print(f"{site} {horizon}m: insufficient matched pairs ({len(pairs)})")
            continue
        pairs = pairs.sort_values("timestamp").reset_index(drop=True)
        split = int(len(pairs)*0.75)
        split = max(1, min(split, len(pairs)-1))
        X_train, X_test = pairs.loc[:split-1, features], pairs.loc[split:, features]
        for target in TARGETS:
            y_train = pairs.loc[:split-1, f"future_{target}"]
            y_test = pairs.loc[split:, f"future_{target}"]
            model = RandomForestRegressor(
                n_estimators=300, min_samples_leaf=2,
                random_state=RANDOM_STATE, n_jobs=-1
            )
            model.fit(X_train, y_train)
            pred = model.predict(X_test)
            persistence = pairs.loc[split:, target].to_numpy(dtype=float)
            m = metrics(y_test, pred)
            base_m = metrics(y_test, persistence)
            results.append({
                "site": site, "horizon_min": horizon, "target": target,
                "matched_pairs": len(pairs), "train_n": len(X_train), "test_n": len(X_test),
                "model": m, "persistence": base_m
            })
            pred_df = pairs.loc[split:, ["timestamp", "target_timestamp", "target_offset_min"]].copy()
            pred_df["actual"] = y_test.to_numpy()
            pred_df["random_forest_prediction"] = pred
            pred_df["persistence_prediction"] = persistence
            pred_df.to_csv(outdir/f"{site.lower()}_{horizon}m_{target}_predictions.csv", index=False)
            fig, ax = plt.subplots(figsize=(11,4))
            ax.plot(pred_df["target_timestamp"], pred_df["actual"], marker="o", label="Actual")
            ax.plot(pred_df["target_timestamp"], pred_df["random_forest_prediction"], marker="x", linestyle="--", label="Random Forest")
            ax.plot(pred_df["target_timestamp"], pred_df["persistence_prediction"], marker=".", linestyle=":", label="Persistence")
            ax.set_title(f"{site} - {target.replace('_',' ').title()} {horizon}-minute forecast (test)")
            ax.set_ylabel("Power (W)"); ax.legend(); fig.autofmt_xdate(); fig.tight_layout()
            fig.savefig(outdir/f"{site.lower()}_{horizon}m_{target}_forecast.png", dpi=150)
            plt.close(fig)
    return results

def anomaly_screen(df, site):
    d = df.copy()
    # Battery power negative means discharge; positive means charge.
    # A negative battery reading adds to supply, hence subtract signed battery power.
    if site == "Home":
        d["estimated_supply_w"] = d["pv_power_w"] + d["grid_power_w"] - d["battery_power_w"]
        d["balance_basis"] = "PV + grid - signed battery power"
    else:
        d["estimated_supply_w"] = d["pv_power_w"] - d["battery_power_w"]
        d["balance_basis"] = "PV - signed battery power (off-grid)"
    d["balance_residual_w"] = d["estimated_supply_w"] - d["load_power_w"]
    denom = d["load_power_w"].abs().clip(lower=100)
    d["balance_residual_pct"] = 100*d["balance_residual_w"]/denom
    d["anomaly_balance"] = (d["load_power_w"] > 100) & (d["balance_residual_pct"].abs() > 50)
    # Keep the previously explored 3 kW screening threshold as a provisional
    # flag only; it is not represented as an equipment limit.
    d["anomaly_battery_power"] = d["battery_power_w"].abs() > 3000
    if site == "Office":
        d["anomaly_grid_topology"] = d["grid_power_w"].abs() > 50
    else:
        # Home is grid-connected; grid import is context, not an anomaly rule.
        d["anomaly_grid_topology"] = False
    # Site-specific Isolation Forest features: exclude grid for off-grid Office.
    feats = ["pv_power_w","battery_power_w","battery_voltage_v","load_power_w","battery_soc_percent"]
    if site == "Home":
        feats.append("grid_power_w")
    z = d[feats].copy()
    for c in z.columns:
        z[c] = z[c].fillna(z[c].median())
    if len(z) >= 20:
        iso = IsolationForest(contamination=0.06, random_state=RANDOM_STATE)
        d["anomaly_isolation_forest"] = iso.fit_predict(z) == -1
    else:
        d["anomaly_isolation_forest"] = False
    d["anomaly_rule"] = d[["anomaly_balance","anomaly_battery_power","anomaly_grid_topology"]].any(axis=1)
    d["anomaly_reason"] = ""
    d.loc[d["anomaly_balance"], "anomaly_reason"] += "Energy-balance residual >50%; "
    d.loc[d["anomaly_battery_power"], "anomaly_reason"] += "|battery power| >3000 W (provisional); "
    d.loc[d["anomaly_grid_topology"], "anomaly_reason"] += "Non-zero grid reading at off-grid site; "
    return d

def plot_site(d, site, outdir):
    # Main telemetry
    fig, ax = plt.subplots(figsize=(11,4))
    ax.plot(d.timestamp,d.pv_power_w,label="PV (W)")
    ax.plot(d.timestamp,d.load_power_w,label="Load (W)")
    ax.set_title(f"{site} - PV generation and load"); ax.set_ylabel("Power (W)"); ax.legend()
    fig.autofmt_xdate(); fig.tight_layout(); fig.savefig(outdir/f"{site.lower()}_pv_load.png",dpi=150); plt.close(fig)
    # Battery state
    fig, ax1 = plt.subplots(figsize=(11,4))
    ax1.plot(d.timestamp,d.battery_soc_percent,color="tab:purple",label="SoC (%)")
    ax1.set_ylabel("SoC (%)")
    ax2=ax1.twinx(); ax2.plot(d.timestamp,d.battery_voltage_v,color="tab:cyan",label="Voltage (V)")
    ax2.set_ylabel("Voltage (V)")
    ax1.set_title(f"{site} - Battery SoC and voltage")
    fig.autofmt_xdate(); fig.tight_layout(); fig.savefig(outdir/f"{site.lower()}_battery.png",dpi=150); plt.close(fig)
    # Site-specific balance residual and anomaly markers
    fig, ax=plt.subplots(figsize=(11,4))
    ax.plot(d.timestamp,d.balance_residual_w,label="Estimated supply - load (W)")
    flags=d[d.anomaly_rule]
    if len(flags): ax.scatter(flags.timestamp,flags.balance_residual_w,color="red",label=f"Rule flags ({len(flags)})",zorder=4)
    ax.axhline(0,color="black",linewidth=.8); ax.set_title(f"{site} - topology-aware energy-balance screening")
    ax.set_ylabel("Residual (W)"); ax.legend(); fig.autofmt_xdate(); fig.tight_layout()
    fig.savefig(outdir/f"{site.lower()}_balance_anomalies.png",dpi=150); plt.close(fig)
    # Hourly means
    tmp=d.copy(); tmp["hour"]=tmp.timestamp.dt.hour
    h=tmp.groupby("hour")[["pv_power_w","load_power_w"]].mean()
    fig,ax=plt.subplots(figsize=(9,4))
    ax.plot(h.index,h.pv_power_w,marker="o",label="Mean PV")
    ax.plot(h.index,h.load_power_w,marker="o",label="Mean load")
    ax.set_xticks(range(24)); ax.set_xlabel("Hour of day"); ax.set_ylabel("Power (W)")
    ax.set_title(f"{site} - Mean PV and load by hour"); ax.legend(); fig.tight_layout()
    fig.savefig(outdir/f"{site.lower()}_hourly.png",dpi=150); plt.close(fig)
    d.to_csv(outdir/f"{site.lower()}_anomaly_results.csv",index=False)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--home",default="energy_demo_sample_home.csv")
    ap.add_argument("--office",default="energy_demo_sample_office.csv")
    ap.add_argument("--out",default="energyai_phase2_results")
    args=ap.parse_args()
    out=Path(args.out); out.mkdir(parents=True,exist_ok=True)
    home=prepare_features(load_site(args.home,"Home"))
    office=prepare_features(load_site(args.office,"Office"))
    all_results=[]
    for site,df in [("Home",home),("Office",office)]:
        screened=anomaly_screen(df,site)
        plot_site(screened,site,out)
        print(f"{site}: n={len(df)}, rule flags={int(screened.anomaly_rule.sum())}, IF flags={int(screened.anomaly_isolation_forest.sum())}")
        all_results.extend(run_forecasts(df,site,out))
    (out/"forecast_metrics.json").write_text(json.dumps(all_results,indent=2))
    flat=[]
    for r in all_results:
        for model_key in ("model","persistence"):
            flat.append({
                "site":r["site"],"horizon_min":r["horizon_min"],"target":r["target"],
                "matched_pairs":r["matched_pairs"],"train_n":r["train_n"],"test_n":r["test_n"],
                "model_type":model_key,**r[model_key]
            })
    pd.DataFrame(flat).to_csv(out/"forecast_metrics.csv",index=False)
    print("\nForecast metrics:")
    if flat: print(pd.DataFrame(flat).to_string(index=False))
    print(f"\nResults saved to: {out.resolve()}")

if __name__=="__main__":
    main()
