# 05 - Best possible score for Pharmacies C and D
# Run: python 05_oracle_noise_floor.py --results results --oracle oracle_expected_weekly_C_D.csv
import argparse, os
import numpy as np, pandas as pd
ap = argparse.ArgumentParser()
ap.add_argument("--results", default="results"); ap.add_argument("--master", default="pipeline_output/weekly_master_dataset.csv")
ap.add_argument("--oracle", default="oracle_expected_weekly_C_D.csv")
a, _ = ap.parse_known_args()
f = pd.read_csv(os.path.join(a.results, "forecasts_long.csv")); f = f[f.actual.notna()]
m = pd.read_csv(a.master); m["series"] = m.pharmacy_id + "|" + m.generic_name
U = m.pivot(index="week_index", columns="series", values="units")
o = pd.read_csv(a.oracle); o["series"] = o.pharmacy_id + "|" + o.generic_name
f = f[f.series.isin(o.series.unique())].merge(o[["series", "week_index", "expected_units"]], on=["series", "week_index"], how="left")
sc = {(s, t): max(np.abs(np.diff(U[s].loc[:t - 1].dropna().values)).mean(), 0.05) for s, t in set(zip(f.series, f.week_index))}
f["scale"] = [sc[(s, t)] for s, t in zip(f.series, f.week_index)]
orc = f.drop_duplicates(["series", "week_index"]).assign(model="ORACLE", forecast=lambda d: d.expected_units)
allm = pd.concat([f[f.model.isin(["Naive", "SMA4", "ETS", "ARIMA", "ARIMAX", "RF_F0", "RF_F3", "XGB_F0", "XGB_F3"])], orc], ignore_index=True)
allm["ase"] = (allm.actual - allm.forecast).abs() / allm.scale
t = allm.groupby(["model", "series"]).ase.mean().groupby("model").mean().sort_values().rename("MASE").reset_index()
t["gap_to_oracle_pct"] = 100 * (t.MASE / t.loc[t.model == "ORACLE", "MASE"].iloc[0] - 1)
os.makedirs(os.path.join(a.results, "tables"), exist_ok=True)
t.to_csv(os.path.join(a.results, "tables", "oracle_noise_floor.csv"), index=False); print(t.round(3).to_string(index=False))
