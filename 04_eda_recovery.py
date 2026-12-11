# 04 - Data plots and the check of the built-in effects
# Run: python 04_eda_recovery.py --data . --master pipeline_output/weekly_master_dataset.csv --adi pipeline_output/adi_cv2_classification.csv --out results
import argparse, os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.api as sm
from statsmodels.tsa.seasonal import STL

ap = argparse.ArgumentParser()
ap.add_argument("--data", default=".")
ap.add_argument("--master", default="pipeline_output/weekly_master_dataset.csv")
ap.add_argument("--adi", default="pipeline_output/adi_cv2_classification.csv")
ap.add_argument("--out", default="results")
ap.add_argument("--ewars", default="ewars_weekly_2024_2025.csv")
ap.add_argument("--weather", default="weather_kathmandu_2024_2025.csv")
args, _ = ap.parse_known_args()
TAB, FIG = os.path.join(args.out, "tables"), os.path.join(args.out, "figures")
os.makedirs(TAB, exist_ok=True); os.makedirs(FIG, exist_ok=True)
sns.set_theme(style="whitegrid", context="notebook")
def savefig(n): plt.tight_layout(); plt.savefig(os.path.join(FIG, n), dpi=200); plt.close()

m = pd.read_csv(args.master); m["series"] = m.pharmacy_id + "|" + m.generic_name
ew = pd.read_csv(os.path.join(args.data, args.ewars)); wx = pd.read_csv(os.path.join(args.data, args.weather), parse_dates=["date"])
adi = pd.read_csv(args.adi)

ew["wi"] = np.where(ew.Year == 2024, ew.Epi_Week - 1, ew.Epi_Week + 51)
fig, axes = plt.subplots(3, 2, figsize=(11, 8), sharex=True)
for ax, c in zip(axes.ravel(), ["AGE", "SARI", "Dengue", "Malaria", "Cholera", "Kala_azar"]):
    ax.plot(ew.wi, ew[c], lw=1.4, color="#2f5d8a"); ax.set_title(c); ax.set_ylabel("cases / week")
for ax in axes[-1]: ax.set_xlabel("week index (0 = week 1 of 2024)")
fig.suptitle("EDCD EWARS weekly counts (real data; gaps = no bulletin)", y=1.0)
savefig("eda_ewars_series.png")

wx["month"] = wx.date.dt.month
mon = wx.groupby("month").agg(tmin=("min_temp_c", "mean"), tmax=("max_temp_c", "mean"), rain=("rainfall_mm", "sum") )
mon["rain"] = mon.rain / 2
fig, ax = plt.subplots(figsize=(8, 4))
ax.bar(mon.index, mon.rain, color="#a6cee3", label="mean monthly rainfall (mm)"); ax.set_ylabel("mm")
ax2 = ax.twinx(); ax2.plot(mon.index, mon.tmax, "r-o", label="max temp"); ax2.plot(mon.index, mon.tmin, "b-o", label="min temp"); ax2.set_ylabel("deg C")
ax.set_xlabel("month"); ax.set_title("Kathmandu weather 2024-2025 (ERA5 reanalysis, monthly means)")
h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels(); ax.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=8)
savefig("eda_weather_climatology.png")

grp = {"ORS": "Rehydration", "Zinc": "Rehydration", "Metronidazole": "Anti-infective GI", "Ciprofloxacin": "Anti-infective GI", "Paracetamol": "Fever/analgesic",
       "Amoxicillin": "Respiratory", "Azithromycin": "Respiratory", "Cetirizine": "Respiratory", "Cough syrup DXM": "Respiratory",
       "Albendazole": "Low-turnover", "Fluconazole": "Low-turnover", "Artemether-lumefantrine": "Low-turnover"}
m["group"] = m.generic_name.map(grp)
g = m.groupby(["pharmacy_id", "group", "week_index"]).units.sum(min_count=1).reset_index()
fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True)
for ax, (ph, d) in zip(axes.ravel(), g.groupby("pharmacy_id")):
    for gr, dd in d.groupby("group"):
        if gr in ("Low-turnover",): continue
        ax.plot(dd.week_index, dd.units, label=gr, lw=1.2)
    ax.set_title(ph)
axes[0, 0].legend(fontsize=7); fig.supxlabel("week index"); fig.supylabel("units per week")
savefig("eda_demand_by_group.png")

q = m.assign(flag=np.where(m.structural_gap_week == 1, 2, np.where(m.stockout_week == 1, 1, 0)))
mat = q.pivot(index="series", columns="week_index", values="flag")
fig, ax = plt.subplots(figsize=(11, 8))
sns.heatmap(mat, cmap=["#f0f0f0", "#fdae61", "#d7191c"], cbar=False, ax=ax, xticklabels=13)
ax.set_title("Data-quality map: orange = stockout week, red = structurally missing week"); ax.set_xlabel("week index"); ax.tick_params(axis="y", labelsize=6)
savefig("eda_quality_map.png")

fig, ax = plt.subplots(figsize=(7, 5))
pal = dict(zip(sorted(adi.pharmacy_id.unique()), ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]))
for r in adi.itertuples():
    ax.scatter(r.ADI, r.CV2, color=pal[r.pharmacy_id], s=40)
for r in adi[adi.demand_class != "smooth"].itertuples():
    ax.annotate(f"{r.generic_name[:10]} ({r.pharmacy_id[-1]})", (r.ADI, r.CV2), fontsize=6)
ax.axvline(1.32, ls="--", c="grey"); ax.axhline(0.49, ls="--", c="grey"); ax.set_xlabel("ADI"); ax.set_ylabel("CV$^2$")
ax.set_title("Syntetos-Boylan classification of the 48 series")
savefig("eda_adi_cv2.png")

fig, axes = plt.subplots(4, 2, figsize=(12, 8), sharex="col")
stl_note = ""
for j, s in enumerate(["Pharmacy_A|ORS", "Pharmacy_A|Amoxicillin"]):
    y = m[m.series == s].sort_values("week_index").set_index("week_index").units.interpolate(limit_direction="both")
    try:
        res = STL(y, period=52, robust=True).fit()
    except Exception as e:
        res = STL(y, period=26, robust=True).fit(); stl_note = "period=26 used (series shorter than two 52-week cycles)"
    for i, (nm, v) in enumerate([("observed", y), ("trend", res.trend), ("seasonal", res.seasonal), ("residual", res.resid)]):
        axes[i, j].plot(v.index, v.values, lw=1.2); axes[i, j].set_ylabel(nm)
    axes[0, j].set_title(s.replace("|", " - "))
open(os.path.join(TAB, "stl_note.txt"), "w").write(stl_note or "STL period=52")
savefig("eda_stl.png")

rows = []
drivers = {"AGE": "ewars_AGE", "SARI": "ewars_SARI", "Dengue": "ewars_Dengue"}
for gname, d in m.groupby("generic_name"):
    d = d.copy(); d["rel"] = d.units / d.groupby("series").units.transform("mean")
    base = d.groupby("week_index").rel.mean()
    ctx = m.drop_duplicates("week_index").set_index("week_index")
    for dn, col in drivers.items():
        for k in range(0, 5):
            x = ctx[col].shift(k)
            j = pd.concat([base, x], axis=1).dropna()
            rows.append(dict(product=gname, driver=dn, lag_weeks=k, corr=j.iloc[:, 0].corr(j.iloc[:, 1])))
cc = pd.DataFrame(rows); cc.to_csv(os.path.join(TAB, "cross_correlation.csv"), index=False)
fig, axes = plt.subplots(1, 3, figsize=(13, 5), sharey=True)
for ax, dn in zip(axes, drivers):
    pv = cc[cc.driver == dn].pivot(index="product", columns="lag_weeks", values="corr")
    sns.heatmap(pv, annot=True, fmt=".2f", cmap="RdBu_r", center=0, vmin=-1, vmax=1, ax=ax, cbar=dn == "Dengue", annot_kws={"size": 7})
    ax.set_title(f"vs {dn} (EWARS)"); ax.set_xlabel("lag (weeks)")
savefig("eda_cross_correlation.png")

truth = {("ORS", "AGE"): 0.70, ("Zinc", "AGE"): 0.70, ("Metronidazole", "AGE"): 0.50, ("Ciprofloxacin", "AGE"): 0.35,
         ("Amoxicillin", "SARI"): 0.60, ("Azithromycin", "SARI"): 0.60, ("Cetirizine", "SARI"): 0.30, ("Cough syrup DXM", "SARI"): 0.70,
         ("Paracetamol", "SARI"): 0.35, ("Paracetamol", "Dengue"): 0.12}
res_rows = []
for (prod, drv), tru in truth.items():
    d = m[(m.generic_name == prod) & m.units.notna() & (m.units > 0) & (m.stockout_week == 0) & (m.structural_gap_week == 0)].dropna(subset=["ewars_AGE_lag1", "ewars_SARI_lag1", "ewars_Dengue_lag1"]).copy()
    X = pd.DataFrame({"x": np.log(d[f"ewars_{drv}_lag1"] / d[f"ewars_{drv}_lag1"].mean()) if drv != "Dengue" else np.log((1 + d.ewars_Dengue_lag1) / (1 + d.ewars_Dengue_lag1.mean()))})
    if prod == "Paracetamol":
        X = pd.DataFrame({"SARI": np.log(d.ewars_SARI_lag1 / d.ewars_SARI_lag1.mean()),
                          "Dengue": np.log((1 + d.ewars_Dengue_lag1) / (1 + d.ewars_Dengue_lag1.mean()))})
    X["cold"] = np.maximum(0, 12 - d.temp_min_mean); X["rain"] = d.rain_total; X["trend"] = d.week_index
    X = pd.concat([X, pd.get_dummies(d.pharmacy_id, drop_first=True).astype(float)], axis=1)
    fit = sm.OLS(np.log(d.units), sm.add_constant(X)).fit()
    key = "x" if prod != "Paracetamol" else drv
    est, (lo, hi) = fit.params[key], fit.conf_int().loc[key]
    res_rows.append(dict(product=prod, driver=drv, true_elasticity=tru, estimated=est, ci_low=lo, ci_high=hi, covered=bool(lo <= tru <= hi), n=int(fit.nobs)))
rec = pd.DataFrame(res_rows); rec.to_csv(os.path.join(TAB, "effect_recovery.csv"), index=False)
fig, ax = plt.subplots(figsize=(6, 5.5))
ax.errorbar(rec.true_elasticity, rec.estimated, yerr=[rec.estimated - rec.ci_low, rec.ci_high - rec.estimated], fmt="o", capsize=3, color="#2f5d8a")
lim = [0, max(rec.ci_high.max(), 0.9) + .05]; ax.plot(lim, lim, "k--", lw=.8)
for r in rec.itertuples(): ax.annotate(f"{r.product[:8]}/{r.driver}", (r.true_elasticity, r.estimated), fontsize=6, xytext=(3, 3), textcoords="offset points")
ax.set_xlabel("true elasticity (simulation)"); ax.set_ylabel("estimated elasticity (OLS)"); ax.set_title("Recovery of built-in effects")
savefig("eda_effect_recovery.png")
print(rec.round(3).to_string(index=False)); print("coverage of 95% CI:", rec.covered.mean())
