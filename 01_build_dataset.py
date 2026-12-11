# 01 - Build the weekly data
# Run: python 01_build_dataset.py --data . --out pipeline_output
import os, sys
from types import SimpleNamespace
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

opt = dict(data=".", out="pipeline_output", sales="pharmacy_sales_2024_2025.csv", mapping="product_mapping.csv",
           ewars="ewars_weekly_2024_2025.csv", weather="weather_kathmandu_2024_2025.csv")
for k, v in zip(sys.argv[1::2], sys.argv[2::2]):
    opt[k.lstrip("-")] = v
args = SimpleNamespace(**opt)
os.makedirs(args.out, exist_ok=True)
rep = []
def log(s=""):
    print(s); rep.append(s)

sales = pd.read_csv(os.path.join(args.data, args.sales), parse_dates=["date"])
mapping = pd.read_csv(os.path.join(args.data, args.mapping))
ew = pd.read_csv(os.path.join(args.data, args.ewars))
wx = pd.read_csv(os.path.join(args.data, args.weather), parse_dates=["date"])

log("# Data quality report")
log(f"- sales rows: {len(sales):,}; pharmacies: {sales.pharmacy_id.nunique()}; dates {sales.date.min().date()} to {sales.date.max().date()}")
if "data_source" in sales.columns:
    log(f"- data_source values in sales file: {sorted(sales.data_source.unique())}")

# match brand names to generic names and ATC codes
unmapped = sorted(set(sales.medicine_name) - set(mapping.medicine_name_as_recorded))
log(f"- product names not in mapping table: {len(unmapped)} {unmapped if unmapped else ''}")
sales = sales.merge(mapping.rename(columns={"medicine_name_as_recorded": "medicine_name", "atc_code": "atc_map"}),
                    on="medicine_name", how="left")
bad_atc = (sales.atc_code != sales.atc_map).sum()
log(f"- rows where recorded ATC disagrees with mapping table: {bad_atc}")

days = pd.date_range(sales.date.min(), sales.date.max(), freq="D")
daily = (sales[sales.record_status == "recorded"]
         .groupby(["pharmacy_id", "atc_code", "generic_name", "date"]).units_dispensed.sum().reset_index())
so_daily = (sales.groupby(["pharmacy_id", "atc_code", "date"]).stockout_flag.max().reset_index())
outage = sales[sales.record_status == "not_recorded"].groupby("pharmacy_id").date.apply(lambda s: sorted(set(s)))

def runs(dates):
    out, dates = [], sorted(dates)
    if not dates: return out
    s = p = dates[0]
    for d in dates[1:]:
        if (d - p).days == 1: p = d
        else: out.append((s, p, (p - s).days + 1)); s = p = d
    out.append((s, p, (p - s).days + 1)); return out

series = []
log("\n## Recording gaps (system outages)")
for pid in sorted(sales.pharmacy_id.unique()):
    g = runs(outage.get(pid, []))
    for a, b, n in g:
        rule = "forward-fill" if n <= 3 else ("interpolate" if n <= 7 else "STRUCTURALLY MISSING (left blank, flagged)")
        log(f"- {pid}: {a.date()} to {b.date()} ({n} days) -> {rule}")
    for atc in sorted(sales.atc_code.unique()):
        gen = sales.loc[sales.atc_code == atc, "generic_name"].iloc[0]
        s = (daily[(daily.pharmacy_id == pid) & (daily.atc_code == atc)].set_index("date").units_dispensed
             .reindex(days).astype(float))
        imputed = pd.Series(0, index=days); structural = pd.Series(0, index=days)
        for a, b, n in g:
            before, after = a - pd.Timedelta(days=1), b + pd.Timedelta(days=1)
            idx = pd.date_range(a, b)
            if n <= 3:
                s.loc[idx] = s.get(before, np.nan); imputed.loc[idx] = 1
            elif n <= 7:
                s.loc[idx] = np.linspace(s.get(before, np.nan), s.get(after, np.nan), n + 2)[1:-1]; imputed.loc[idx] = 1
            else:
                s.loc[idx] = np.nan; structural.loc[idx] = 1
        d = pd.DataFrame({"date": days, "pharmacy_id": pid, "atc_code": atc, "generic_name": gen,
                          "units": s.values, "imputed_day": imputed.values, "structural_gap_day": structural.values})
        series.append(d)
daily_full = pd.concat(series).merge(so_daily, on=["pharmacy_id", "atc_code", "date"], how="left")
daily_full["stockout_flag"] = daily_full.stockout_flag.fillna(0)

wk_map = sales[["date", "epi_year", "epi_week"]].drop_duplicates()
daily_full = daily_full.merge(wk_map, on="date", how="left")
weekly = (daily_full.groupby(["pharmacy_id", "atc_code", "generic_name", "epi_year", "epi_week"])
          .agg(week_start=("date", "min"),
               units=("units", lambda x: x.sum(min_count=len(x))),
               imputed_days=("imputed_day", "sum"),
               structural_gap_days=("structural_gap_day", "sum"),
               stockout_days=("stockout_flag", "sum")).reset_index())
weekly["structural_gap_week"] = (weekly.structural_gap_days > 0).astype(int)
weekly["stockout_week"] = (weekly.stockout_days > 0).astype(int)
log("\n## Weekly series")
log(f"- weekly rows: {len(weekly):,} (series: {weekly.groupby(['pharmacy_id','atc_code']).ngroups}, weeks per series: {weekly.groupby(['pharmacy_id','atc_code']).size().iloc[0]})")
log(f"- weeks with imputed days: {(weekly.imputed_days > 0).sum()} rows; structurally missing weeks: {weekly.structural_gap_week.sum()} rows (units left blank)")
log(f"- weeks containing stockout days: {weekly.stockout_week.sum()} rows (units kept, flag added; consider excluding from training)")

wx = wx.merge(wk_map, on="date", how="inner")
wxw = (wx.groupby(["epi_year", "epi_week"])
       .agg(temp_min_mean=("min_temp_c", "mean"), temp_max_mean=("max_temp_c", "mean"),
            rain_total=("rainfall_mm", "sum"), humidity_mean=("humidity_pct", "mean"),
            uv_mean=("uv_index", "mean")).reset_index())
ewk = ew.rename(columns={"Year": "epi_year", "Epi_Week": "epi_week"})
keep = ["epi_year", "epi_week", "AGE", "SARI", "Cholera", "Dengue", "Kala_azar", "Malaria", "data_status", "table_def"]
ewk = ewk[keep].rename(columns={c: "ewars_" + c for c in keep[2:8]}).rename(columns={"data_status": "ewars_status", "table_def": "ewars_table_def"})

timeline = (weekly[["epi_year", "epi_week"]].drop_duplicates().sort_values(["epi_year", "epi_week"]).reset_index(drop=True))
timeline["week_index"] = range(len(timeline))
ctx = timeline.merge(wxw, on=["epi_year", "epi_week"], how="left").merge(ewk, on=["epi_year", "epi_week"], how="left")
# use past weeks only and do not fill missing EWARS weeks
for c in ["ewars_AGE", "ewars_SARI", "ewars_Dengue", "ewars_Malaria", "ewars_Cholera", "ewars_Kala_azar"]:
    ctx[c + "_lag1"] = ctx[c].shift(1)
    ctx[c + "_lag2"] = ctx[c].shift(2)
for c in ["temp_min_mean", "rain_total", "humidity_mean"]:
    ctx[c + "_lag1"] = ctx[c].shift(1); ctx[c + "_lag2"] = ctx[c].shift(2)
ctx["ewars_missing"] = ctx.ewars_AGE.isna().astype(int)
miss = ctx[ctx.ewars_missing == 1][["epi_year", "epi_week"]].values.tolist()
log("\n## External covariates")
log(f"- weeks with no EWARS bulletin (left blank, NOT interpolated): {len(miss)} -> {miss}")
log("- EWARS features are lagged >= 1 week because a bulletin is only published after its week ends (avoids leakage).")

m = weekly.merge(ctx, on=["epi_year", "epi_week"], how="left").sort_values(["pharmacy_id", "atc_code", "week_index"])
g = m.groupby(["pharmacy_id", "atc_code"])
m["units_lag1"] = g.units.shift(1); m["units_lag2"] = g.units.shift(2); m["units_lag4"] = g.units.shift(4)
m["units_roll4_mean"] = g.units.transform(lambda s: s.shift(1).rolling(4).mean())
m["sin_week"] = np.sin(2 * np.pi * m.epi_week / 52); m["cos_week"] = np.cos(2 * np.pi * m.epi_week / 52)
m.to_csv(os.path.join(args.out, "weekly_master_dataset.csv"), index=False)
log(f"\n- master dataset: {m.shape[0]:,} rows x {m.shape[1]} columns -> weekly_master_dataset.csv")

rows = []
for (pid, atc), s in m.groupby(["pharmacy_id", "atc_code"]):
    u = s.units.dropna()
    nz = u[u > 0]
    adi = len(u) / max(len(nz), 1)
    cv2 = (nz.std(ddof=0) / nz.mean()) ** 2 if len(nz) > 1 else np.nan
    cls = ("smooth" if adi < 1.32 and cv2 < 0.49 else "erratic" if adi < 1.32 else
           "intermittent" if cv2 < 0.49 else "lumpy")
    rows.append(dict(pharmacy_id=pid, atc_code=atc, generic_name=s.generic_name.iloc[0], weeks=len(u),
                     zero_week_share=round((u == 0).mean(), 3), ADI=round(adi, 2), CV2=round(cv2, 3), class_=cls))
adi = pd.DataFrame(rows).rename(columns={"class_": "demand_class"})
adi.to_csv(os.path.join(args.out, "adi_cv2_classification.csv"), index=False)
log("\n## Demand classification")
log(adi.demand_class.value_counts().to_string())
log("- series with > 30% zero weeks (H2 candidates): " + ", ".join(f"{r.pharmacy_id}:{r.generic_name}" for r in adi.itertuples() if r.zero_week_share > 0.30))

pid0 = sorted(m.pharmacy_id.unique())[0]
a = m[(m.pharmacy_id == pid0) & (m.atc_code == "A07CA")]
fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(a.week_index, a.units, label=f"ORS packs ({pid0})", color="tab:blue")
ax.set_xlabel("week index (0 = first week of 2024)"); ax.set_ylabel("packs / week")
ax2 = ax.twinx(); ax2.plot(a.week_index, a.ewars_AGE, color="tab:red", alpha=.6, label="AGE cases (EWARS)")
ax2.set_ylabel("AGE cases / week")
ax.set_title("ORS sales vs real AGE surveillance counts")
l1, n1 = ax.get_legend_handles_labels(); l2, n2 = ax2.get_legend_handles_labels(); ax.legend(l1 + l2, n1 + n2, loc="upper left")
fig.tight_layout(); fig.savefig(os.path.join(args.out, "fig1_ors_vs_age.png"), dpi=150); plt.close(fig)

fig, ax = plt.subplots(figsize=(7, 5))
pal = dict(zip(sorted(adi.pharmacy_id.unique()), ["tab:blue", "tab:orange", "tab:green", "tab:red", "tab:purple"]))
for r in adi.itertuples():
    ax.scatter(r.ADI, r.CV2, color=pal[r.pharmacy_id])
    ax.annotate(r.generic_name[:12], (r.ADI, r.CV2), fontsize=6)
ax.axvline(1.32, ls="--", c="grey"); ax.axhline(0.49, ls="--", c="grey")
ax.set_xlabel("ADI"); ax.set_ylabel("CV$^2$"); ax.set_title("Syntetos-Boylan classification (one colour per pharmacy)")
fig.tight_layout(); fig.savefig(os.path.join(args.out, "fig2_adi_cv2.png"), dpi=150); plt.close(fig)

with open(os.path.join(args.out, "data_quality_report.md"), "w") as f:
    f.write("\n".join(rep))
print("\nDone.")
