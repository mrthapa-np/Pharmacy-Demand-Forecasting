# 03 - Scores, significance tests, plots and the reorder signal
# Run: python 03_evaluate.py --results results --master pipeline_output/weekly_master_dataset.csv --adi pipeline_output/adi_cv2_classification.csv
import argparse, os, json
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

ap = argparse.ArgumentParser()
ap.add_argument("--results", default="results")
ap.add_argument("--master", default="pipeline_output/weekly_master_dataset.csv")
ap.add_argument("--adi", default="pipeline_output/adi_cv2_classification.csv")
args, _ = ap.parse_known_args()
TAB, FIG = os.path.join(args.results, "tables"), os.path.join(args.results, "figures")
os.makedirs(TAB, exist_ok=True); os.makedirs(FIG, exist_ok=True)
sns.set_theme(style="whitegrid", context="notebook")
PAL = {"Naive": "#9e9e9e", "SMA4": "#bdbdbd", "SNaive52": "#757575", "ETS": "#8d6e63", "ARIMA": "#4e79a7", "ARIMAX": "#2f5d8a",
       "RF_F0": "#f1ce63", "RF_F1": "#e6a93b", "RF_F2": "#e17c05", "RF_F3": "#b85c00",
       "XGB_F0": "#a0d9a0", "XGB_F1": "#6cc06c", "XGB_F2": "#3a9d3a", "XGB_F3": "#1b6e1b", "XGBQ75_F3": "#7b3294",
       "Croston": "#4e79a7", "SBA": "#76b7b2", "TSB": "#59a14f", "ZIP": "#edc948", "Hurdle": "#b07aa1"}
def savefig(name):
    plt.tight_layout(); plt.savefig(os.path.join(FIG, name), dpi=200); plt.close()

f = pd.read_csv(os.path.join(args.results, "forecasts_long.csv"))
m = pd.read_csv(args.master); m["series"] = m.pharmacy_id + "|" + m.generic_name
adi = pd.read_csv(args.adi); adi["series"] = adi.pharmacy_id + "|" + adi.generic_name
cls = adi.set_index("series").demand_class
U = m.pivot(index="week_index", columns="series", values="units")
inter = sorted(adi[adi.demand_class.isin(["intermittent", "lumpy"])].series)
scale = {}
for s in U.columns:
    for t in f.week_index.unique():
        obs = U[s].loc[:t - 1].dropna().values
        scale[(s, t)] = max(np.abs(np.diff(obs)).mean(), 0.05) if len(obs) > 2 else 1.0
f["scale"] = [scale[(s, t)] for s, t in zip(f.series, f.week_index)]
f = f[f.actual.notna()].copy()
f["err"] = f.actual - f.forecast
f["ase"] = f.err.abs() / f.scale
f["sse"] = (f.err / f.scale) ** 2
f["cost"] = (3 * np.maximum(f.err, 0) + np.maximum(-f.err, 0)) / f.scale  # a shortage costs 3 times more than extra stock
f["under"] = (f.err > 0).astype(float)
f["class"] = f.series.map(cls)
f["product"] = f.series.str.split("|").str[1]
f["pharmacy"] = f.series.str.split("|").str[0]
def season(w):
    return "Monsoon (wk 23-40)" if 23 <= w <= 40 else ("Winter (wk 47-52, 1-8)" if (w >= 47 or w <= 8) else "Transition (other)")
f["season"] = f.epi_week.map(season)
ALL = ["Naive", "SMA4", "SNaive52", "ETS", "ARIMA", "ARIMAX", "RF_F0", "RF_F1", "RF_F2", "RF_F3", "XGB_F0", "XGB_F1", "XGB_F2", "XGB_F3", "XGBQ75_F3"]
INT = ["Croston", "SBA", "TSB", "ZIP", "Hurdle"]
def common(df, models):
    cnt = df[df.model.isin(models)].groupby(["series", "week_index"]).model.nunique()
    ok = cnt[cnt == len(models)].index
    return df.set_index(["series", "week_index"]).loc[ok].reset_index()
fa = common(f[f.model.isin(ALL)], ALL)
fi = common(f[f.series.isin(inter) & f.model.isin(ALL + INT)], ALL + INT)
print("evaluated forecasts per model - all series:", len(fa) // len(ALL), "| intermittent set:", len(fi) // len(ALL + INT))

def summarise(df, by=("model",)):
    g = df.groupby(list(by) + ["series"]).agg(MASE=("ase", "mean"), RMSSE=("sse", lambda x: np.sqrt(x.mean())),
                                              MAE=("err", lambda x: x.abs().mean()), RMSE=("err", lambda x: np.sqrt((x ** 2).mean())),
                                              Bias=("err", "mean"), Cost=("cost", "mean"), UnderRate=("under", "mean"),
                                              MeanLevel=("actual", "mean")).reset_index()
    g["MAEpct"] = 100 * g.MAE / g.MeanLevel.replace(0, np.nan)
    out = g.groupby(list(by)).agg(MASE=("MASE", "mean"), RMSSE=("RMSSE", "mean"), MAEpct=("MAEpct", "mean"), Bias_units=("Bias", "mean"),
                                  Cost=("Cost", "mean"), UnderRate=("UnderRate", "mean"), n_series=("series", "nunique")).reset_index()
    return out

overall = summarise(fa).sort_values("MASE"); overall.to_csv(os.path.join(TAB, "overall_all_series.csv"), index=False)
inter_tab = summarise(fi).sort_values("MASE"); inter_tab.to_csv(os.path.join(TAB, "intermittent_series.csv"), index=False)
by_class = summarise(fa, ("class", "model")); by_class.to_csv(os.path.join(TAB, "by_demand_class.csv"), index=False)
by_prod = summarise(fa[fa.model.isin(["Naive", "ARIMA", "ARIMAX", "RF_F3", "XGB_F3"])], ("product", "model"))
by_prod.to_csv(os.path.join(TAB, "by_product.csv"), index=False)
by_season = summarise(fa[fa.model.isin(["Naive", "SNaive52", "ARIMA", "ARIMAX", "RF_F0", "RF_F3", "XGB_F0", "XGB_F3"])], ("season", "model"))
by_season.to_csv(os.path.join(TAB, "by_season.csv"), index=False)
by_pharm = summarise(fa[fa.model.isin(["Naive", "ARIMAX", "RF_F3", "XGB_F3"])], ("pharmacy", "model"))
by_pharm.to_csv(os.path.join(TAB, "by_pharmacy.csv"), index=False)
print(overall.round(3).to_string(index=False))

def origin_loss(df, model):
    return df[df.model == model].groupby("week_index").ase.mean()
def dm(df, a, b):
    la, lb = origin_loss(df, a), origin_loss(df, b)
    d = (lb - la).dropna(); n = len(d)
    stat = d.mean() / np.sqrt(d.var(ddof=1) / n) * np.sqrt((n - 1) / n)
    return dict(model_A=a, model_B=b, mean_gain_A_over_B=d.mean(), DM=stat, p_value=2 * (1 - stats.t.cdf(abs(stat), n - 1)), n_origins=n)
pairs = []
for a in ["RF_F3", "XGB_F3", "RF_F0", "XGB_F0", "ARIMAX"]:
    for b in ["Naive", "SMA4", "SNaive52", "ETS", "ARIMA"]:
        if a != b: pairs.append((fa, a, b, "ML or ARIMAX vs baseline"))
for fam in ("RF", "XGB"):
    for fs in ("F1", "F2", "F3"):
        pairs.append((fa, f"{fam}_{fs}", f"{fam}_F0", "ablation vs own-history only"))
    pairs.append((fa, f"{fam}_F3", f"{fam}_F2", "ablation: weather on top of EWARS"))
    pairs.append((fa, f"{fam}_F3", f"{fam}_F1", "ablation: EWARS on top of weather"))
pairs += [(fa, "XGB_F3", "ARIMAX", "ML vs statistical model with covariates"), (fa, "RF_F3", "ARIMAX", "ML vs statistical model with covariates")]
for a in INT:
    for b in ["RF_F3", "XGB_F3", "Naive", "SMA4"]:
        pairs.append((fi, a, b, "H2: intermittent models"))
dmt = pd.DataFrame([dict(dm(df, a, b), family=fam) for df, a, b, fam in pairs])
order = dmt.p_value.argsort().values; mm = len(dmt); holm = np.empty(mm); run = 0
for rank, i in enumerate(order):
    run = max(run, (mm - rank) * dmt.p_value.iloc[i]); holm[i] = min(run, 1.0)
dmt["p_holm"] = holm
dmt.to_csv(os.path.join(TAB, "dm_tests.csv"), index=False)

ab = overall[overall.model.str.match(r"^(RF|XGB)_F[0-3]$")].copy()
ab["family"] = ab.model.str.split("_").str[0]; ab["features"] = ab.model.str.split("_").str[1]
base = ab[ab.features == "F0"].set_index("family").MASE
ab["gain_vs_F0_pct"] = [100 * (base[fm] - v) / base[fm] for fm, v in zip(ab.family, ab.MASE)]
ab.sort_values(["family", "features"]).to_csv(os.path.join(TAB, "ablation.csv"), index=False)

og = fa.groupby(["model", "week_index"]).ase.mean().reset_index()
ci = og.groupby("model").ase.agg(["mean", "std", "count"]); ci["se"] = ci["std"] / np.sqrt(ci["count"])
o = overall.set_index("model").loc[:, "MASE"].sort_values()
fig, ax = plt.subplots(figsize=(8, 6.2))
ax.barh(o.index, o.values, xerr=1.96 * ci.loc[o.index, "se"], color=[PAL[x] for x in o.index], capsize=3)
ax.axvline(o["Naive"], ls="--", c="k", lw=.8); ax.invert_yaxis(); ax.set_xlabel("MASE (lower is better)")
ax.set_title("One-step-ahead accuracy, 48 series x 51 forecast origins")
savefig("fig_model_comparison.png")

fig, ax = plt.subplots(figsize=(7.5, 4.5))
x = np.arange(4); w = 0.38
for i, fam in enumerate(["RF", "XGB"]):
    vals = [ab[(ab.family == fam) & (ab.features == fs)].MASE.values[0] for fs in ["F0", "F1", "F2", "F3"]]
    ax.bar(x + (i - .5) * w, vals, w, label=fam, color=["#e17c05", "#3a9d3a"][i])
    for xi, v in zip(x + (i - .5) * w, vals): ax.text(xi, v + .005, f"{v:.3f}", ha="center", fontsize=8)
ax.set_xticks(x); ax.set_xticklabels(["F0 own history", "F1 + weather", "F2 + EWARS", "F3 + both"])
ax.set_ylabel("MASE"); ax.set_ylim(min(ab.MASE) * 0.9, max(ab.MASE) * 1.05); ax.legend(); ax.set_title("Feature-set ablation (RQ1)")
savefig("fig_ablation.png")

fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
ex_series = [x for x in ["Pharmacy_A|ORS", "Pharmacy_A|Paracetamol"] if x in set(f.series)] or sorted(f.series.unique())[:2]
for ax, s in zip(axes, ex_series):
    d = f[f.series == s]
    act = d.drop_duplicates("week_index").set_index("week_index").actual
    ax.plot(act.index, act.values, "k-", lw=2, label="Actual")
    for mdl in ["Naive", "ARIMAX", "XGB_F3"]:
        dd = d[d.model == mdl].set_index("week_index").forecast
        ax.plot(dd.index, dd.values, lw=1.4, color=PAL[mdl], label=mdl, alpha=.9)
    ax.set_title(s.replace("|", " - ")); ax.set_ylabel("units / week")
axes[0].legend(ncol=4); axes[1].set_xlabel("week index (52 = first forecast week of 2025)")
savefig("fig_forecast_examples.png")

sel = ["Naive", "ARIMAX", "RF_F3", "XGB_F3"]
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
bs = by_season[by_season.model.isin(sel)]
sns.barplot(data=bs, x="season", y="MASE", hue="model", hue_order=sel, palette=[PAL[x] for x in sel], ax=axes[0])
axes[0].set_title("By season"); axes[0].set_xlabel(""); axes[0].tick_params(axis="x", labelsize=8)
bc = by_class[by_class.model.isin(sel)]
sns.barplot(data=bc, x="class", y="MASE", hue="model", hue_order=sel, palette=[PAL[x] for x in sel], ax=axes[1])
axes[1].set_title("By demand class (Syntetos-Boylan)"); axes[1].set_xlabel("")
savefig("fig_by_season_class.png")

it = inter_tab.set_index("model").MASE.sort_values()
fig, ax = plt.subplots(figsize=(8, 6.2))
ax.barh(it.index, it.values, color=[PAL[x] for x in it.index]); ax.invert_yaxis()
ax.set_xlabel("MASE (lower is better)"); ax.set_title(f"Intermittent series only (n = {len(inter)})")
savefig("fig_intermittent.png")

fi_df = pd.read_csv(os.path.join(args.results, "feature_importance.csv"))
imp = fi_df[fi_df.model == "XGB"].groupby("feature").importance.mean().sort_values(ascending=False)
prod_cols = [c for c in imp.index if c.startswith("generic_name_") or c.startswith("pharmacy_id_")]
imp_f = imp.drop(prod_cols); imp_f.to_csv(os.path.join(TAB, "feature_importance_xgb.csv"))
fig, ax = plt.subplots(figsize=(7.5, 5.2))
top = imp.head(15)[::-1]
ax.barh(top.index, top.values, color=["#3a9d3a" if i.startswith("ewars") else "#4e79a7" if i.startswith(("temp", "rain", "humid")) else "#9e9e9e" for i in top.index])
ax.set_xlabel("mean XGBoost gain importance"); ax.set_title("Top 15 features (green EWARS, blue weather, grey other)")
savefig("fig_feature_importance.png")
share = imp.groupby(["ewars" if i.startswith("ewars") else "weather" if i.startswith(("temp", "rain", "humid")) else
                     "product/pharmacy id" if i in prod_cols else "own history/calendar" for i in imp.index]).sum()
share.to_csv(os.path.join(TAB, "importance_share_by_group.csv"))

tr = overall.set_index("model")
fig, ax = plt.subplots(figsize=(7, 5))
for mdl in tr.index:
    ax.scatter(tr.loc[mdl, "UnderRate"] * 100, tr.loc[mdl, "Cost"], s=70, color=PAL[mdl])
    ax.annotate(mdl, (tr.loc[mdl, "UnderRate"] * 100, tr.loc[mdl, "Cost"]), fontsize=7, xytext=(3, 3), textcoords="offset points")
ax.set_xlabel("share of weeks under-forecast (%)"); ax.set_ylabel("asymmetric cost (stockout = 3 x overstock)")
ax.set_title("Stockout-risk trade-off")
savefig("fig_cost_tradeoff.png")

fig, ax = plt.subplots(figsize=(9, 4))
for mdl in ["Naive", "ARIMAX", "XGB_F3"]:
    r = og[og.model == mdl].set_index("week_index").ase.rolling(8, min_periods=4).mean()
    ax.plot(r.index, r.values, label=mdl, color=PAL[mdl])
ax.set_xlabel("forecast week index"); ax.set_ylabel("rolling 8-week MASE"); ax.legend(); ax.set_title("Accuracy over the test period")
savefig("fig_rolling_mase.png")

last = f.week_index.max()
rs = f[(f.model == "XGBQ75_F3") & (f.week_index == last)][["series", "epi_year", "epi_week", "forecast", "actual"]].copy()
tm = []
for s in rs.series:
    obs = U[s].loc[:last - 1].dropna().iloc[-4:].mean(); tm.append(obs)
rs["trailing4_mean"] = tm
rs["recommended_order_units"] = np.ceil(rs.forecast).astype(int)
ratio = rs.forecast / rs.trailing4_mean.replace(0, np.nan)
rs["signal"] = np.where(ratio > 1.2, "INCREASE stock", np.where(ratio < 0.8, "REDUCE order", "HOLD"))
rs["pharmacy"] = rs.series.str.split("|").str[0]; rs["product"] = rs.series.str.split("|").str[1]
rs[["pharmacy", "product", "epi_year", "epi_week", "forecast", "trailing4_mean", "recommended_order_units", "signal", "actual"]].round(2) \
    .to_csv(os.path.join(TAB, "reorder_signals_prototype.csv"), index=False)
print(rs.signal.value_counts())

summary = dict(n_forecasts_all=int(len(fa) // len(ALL)), n_forecasts_intermittent=int(len(fi) // len(ALL + INT)),
               best_model=overall.iloc[0].model, best_MASE=float(overall.iloc[0].MASE), naive_MASE=float(tr.loc["Naive", "MASE"]))
json.dump(summary, open(os.path.join(TAB, "summary.json"), "w"), indent=2)
print(json.dumps(summary, indent=2)); print("figures:", sorted(os.listdir(FIG)))
