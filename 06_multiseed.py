# 06 - Checking the results with five new data sets
# Run: python 06_multiseed.py --data . --seeds 101,202,303,404,505 --out results/multiseed --params results/optuna_best_params.json
import os, json, subprocess, sys, time, warnings
from types import SimpleNamespace
import numpy as np, pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.stattools import adfuller
from sklearn.ensemble import RandomForestRegressor
import xgboost as xgb

warnings.filterwarnings("ignore")
opt = {"data": ".", "seeds": "101,202,303,404,505", "out": "results_multiseed",
       "params": "results/optuna_best_params.json", "first-test": "52", "refit-every": "4"}
for k, v in zip(sys.argv[1::2], sys.argv[2::2]):
    opt[k.lstrip("-")] = v
args = SimpleNamespace(data=opt["data"], seeds=opt["seeds"], out=opt["out"], params=opt["params"],
                       first_test=int(opt["first-test"]), refit_every=int(opt["refit-every"]))
os.makedirs(args.out, exist_ok=True)
HERE = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else "."
t0 = time.time()
def tick(msg): print(f"[{time.time() - t0:6.0f}s] {msg}", flush=True)

# 1. Simulation
ew = pd.read_csv(os.path.join(args.data, "ewars_weekly_2024_2025.csv"))
wx = pd.read_csv(os.path.join(args.data, "weather_kathmandu_2024_2025.csv"), parse_dates=["date"])
start0, K = pd.Timestamp("2024-01-07"), 103
W = pd.DataFrame([dict(k=k, epi_year=2024 if k < 52 else 2025, epi_week=k + 1 if k < 52 else k - 51,
                       wstart=start0 + pd.Timedelta(days=7 * k)) for k in range(K)])
W = W.merge(ew[["Year", "Epi_Week", "AGE", "SARI", "Dengue", "Malaria"]].rename(columns={"Year": "epi_year", "Epi_Week": "epi_week"}),
            on=["epi_year", "epi_week"], how="left")
for c in ["AGE", "SARI", "Dengue", "Malaria"]:
    W[c] = W[c].astype(float).interpolate(limit_direction="both")
wk = [wx[(wx.date >= ws) & (wx.date <= ws + pd.Timedelta(days=6))] for ws in W.wstart]
W["min_t"] = [s.min_temp_c.mean() for s in wk]; W["rain"] = [s.rainfall_mm.sum() for s in wk]
for c in ["AGE", "SARI", "Dengue", "Malaria"]:
    W[c + "_l1"] = W[c].shift(1).fillna(W[c])
MEAN = {c: W[c].mean() for c in ["AGE", "SARI", "Dengue", "Malaria"]}

P = [("ORS", "A07CA", 54, ["ORS Sachet (WHO formula)", "ORS Liquid 200ml"], "AGE", 0.70),
     ("Zinc", "A12CB01", 2.7, ["Zinc 20mg Dispersible Tab"], "AGE", 0.70),
     ("Metronidazole", "J01XD01", 62, ["Metronidazole 400mg", "Flagyl 400"], "AGE", 0.50),
     ("Ciprofloxacin", "J01MA02", 4.4, ["Ciprofloxacin 500", "Ciplox 500"], "AGE", 0.35),
     ("Paracetamol", "N02BE01", 441, ["Paracetamol 500mg", "Napa 500", "Paracip 500", "Calpol 500"], "FEVER", 0),
     ("Amoxicillin", "J01CA04", 35, ["Amoxicillin 500 Cap", "Mox 500"], "SARI", 0.60),
     ("Azithromycin", "J01FA10", 14, ["Azithromycin 500", "Azithral 500"], "SARI", 0.60),
     ("Cetirizine", "R06AE07", 45, ["Cetirizine 10mg", "Cetzine 10"], "SARI", 0.30),
     ("Cough syrup DXM", "R05DA09", 37, ["Cough Syrup (DXM) 100ml"], "SARI", 0.70),
     ("Albendazole", "P02CA03", 1.8, ["Albendazole 400mg", "Zentel 400"], "NONE", 0),
     ("Fluconazole", "J02AC01", 1.4, ["Fluconazole 150mg", "Forcan 150"], "NONE", 0),
     ("Artemether-lumefantrine", "P01BF01", 0.12, ["Artemether-Lumefantrine Tab"], "MAL", 0)]
RESP, GI = {"Amoxicillin", "Azithromycin", "Cetirizine", "Cough syrup DXM"}, {"ORS", "Zinc"}
PH = {"Pharmacy_A": (1.00, 0.05, 0.15), "Pharmacy_B": (0.55, 0.02, 0.15),
      "Pharmacy_C": (1.60, 0.03, 0.25), "Pharmacy_D": (0.35, -0.03, 0.25)}
GAPS = {"Pharmacy_A": [("2024-03-11", "2024-03-13"), ("2024-08-05", "2024-08-12"), ("2025-02-17", "2025-02-20")],
        "Pharmacy_B": [("2024-05-20", "2024-05-21"), ("2025-06-02", "2025-06-10")],
        "Pharmacy_C": [("2024-10-14", "2024-10-16"), ("2025-04-07", "2025-04-11")],
        "Pharmacy_D": [("2024-02-05", "2024-02-06"), ("2024-11-18", "2024-11-27"), ("2025-08-11", "2025-08-13")]}
SHARED_STOCK = {"Cough syrup DXM": [("2025-03-10", "2025-03-16")]}
FESTIVAL = [("2024-10-10", "2024-10-15", 0.60), ("2024-10-31", "2024-11-03", 0.75),
            ("2025-09-30", "2025-10-05", 0.60), ("2025-10-20", "2025-10-23", 0.75)]
STOCK = {("Pharmacy_A", "ORS"): [("2024-07-20", "2024-07-26")], ("Pharmacy_B", "Azithromycin"): [("2025-01-14", "2025-01-20")],
         ("Pharmacy_C", "Paracetamol"): [("2025-01-06", "2025-01-10")], ("Pharmacy_D", "Amoxicillin"): [("2024-09-02", "2024-09-08")]}
DOW = np.array([1.05, 1.10, 1.00, 1.00, 1.05, 0.95, 0.85]); DOW = DOW / DOW.sum() * 7

def in_r(d, rs): return any(pd.Timestamp(a) <= d <= pd.Timestamp(b) for a, b in rs)

def festival_factor(day):
    for a, b, f in FESTIVAL:
        if pd.Timestamp(a) <= day <= pd.Timestamp(b): return f
    return 1.0

def simulate(seed, oracle_out=None):
    rng = np.random.default_rng(seed)
    common = {g: np.exp(rng.normal(0, 0.06, K)) for g, *_ in P}
    rows, oracle = [], []
    for pid, (scale, trend, tsd) in PH.items():
        for g, atc, base, skus, drv, kap in P:
            share = rng.dirichlet(np.ones(len(skus)) * 3)
            tilt = float(np.exp(rng.normal(0, tsd)))
            shock = np.exp(rng.normal(0, 0.10, K)) * common[g]
            for w in W.itertuples():
                m = base * scale * tilt * (1 + trend * w.k / K)
                if drv == "AGE": m *= (w.AGE_l1 / MEAN["AGE"]) ** kap
                elif drv == "SARI": m *= (w.SARI_l1 / MEAN["SARI"]) ** kap
                elif drv == "FEVER": m *= (w.SARI_l1 / MEAN["SARI"]) ** 0.35 * ((1 + w.Dengue_l1) / (1 + MEAN["Dengue"])) ** 0.12
                elif drv == "MAL": m *= 1 + 0.15 * w.Malaria_l1
                if g in RESP: m *= 1 + 0.015 * max(0, 12 - w.min_t)
                if g in GI: m *= 1 + 0.0006 * w.rain
                fest = [festival_factor(w.wstart + pd.Timedelta(days=d)) for d in range(7)]
                oracle.append((pid, g, w.k, m * np.mean(fest)))
                m *= shock[w.k]
                for d in range(7):
                    day = w.wstart + pd.Timedelta(days=d)
                    for si, sku in enumerate(skus):
                        mu = m / 7 * DOW[d] * share[si] * fest[d]
                        n = rng.poisson(mu) if mu < 0.5 else rng.negative_binomial(8.0, 8.0 / (8.0 + mu))
                        status, so = "recorded", 0
                        if in_r(day, GAPS[pid]): status, n = "not_recorded", np.nan
                        elif ((pid, g) in STOCK and in_r(day, STOCK[(pid, g)])) or (g in SHARED_STOCK and in_r(day, SHARED_STOCK[g])): so, n = 1, 0
                        rows.append((day.strftime("%Y-%m-%d"), w.epi_year, w.epi_week, pid, sku, atc, n, so, status))
    if oracle_out:
        o = pd.DataFrame(oracle, columns=["pharmacy_id", "generic_name", "week_index", "expected_units"])
        o[o.pharmacy_id.isin(["Pharmacy_C", "Pharmacy_D"])].to_csv(oracle_out, index=False)
    return pd.DataFrame(rows, columns=["date", "epi_year", "epi_week", "pharmacy_id", "medicine_name", "atc_code",
                                       "units_dispensed", "stockout_flag", "record_status"])

# 2. Forecasting
OWN = ["units_lag1", "units_lag2", "units_lag4", "units_roll4_mean"]
CAL = ["sin_week", "cos_week"]
WXF = ["temp_min_mean_lag1", "temp_min_mean_lag2", "rain_total_lag1", "rain_total_lag2", "humidity_mean_lag1"]
EWF = ["ewars_AGE_lag1", "ewars_AGE_lag2", "ewars_SARI_lag1", "ewars_SARI_lag2", "ewars_Dengue_lag1", "ewars_Malaria_lag1"]
FS = {"F0": OWN + CAL, "F2": OWN + CAL + EWF, "F3": OWN + CAL + WXF + EWF}
try:
    XGBP = json.load(open(args.params))["best_params"]
except Exception:
    XGBP = dict(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, min_child_weight=3, reg_lambda=1.0)

def croston(y, alpha=0.1, sba=False):
    y = np.asarray(y, float); y = y[~np.isnan(y)]
    nz = np.where(y > 0)[0]
    if len(nz) == 0: return 0.0
    z, p, q = y[nz[0]], float(nz[0] + 1), 1
    for v in y[nz[0] + 1:]:
        if v > 0: z, p, q = alpha * v + (1 - alpha) * z, alpha * q + (1 - alpha) * p, 1
        else: q += 1
    return z / p * ((1 - alpha / 2) if sba else 1.0)

def forecast(m, adi):
    m = m.copy(); m["series"] = m.pharmacy_id + "|" + m.generic_name
    m = m.sort_values(["series", "week_index"]).reset_index(drop=True)
    adi = adi.copy(); adi["series"] = adi.pharmacy_id + "|" + adi.generic_name
    inter = sorted(set(adi[adi.demand_class.isin(["intermittent", "lumpy"])].series))
    S = sorted(m.series.unique())
    U = m.pivot(index="week_index", columns="series", values="units")[S]
    T = int(U.index.max()) + 1; ft = args.first_test
    tests = list(range(ft, T)); refit = set(t for t in tests if (t - ft) % args.refit_every == 0)
    D = pd.get_dummies(m[["generic_name", "pharmacy_id"]]).astype(float)
    rec = []
    def add(mod, s, t, f):
        y = U.at[t, s]; rec.append((s, t, np.nan if pd.isna(y) else float(y), mod, float(max(f, 0.0))))
    exc = ["ewars_AGE_lag1", "ewars_SARI_lag1", "ewars_Dengue_lag1", "ewars_Malaria_lag1", "temp_min_mean_lag1", "rain_total_lag1"]
    EX = m.drop_duplicates("week_index").set_index("week_index").sort_index()[exc].ffill()
    EXZ = ((EX - EX.loc[:ft - 1].mean()) / EX.loc[:ft - 1].std().replace(0, 1)).fillna(0.0)
    for s in S:
        y = U[s]; hist = y.loc[:ft - 1]; hi = hist.interpolate(limit_direction="both")
        for t in tests:
            obs = y.loc[:t - 1].dropna()
            add("Naive", s, t, obs.iloc[-1]); add("SMA4", s, t, obs.iloc[-4:].mean())
            try:
                fit = ExponentialSmoothing(y.loc[:t - 1].interpolate(limit_direction="both").values, trend="add",
                                           damped_trend=True, initialization_method="estimated").fit()
                add("ETS", s, t, fit.forecast(1)[0])
            except Exception:
                add("ETS", s, t, obs.iloc[-4:].mean())
        d = 0 if (hi.nunique() < 2 or adfuller(hi.values, maxlag=4)[1] < 0.10) else 1
        best, bo = np.inf, (1, d, 0)
        for p in range(3):
            for q in range(3):
                try:
                    r = SARIMAX(hist, order=(p, d, q), trend="c" if d == 0 else "n", enforce_stationarity=False,
                                enforce_invertibility=False).fit(disp=False, maxiter=60)
                    if r.aic < best: best, bo = r.aic, (p, d, q)
                except Exception:
                    pass
        corr = pd.Series({c: abs(np.corrcoef(EXZ.loc[:ft - 1, c], hi.values)[0, 1]) for c in exc}).fillna(0)
        xs = list(corr.sort_values(ascending=False).index[:2]); res = None
        for t in tests:
            if t in refit or res is None:
                try:
                    res = SARIMAX(y.loc[:t - 1], exog=EXZ.loc[:t - 1, xs], order=bo, trend="c" if bo[1] == 0 else "n",
                                  enforce_stationarity=False, enforce_invertibility=False).fit(disp=False, maxiter=60)
                except Exception:
                    res = None
            else:
                try: res = res.append(y.loc[[t - 1]], exog=EXZ.loc[[t - 1], xs], refit=False)
                except Exception: res = None
            try: add("ARIMAX", s, t, float(res.forecast(1, exog=EXZ.loc[[t], xs]).iloc[0]))
            except Exception: add("ARIMAX", s, t, y.loc[:t - 1].dropna().iloc[-4:].mean())
        if s in inter:
            for t in tests:
                add("SBA", s, t, croston(U[s].loc[:t - 1], sba=True))
    def design(rows, fs, sc):
        X = rows[FS[fs]].copy(); v = rows.series.map(sc).values
        for c in OWN: X[c] = X[c].values / v
        return pd.concat([X, D.loc[rows.index]], axis=1)
    mods = {}
    for t in tests:
        te = m[m.week_index == t]
        if t in refit:
            sc = U.loc[:t - 1].mean().clip(lower=1.0)
            tr = m[(m.week_index >= 4) & (m.week_index <= t - 1) & m.units.notna()]
            yt = tr.units / tr.series.map(sc); mods = {}
            for fs in FS:
                Xt = design(tr, fs, sc)
                mods[("RF", fs)] = RandomForestRegressor(n_estimators=300, min_samples_leaf=3, max_features=0.5,
                                                         random_state=42, n_jobs=-1).fit(Xt, yt)
                mods[("XGB", fs)] = xgb.XGBRegressor(**XGBP, random_state=42, n_jobs=-1, tree_method="hist").fit(Xt, yt)
        for (nm, fs), mdl in mods.items():
            pr = mdl.predict(design(te, fs, sc)) * te.series.map(sc).values
            for s, f in zip(te.series, pr): add(f"{nm}_{fs}", s, t, f)
    f = pd.DataFrame(rec, columns=["series", "week_index", "actual", "model", "forecast"])
    scale = {}
    for s in S:
        y = U[s]
        for t in tests:
            obs = y.loc[:t - 1].dropna().values
            scale[(s, t)] = max(np.abs(np.diff(obs)).mean(), 0.05) if len(obs) > 2 else 1.0
    f = f.dropna(subset=["actual"])
    f["ase"] = (f.actual - f.forecast).abs() / [scale[(s, t)] for s, t in zip(f.series, f.week_index)]
    per = f.groupby(["model", "series"]).ase.mean().reset_index()
    allm = per[~per.model.eq("SBA")].groupby("model").ase.mean()
    intm = per[per.series.isin(inter)].groupby("model").ase.mean()
    return allm, intm, len(inter)

# 3. Running each seed
seeds = [int(x) for x in args.seeds.split(",")]
build = os.path.join(HERE, "01_build_dataset.py")
rows = []
for sd in seeds:
    tmp = os.path.join(args.out, f"seed_{sd}"); os.makedirs(tmp, exist_ok=True)
    if sd == 0:
        pd.read_csv(os.path.join(args.data, "pharmacy_sales_2024_2025.csv")).to_csv(os.path.join(tmp, "pharmacy_sales_2024_2025.csv"), index=False)
    else:
        simulate(sd).to_csv(os.path.join(tmp, "pharmacy_sales_2024_2025.csv"), index=False)
    for fn in ["product_mapping.csv", "ewars_weekly_2024_2025.csv", "weather_kathmandu_2024_2025.csv"]:
        pd.read_csv(os.path.join(args.data, fn)).to_csv(os.path.join(tmp, fn), index=False)
    subprocess.run([sys.executable, build, "--data", tmp, "--out", tmp], check=True, capture_output=True)
    os.remove(os.path.join(tmp, "pharmacy_sales_2024_2025.csv"))
    allm, intm, ni = forecast(pd.read_csv(os.path.join(tmp, "weekly_master_dataset.csv")),
                              pd.read_csv(os.path.join(tmp, "adi_cv2_classification.csv")))
    for k, v in allm.items(): rows.append(dict(seed=sd, set="all 48 series", model=k, MASE=v))
    for k, v in intm.items(): rows.append(dict(seed=sd, set=f"intermittent ({ni})", model=k, MASE=v))
    tick(f"seed {sd} done: best overall = {allm.idxmin()} ({allm.min():.3f}), Naive {allm['Naive']:.3f}")

res = pd.DataFrame(rows); res.to_csv(os.path.join(args.out, "multiseed_mase_by_seed.csv"), index=False)
a = res[res.set == "all 48 series"].pivot(index="model", columns="seed", values="MASE")
a["mean"], a["sd"] = a.mean(axis=1), a.std(axis=1)
a["rank_mean"] = a[seeds].rank().mean(axis=1)
a["times_best"] = (a[seeds].rank() == 1).sum(axis=1)
a = a.sort_values("mean"); a.round(3).to_csv(os.path.join(args.out, "multiseed_summary.csv"))
print("\nMASE across seeds (all series)\n", a.round(3).to_string())
for fam in ["RF", "XGB"]:
    g = 100 * (a.loc[f"{fam}_F0", seeds] - a.loc[[f"{fam}_F2", f"{fam}_F3"], seeds]) / a.loc[f"{fam}_F0", seeds]
    print(f"\n{fam}: % gain over F0 by seed\n", g.round(2).to_string())
i = res[res.set.str.startswith("intermittent")].pivot(index="model", columns="seed", values="MASE")
i["mean"] = i.mean(axis=1); i = i.sort_values("mean"); i.round(3).to_csv(os.path.join(args.out, "multiseed_intermittent.csv"))
print("\nMASE across seeds (intermittent series)\n", i.round(3).to_string())
tick("finished")
