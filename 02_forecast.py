# 02 - Forecasts for every model, one week ahead with an expanding window
# Run: python 02_forecast.py --master pipeline_output/weekly_master_dataset.csv --adi pipeline_output/adi_cv2_classification.csv --out results
import argparse, os, json, time, warnings
import numpy as np, pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.stattools import adfuller
from statsmodels.discrete.count_model import ZeroInflatedPoisson
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
import xgboost as xgb
import optuna

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)
ap = argparse.ArgumentParser()
ap.add_argument("--master", default="pipeline_output/weekly_master_dataset.csv")
ap.add_argument("--adi", default="pipeline_output/adi_cv2_classification.csv")
ap.add_argument("--out", default="results")
ap.add_argument("--first-test", type=int, default=52)
ap.add_argument("--refit-every", type=int, default=4)
ap.add_argument("--quick", action="store_true", help="tiny run for debugging")
args, _ = ap.parse_known_args()
os.makedirs(args.out, exist_ok=True)
SEED = 42
np.random.seed(SEED)
t0 = time.time()
def tick(msg): print(f"[{time.time() - t0:6.0f}s] {msg}", flush=True)

m = pd.read_csv(args.master)
m["series"] = m.pharmacy_id + "|" + m.generic_name
m = m.sort_values(["series", "week_index"]).reset_index(drop=True)
adi = pd.read_csv(args.adi); adi["series"] = adi.pharmacy_id + "|" + adi.generic_name
inter = set(adi[adi.demand_class.isin(["intermittent", "lumpy"])].series)
series_all = sorted(m.series.unique())
if args.quick:
    series_all = sorted(set(series_all[:3]) | set(list(inter)[:2]))
    m = m[m.series.isin(series_all)].reset_index(drop=True)
U = m.pivot(index="week_index", columns="series", values="units")[series_all]
T = int(U.index.max()) + 1
tests = list(range(args.first_test, T))
if args.quick: tests = tests[:9]
refit_pts = set(t for t in tests if (t - args.first_test) % args.refit_every == 0)
D = pd.get_dummies(m[["generic_name", "pharmacy_id"]]).astype(float)
inter_series = [s for s in series_all if s in inter]
tick(f"series={len(series_all)} (intermittent {len(inter_series)}), weeks={T}, test origins={len(tests)}")

OWN = ["units_lag1", "units_lag2", "units_lag4", "units_roll4_mean"]
CAL = ["sin_week", "cos_week"]
WX = ["temp_min_mean_lag1", "temp_min_mean_lag2", "rain_total_lag1", "rain_total_lag2", "humidity_mean_lag1"]
EW = ["ewars_AGE_lag1", "ewars_AGE_lag2", "ewars_SARI_lag1", "ewars_SARI_lag2", "ewars_Dengue_lag1", "ewars_Malaria_lag1"]
FS = {"F0": OWN + CAL, "F1": OWN + CAL + WX, "F2": OWN + CAL + EW, "F3": OWN + CAL + WX + EW}
records = []
def add(model, s, t, f):
    y = U.at[t, s]
    records.append((s, t, None if pd.isna(y) else float(y), model, float(max(f, 0.0))))

ew_cols = ["ewars_AGE_lag1", "ewars_SARI_lag1", "ewars_Dengue_lag1", "ewars_Malaria_lag1", "temp_min_mean_lag1", "rain_total_lag1"]
EX = m.drop_duplicates("week_index").set_index("week_index").sort_index()[ew_cols].ffill()
mu, sd = EX.loc[:args.first_test - 1].mean(), EX.loc[:args.first_test - 1].std().replace(0, 1)
EXZ = ((EX - mu) / sd).fillna(0.0)

orders, arima_state = [], {}
for s in series_all:
    y = U[s]
    hist = y.loc[:args.first_test - 1]
    h_int = hist.interpolate(limit_direction="both")
    # simple models, refitted every week
    for t in tests:
        obs = y.loc[:t - 1].dropna()
        add("Naive", s, t, obs.iloc[-1])
        add("SMA4", s, t, obs.iloc[-4:].mean())
        sn = y.get(t - 52, np.nan)
        add("SNaive52", s, t, sn if pd.notna(sn) else obs.iloc[-1])
        try:
            hh = y.loc[:t - 1].interpolate(limit_direction="both")
            fit = ExponentialSmoothing(hh.values, trend="add", damped_trend=True, initialization_method="estimated").fit()
            add("ETS", s, t, fit.forecast(1)[0])
        except Exception:
            add("ETS", s, t, obs.iloc[-4:].mean())
    # ARIMA and ARIMAX, refitted every 4 weeks
    d = 0 if (h_int.nunique() < 2 or adfuller(h_int.values, maxlag=4)[1] < 0.10) else 1
    best, bo = np.inf, (1, d, 0)
    for p in range(3):
        for q in range(3):
            try:
                r = SARIMAX(hist, order=(p, d, q), trend="c" if d == 0 else "n", enforce_stationarity=False,
                            enforce_invertibility=False).fit(disp=False, maxiter=60)
                if r.aic < best: best, bo = r.aic, (p, d, q)
            except Exception:
                pass
    corr = pd.Series({c: abs(np.corrcoef(EXZ.loc[:args.first_test - 1, c], h_int.values)[0, 1]) for c in ew_cols}).fillna(0)
    xsel = list(corr.sort_values(ascending=False).index[:2])
    orders.append(dict(series=s, order=str(bo), exog=";".join(xsel)))
    res_a = res_x = None
    for t in tests:
        if t in refit_pts or res_a is None:
            try:
                res_a = SARIMAX(y.loc[:t - 1], order=bo, trend="c" if bo[1] == 0 else "n", enforce_stationarity=False,
                                enforce_invertibility=False).fit(disp=False, maxiter=60)
                res_x = SARIMAX(y.loc[:t - 1], exog=EXZ.loc[:t - 1, xsel], order=bo, trend="c" if bo[1] == 0 else "n",
                                enforce_stationarity=False, enforce_invertibility=False).fit(disp=False, maxiter=60)
            except Exception:
                res_a = res_x = None
        else:
            try:
                res_a = res_a.append(y.loc[[t - 1]], refit=False)
                res_x = res_x.append(y.loc[[t - 1]], exog=EXZ.loc[[t - 1], xsel], refit=False)
            except Exception:
                res_a = res_x = None
        obs = y.loc[:t - 1].dropna()
        try: add("ARIMA", s, t, float(res_a.forecast(1).iloc[0]))
        except Exception: add("ARIMA", s, t, obs.iloc[-4:].mean())
        try: add("ARIMAX", s, t, float(res_x.forecast(1, exog=EXZ.loc[[t], xsel]).iloc[0]))
        except Exception: add("ARIMAX", s, t, obs.iloc[-4:].mean())
pd.DataFrame(orders).to_csv(os.path.join(args.out, "arima_orders.csv"), index=False)
tick("baselines + ARIMA/ARIMAX done")

def design(rows, fs, sc):
    X = rows[FS[fs]].copy()
    s = rows.series.map(sc).values
    for c in OWN: X[c] = X[c].values / s
    return pd.concat([X, D.loc[rows.index]], axis=1)

# tune XGBoost once on the first year
sc0 = U.loc[:args.first_test - 1].mean().clip(lower=1.0)
trn = m[(m.week_index >= 4) & (m.week_index <= 35) & m.units.notna()]
val = m[(m.week_index >= 36) & (m.week_index <= args.first_test - 1) & m.units.notna()]
Xtr, Xva = design(trn, "F3", sc0), design(val, "F3", sc0)
ytr, yva = trn.units / trn.series.map(sc0), val.units / val.series.map(sc0)
def objective(trial):
    p = dict(n_estimators=trial.suggest_int("n_estimators", 100, 400), max_depth=trial.suggest_int("max_depth", 2, 6),
             learning_rate=trial.suggest_float("learning_rate", 0.02, 0.2, log=True),
             subsample=trial.suggest_float("subsample", 0.6, 1.0), colsample_bytree=trial.suggest_float("colsample_bytree", 0.5, 1.0),
             min_child_weight=trial.suggest_int("min_child_weight", 1, 10), reg_lambda=trial.suggest_float("reg_lambda", 0.1, 10, log=True))
    mdl = xgb.XGBRegressor(**p, random_state=SEED, n_jobs=-1, tree_method="hist").fit(Xtr, ytr)
    return float(np.mean(np.abs(mdl.predict(Xva) - yva)))
study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=SEED))
study.optimize(objective, n_trials=6 if args.quick else 30)
best_params = study.best_params
json.dump(dict(best_params=best_params, inner_val_mae=study.best_value, trials=len(study.trials)),
          open(os.path.join(args.out, "optuna_best_params.json"), "w"), indent=2)
tick(f"optuna done: {best_params}")

imp_rows = []
models_ml = {}
for t in tests:
    te_all = m[m.week_index == t]
    if t in refit_pts:
        sc = U.loc[:t - 1].mean().clip(lower=1.0)
        tr = m[(m.week_index >= 4) & (m.week_index <= t - 1) & m.units.notna()]
        ytr_t = tr.units / tr.series.map(sc)
        models_ml = {}
        for fs in FS:
            Xt = design(tr, fs, sc)
            rf = RandomForestRegressor(n_estimators=300, min_samples_leaf=3, max_features=0.5, random_state=SEED, n_jobs=-1).fit(Xt, ytr_t)
            xg = xgb.XGBRegressor(**best_params, random_state=SEED, n_jobs=-1, tree_method="hist").fit(Xt, ytr_t)
            models_ml[("RF", fs)] = rf; models_ml[("XGB", fs)] = xg
            if fs == "F3":
                q = xgb.XGBRegressor(**best_params, objective="reg:quantileerror", quantile_alpha=0.75, random_state=SEED,
                                     n_jobs=-1, tree_method="hist").fit(Xt, ytr_t)
                models_ml[("XGBQ75", fs)] = q
                for nm, mdl in (("XGB", xg), ("RF", rf)):
                    for c, v in zip(Xt.columns, mdl.feature_importances_):
                        imp_rows.append(dict(origin=t, model=nm, feature=c, importance=float(v)))
        tick(f"ML refit at origin {t}")
    for (name, fs), mdl in models_ml.items():
        pred = mdl.predict(design(te_all, fs, sc)) * te_all.series.map(sc).values
        for s, f in zip(te_all.series, pred):
            add(f"{name}_{fs}", s, t, f)
pd.DataFrame(imp_rows).to_csv(os.path.join(args.out, "feature_importance.csv"), index=False)
tick("ML models done")

def croston(y, alpha=0.1, sba=False):
    y = np.asarray(y, float); y = y[~np.isnan(y)]
    nz = np.where(y > 0)[0]
    if len(nz) == 0: return 0.0
    z, p, q = y[nz[0]], float(nz[0] + 1), 1
    for v in y[nz[0] + 1:]:
        if v > 0: z, p, q = alpha * v + (1 - alpha) * z, alpha * q + (1 - alpha) * p, 1
        else: q += 1
    return z / p * ((1 - alpha / 2) if sba else 1.0)

def tsb(y, ap_=0.1, az=0.1):
    y = np.asarray(y, float); y = y[~np.isnan(y)]
    nz = np.where(y > 0)[0]
    if len(nz) == 0: return 0.0
    pi, z = float((y > 0).mean()), y[y > 0].mean()
    for v in y:
        pi = ap_ * (1.0 if v > 0 else 0.0) + (1 - ap_) * pi
        if v > 0: z = az * v + (1 - az) * z
    return pi * z

zip_cols = FS["F3"]
logit_models, mean_pos = {}, {}
for t in tests:
    if t in refit_pts and inter_series:
        sc = U.loc[:t - 1].mean().clip(lower=1.0)
        tr = m[(m.week_index >= 4) & (m.week_index <= t - 1) & m.units.notna() & m.series.isin(inter_series)]
        Xh = design(tr, "F3", sc)
        yb = (tr.units > 0).astype(int)
        if yb.nunique() == 2:
            logit_models["clf"] = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                                LogisticRegression(C=0.3, max_iter=500)).fit(Xh, yb)
        else:
            logit_models["clf"] = None
    for s in inter_series:
        y = U[s].loc[:t - 1]
        add("Croston", s, t, croston(y)); add("SBA", s, t, croston(y, sba=True)); add("TSB", s, t, tsb(y))
        # ZIP model
        yo = y.dropna().round().astype(int).values
        try:
            if (yo > 0).sum() < 4: raise ValueError
            X = np.column_stack([np.ones(len(yo) - 1), yo[:-1]])
            mdl = ZeroInflatedPoisson(yo[1:], X, exog_infl=np.ones((len(yo) - 1, 1)), inflation="logit").fit(method="bfgs", maxiter=200, disp=0)
            xn = np.array([[1.0, yo[-1]]])
            add("ZIP", s, t, float(np.asarray(mdl.predict(exog=xn, exog_infl=np.ones((1, 1)), which="mean"))[0]))
        except Exception:
            add("ZIP", s, t, float(np.nanmean(y.iloc[-8:])))
        # hurdle model
        row = m[(m.series == s) & (m.week_index == t)]
        pos = y[y > 0]
        msize = float(pos.mean()) if len(pos) else 0.0
        clf = logit_models.get("clf")
        if clf is not None:
            sc_now = U.loc[:t - 1].mean().clip(lower=1.0)
            p_hat = float(clf.predict_proba(design(row, "F3", sc_now))[0, 1])
        else:
            p_hat = float((y.dropna() > 0).mean())
        add("Hurdle", s, t, p_hat * msize)
tick("intermittent models done")

out = pd.DataFrame(records, columns=["series", "week_index", "actual", "model", "forecast"])
wk = m.drop_duplicates("week_index")[["week_index", "epi_year", "epi_week"]]
out = out.merge(wk, on="week_index", how="left")
out.to_csv(os.path.join(args.out, "forecasts_long.csv"), index=False)
tick(f"saved forecasts_long.csv: {len(out):,} rows, models: {sorted(out.model.unique())}")
