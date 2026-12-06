"""Data loader and Weeks 6-7 OLS / multiple regression / LINE diagnostics module.

Uses the raw Epoch AI CSV as-is (no Korean translation of column names or category
values; MMLU/BBH kept on raw 0~1 scale; Active Parameters used directly without
synthetic merging; 'Random chance' baseline row separated cleanly).

Strictly implements ONLY the statistical methods covered in Weeks 6 & 7:
simple/multiple OLS, 95% mean CI & individual PI (within observed [x_min, x_max]
only), F-test, t-test, R², Adjusted R², RSE, VIF, Ramsey RESET, Durbin-Watson,
Shapiro-Wilk, Breusch-Pagan, and HC3 robust standard errors — matching statsmodels
to 1e-10 precision.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st
from scipy import stats

HERE = Path(__file__).parent
DATA_PATH = HERE / "data" / "benchmarks_with_model_accessibility.csv"

SOURCE_REPO_URL = (
    "https://github.com/epoch-research/open-model-trends/blob/main/"
    "data/benchmarks_with_model_accessibility.csv"
)
SOURCE_HUB_URL = "https://epoch.ai/data"

BENCHMARK_OPTIONS: list[str] = ["MMLU", "BBH"]
ACCESS_OPTIONS: list[str] = ["Open", "Closed"]

BENCHMARK_META: dict[str, dict[str, Any]] = {
    "MMLU": {
        "col": "MMLU",
        "label": "MMLU",
        "random_baseline": 0.25,
    },
    "BBH": {
        "col": "BBH",
        "label": "BBH",
        "random_baseline": 0.25,
    },
}

SCALE_META: dict[str, dict[str, str]] = {
    "log10_flop": {
        "raw_col": "Training compute (FLOP)",
        "num_col": "_compute_flop",
        "title": "Training compute (FLOP)",
        "axis_label": "Training compute (FLOP, log10)",
        "var_label": "log10(Training compute (FLOP))",
    },
    "log10_params": {
        "raw_col": "Active Parameters",
        "num_col": "_active_params",
        "title": "Active Parameters",
        "axis_label": "Active Parameters (개, log10)",
        "var_label": "log10(Active Parameters)",
    },
    "log10_total_params": {
        "raw_col": "Model size (parameters)",
        "num_col": "_total_params",
        "title": "Model size (parameters)",
        "axis_label": "Model size (parameters, log10)",
        "var_label": "log10(Model size (parameters))",
    },
    "log10_dataset": {
        "raw_col": "Dataset size",
        "num_col": "_dataset_size",
        "title": "Dataset size",
        "axis_label": "Dataset size (tokens/data, log10)",
        "var_label": "log10(Dataset size)",
    },
}

EXPLORER_VAR_META: dict[str, dict[str, Any]] = {
    "Date": {
        "col": "year_frac",
        "kind": "date",
        "default_log": False,
        "allow_log": False,
        "unit": "연도",
        "random_baseline": None,
        "role": "시간",
    },
    "Training compute (FLOP)": {
        "col": "_compute_flop",
        "kind": "flop",
        "default_log": True,
        "allow_log": True,
        "unit": "FLOP",
        "random_baseline": None,
        "role": "규모(X)",
    },
    "Active Parameters": {
        "col": "_active_params",
        "kind": "params",
        "default_log": True,
        "allow_log": True,
        "unit": "개",
        "random_baseline": None,
        "role": "규모(X)",
    },
    "Model size (parameters)": {
        "col": "_total_params",
        "kind": "params",
        "default_log": True,
        "allow_log": True,
        "unit": "개",
        "random_baseline": None,
        "role": "규모(X)",
    },
    "Dataset size": {
        "col": "_dataset_size",
        "kind": "dataset",
        "default_log": True,
        "allow_log": True,
        "unit": "토큰",
        "random_baseline": None,
        "role": "규모(X)",
    },
    "MMLU": {
        "col": "_num_mmlu",
        "kind": "score01",
        "default_log": False,
        "allow_log": True,
        "unit": "점수(0~1)",
        "random_baseline": 0.25,
        "role": "주 벤치마크",
    },
    "BBH": {
        "col": "_num_bbh",
        "kind": "score01",
        "default_log": False,
        "allow_log": True,
        "unit": "점수(0~1)",
        "random_baseline": 0.25,
        "role": "주 벤치마크",
    },
    "GPQA": {
        "col": "_num_gpqa",
        "kind": "score01",
        "default_log": False,
        "allow_log": True,
        "unit": "점수(0~1)",
        "random_baseline": 0.25,
        "role": "보조 벤치마크",
    },
    "LMSys Elo": {
        "col": "_num_lmsys_elo",
        "kind": "rating",
        "default_log": False,
        "allow_log": True,
        "unit": "Elo",
        "random_baseline": None,
        "role": "보조 벤치마크",
    },
    "SEAL Coding": {
        "col": "_num_seal_coding",
        "kind": "rating",
        "default_log": False,
        "allow_log": True,
        "unit": "점수",
        "random_baseline": None,
        "role": "소표본 벤치마크",
    },
    "SEAL Instruction Following": {
        "col": "_num_seal_if",
        "kind": "score01",
        "default_log": False,
        "allow_log": True,
        "unit": "점수(0~1)",
        "random_baseline": None,
        "role": "소표본 벤치마크",
    },
    "SEAL Math": {
        "col": "_num_seal_math",
        "kind": "score01",
        "default_log": False,
        "allow_log": True,
        "unit": "점수(0~1)",
        "random_baseline": None,
        "role": "소표본 벤치마크",
    },
    "HELM MMLU": {
        "col": "_num_helm_mmlu",
        "kind": "score01",
        "default_log": False,
        "allow_log": True,
        "unit": "점수(0~1)",
        "random_baseline": 0.25,
        "role": "소표본 벤치마크",
    },
}

EXPLORER_VAR_OPTIONS: list[str] = list(EXPLORER_VAR_META.keys())

_EXPLORER_BENCH_NUM_MAP: dict[str, str] = {
    "MMLU": "_num_mmlu",
    "BBH": "_num_bbh",
    "GPQA": "_num_gpqa",
    "LMSys Elo": "_num_lmsys_elo",
    "SEAL Coding": "_num_seal_coding",
    "SEAL Instruction Following": "_num_seal_if",
    "SEAL Math": "_num_seal_math",
    "HELM MMLU": "_num_helm_mmlu",
}


def _to_numeric(series: pd.Series) -> pd.Series:
    cleaned = (
        series.astype(str)
        .str.replace(",", "", regex=False)
        .str.replace("%", "", regex=False)
        .str.strip()
    )
    return pd.to_numeric(cleaned, errors="coerce")


@st.cache_data
def load_scaling_data() -> tuple[pd.DataFrame, dict[str, float], list[str]]:
    """Load the untouched Epoch AI CSV and separate the 'Random chance' baseline row.

    All 24 original CSV columns remain completely unmodified in the returned DataFrame
    so filtered views and CSV exports preserve raw column names and values verbatim.
    """
    raw = pd.read_csv(DATA_PATH)
    raw_cols = list(raw.columns)
    required = {
        "System",
        "Date",
        "Open/Closed",
        "Training compute (FLOP)",
        "Active Parameters",
        "Dataset size",
        "MMLU",
        "BBH",
    }
    missing = required - set(raw_cols)
    if missing:
        raise ValueError(f"Required columns missing: {sorted(missing)}")

    is_rc = raw["System"].astype(str).str.strip().str.lower() == "random chance"
    baseline_rows = raw.loc[is_rc]
    baselines = {"MMLU": 0.25, "BBH": 0.25}
    if not baseline_rows.empty:
        r0 = baseline_rows.iloc[0]
        m_val = pd.to_numeric(r0.get("MMLU"), errors="coerce")
        b_val = pd.to_numeric(r0.get("BBH"), errors="coerce")
        if pd.notna(m_val):
            baselines["MMLU"] = float(m_val)
        if pd.notna(b_val):
            baselines["BBH"] = float(b_val)

    df = raw.loc[~is_rc].copy()

    # Internal parsed helper columns (all original 24 raw CSV columns stay untouched)
    df["_system"] = df["System"].astype(str).str.strip()
    df["_date"] = pd.to_datetime(df["Date"], errors="coerce")
    df = df.loc[df["_date"].notna()].copy()

    df["_year"] = df["_date"].dt.year.astype(int)
    df["year_frac"] = (
        df["_date"].dt.year + (df["_date"].dt.dayofyear - 1) / 365.25
    ).astype(float)
    df["_date_str"] = df["_date"].dt.strftime("%Y-%m-%d")
    df["_access"] = df["Open/Closed"].astype(str).str.strip()

    # Raw scale columns parsed directly without any synthetic column merging
    df["_compute_flop"] = _to_numeric(df["Training compute (FLOP)"])
    df["_active_params"] = _to_numeric(df["Active Parameters"])
    df["_total_params"] = (
        _to_numeric(df["Model size (parameters)"])
        if "Model size (parameters)" in df.columns
        else pd.Series(np.nan, index=df.index)
    )
    df["_dataset_size"] = _to_numeric(df["Dataset size"])

    df["log10_flop"] = np.where(df["_compute_flop"] > 0, np.log10(df["_compute_flop"]), np.nan)
    df["log10_params"] = np.where(df["_active_params"] > 0, np.log10(df["_active_params"]), np.nan)
    df["log10_total_params"] = np.where(df["_total_params"] > 0, np.log10(df["_total_params"]), np.nan)
    df["log10_dataset"] = np.where(df["_dataset_size"] > 0, np.log10(df["_dataset_size"]), np.nan)

    # Numeric helper columns for all 8 benchmarks (original 24 raw CSV columns remain untouched)
    for raw_bcol, helper_col in _EXPLORER_BENCH_NUM_MAP.items():
        df[helper_col] = (
            _to_numeric(df[raw_bcol])
            if raw_bcol in df.columns
            else pd.Series(np.nan, index=df.index)
        )

    df = df.sort_values(["_date", "_system"], kind="mergesort").reset_index(drop=True)
    return df, baselines, raw_cols


def format_p(p: float | None) -> str:
    """Format p-value per Week 6 p.38, 40 (never print 0.000; use p < 0.001)."""
    if p is None or not math.isfinite(p):
        return "-"
    if p < 0.001:
        return "p < 0.001"
    return f"p = {p:.3f}"


def format_p_short(p: float | None) -> str:
    """Compact p-value for tables (never 0.000; use < 0.001)."""
    if p is None or not math.isfinite(p):
        return "-"
    if p < 0.001:
        return "< 0.001"
    return f"{p:.3f}"


def _ols_core(X: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    """Core OLS + HC3 algebra via column-standardized QR matching statsmodels to 1e-10.

    Standardizing predictor columns internally prevents floating-point ill-conditioning
    when predictors span huge linear scales (e.g., raw Training compute up to 5e25 FLOP),
    while mapping beta and covariance matrices back via exact affine transform M.
    """
    n, p_dim = X.shape
    k = p_dim - 1
    df_resid = n - p_dim

    M = np.eye(p_dim, dtype=float)
    Z = np.ones_like(X, dtype=float)
    x_means = np.zeros(p_dim, dtype=float)
    x_stds = np.ones(p_dim, dtype=float)
    for j in range(1, p_dim):
        mu = float(np.mean(X[:, j]))
        sd = float(np.std(X[:, j]))
        if sd <= 0.0 or not math.isfinite(sd):
            sd = 1.0
        x_means[j] = mu
        x_stds[j] = sd
        Z[:, j] = (X[:, j] - mu) / sd
        M[0, j] = -mu / sd
        M[j, j] = 1.0 / sd

    Q, R = np.linalg.qr(Z)
    r_inv = np.linalg.pinv(R)
    pinv_z = r_inv @ Q.T
    ztz_inv = r_inv @ r_inv.T

    gamma = pinv_z @ y
    fitted = Z @ gamma
    resid = y - fitted
    sse = float(resid @ resid)
    sst = float(np.sum((y - float(np.mean(y))) ** 2))
    mse = sse / max(df_resid, 1)
    rse = math.sqrt(mse)
    r2 = 1.0 - (sse / sst) if sst > 0 else 0.0
    adj_r2 = 1.0 - (1.0 - r2) * (n - 1) / max(df_resid, 1)

    f_std = ((sst - sse) / max(k, 1)) / mse if mse > 0 else float("nan")
    fp_std = (
        float(stats.f.sf(f_std, k, df_resid))
        if math.isfinite(f_std) and df_resid > 0
        else float("nan")
    )

    cov_z_std = mse * ztz_inv
    # HC3 heteroscedasticity-robust covariance matching statsmodels fit(cov_type='HC3')
    h = np.sum(Q ** 2, axis=1)
    denom = np.maximum(1.0 - h, 1e-9)
    scaled_pinv_z = pinv_z * (resid / denom)
    cov_z_hc3 = scaled_pinv_z @ scaled_pinv_z.T

    beta = M @ gamma
    xtx_inv = M @ ztz_inv @ M.T
    cov_std = M @ cov_z_std @ M.T
    se_std = np.sqrt(np.maximum(np.diag(cov_std), 0.0))
    cov_hc3 = M @ cov_z_hc3 @ M.T
    se_hc3 = np.sqrt(np.maximum(np.diag(cov_hc3), 0.0))

    # HC3 Wald F-test (scale-invariant: evaluate in standardized slope coordinates)
    if k > 0 and df_resid > 0:
        g_slope = gamma[1:]
        cov_slope_z_hc3 = cov_z_hc3[1:, 1:]
        f_hc3 = float(g_slope @ np.linalg.pinv(cov_slope_z_hc3) @ g_slope) / k
        fp_hc3 = float(stats.f.sf(f_hc3, k, df_resid)) if math.isfinite(f_hc3) else float("nan")
    else:
        f_hc3 = float("nan")
        fp_hc3 = float("nan")

    return {
        "n": n,
        "k": k,
        "df_resid": df_resid,
        "Z": Z,
        "x_means": x_means,
        "x_stds": x_stds,
        "gamma": gamma,
        "cov_z_std": cov_z_std,
        "cov_z_hc3": cov_z_hc3,
        "xtx_inv": xtx_inv,
        "beta": beta,
        "fitted": fitted,
        "resid": resid,
        "sse": sse,
        "sst": sst,
        "mse": mse,
        "rse": rse,
        "r2": r2,
        "adj_r2": adj_r2,
        "f_std": f_std,
        "fp_std": fp_std,
        "f_hc3": f_hc3,
        "fp_hc3": fp_hc3,
        "cov_std": cov_std,
        "se_std": se_std,
        "cov_hc3": cov_hc3,
        "se_hc3": se_hc3,
    }


def _run_line_diagnostics(
    X: np.ndarray,
    y: np.ndarray,
    core: dict[str, Any],
    df_sorted: pd.DataFrame,
) -> dict[str, Any]:
    """Run Week 7 four LINE diagnostics (RESET, DW, Shapiro-Wilk, BP) + residual/QQ arrays."""
    resid = core["resid"]
    fitted = core["fitted"]
    sse = core["sse"]
    Z = core.get("Z", X)
    n, p_dim = Z.shape
    k = p_dim - 1

    # 1. Linearity: Ramsey RESET (power=2, use_f=True) — Week 7 p.20
    # Standardizing fitted values preserves exact column span(Z, fitted^2) at O(1) condition number
    reset_p = None
    if n >= p_dim + 3 and sse > 0:
        try:
            f_sd = float(np.std(fitted))
            f_norm = (fitted - float(np.mean(fitted))) / f_sd if f_sd > 0 else fitted
            Zr = np.column_stack([Z, f_norm ** 2])
            if np.linalg.matrix_rank(Zr) > np.linalg.matrix_rank(Z):
                br, *_ = np.linalg.lstsq(Zr, y, rcond=None)
                sse_r = float(np.sum((y - Zr @ br) ** 2))
                df2 = n - Zr.shape[1]
                if df2 > 0 and sse_r > 0:
                    f_reset = max(0.0, (sse - sse_r)) / (sse_r / df2)
                    reset_p = float(stats.f.sf(f_reset, 1, df2))
        except Exception:
            reset_p = None

    # 2. Independence: Durbin-Watson (chronological order by Date) — Week 7 p.19
    dw_val = None
    if n >= 3 and sse > 0:
        dw_val = float(np.sum(np.diff(resid) ** 2) / sse)

    # 3. Normality: Shapiro-Wilk + Q-Q theoretical quantiles — Week 7 p.17, 19
    shapiro_p = None
    if 3 <= n <= 5000:
        try:
            shapiro_p = float(stats.shapiro(resid).pvalue)
        except Exception:
            shapiro_p = None

    r_std = float(np.std(resid, ddof=1)) if n > 1 else 1.0
    std_resid = (resid - float(np.mean(resid))) / r_std if r_std > 0 else np.zeros(n)
    order = np.argsort(std_resid)
    qq_obs = std_resid[order]
    (qq_theo, _), _ = stats.probplot(std_resid, dist="norm", fit=True)

    # 4. Equal variance: Breusch-Pagan (LM = n * R² of e² ~ Z ~ chi2(k)) — Week 7 p.19
    bp_p = None
    if n >= p_dim + 2:
        try:
            e2 = resid ** 2
            sst_e2 = float(np.sum((e2 - float(np.mean(e2))) ** 2))
            if sst_e2 > 0:
                bbp, *_ = np.linalg.lstsq(Z, e2, rcond=None)
                sse_e2 = float(np.sum((e2 - Z @ bbp) ** 2))
                r2_bp = max(0.0, 1.0 - sse_e2 / sst_e2)
                bp_p = float(stats.chi2.sf(n * r2_bp, k))
        except Exception:
            bp_p = None

    return {
        "reset_p": reset_p,
        "dw": dw_val,
        "shapiro_p": shapiro_p,
        "bp_p": bp_p,
        "fitted": fitted,
        "resid": resid,
        "std_resid": std_resid,
        "qq_theo": np.asarray(qq_theo, dtype=float),
        "qq_obs": np.asarray(qq_obs, dtype=float),
        "models_ordered": df_sorted["_system"].to_numpy(),
        "models_qq": df_sorted["_system"].to_numpy()[order],
        "dates_ordered": df_sorted["_date_str"].to_numpy(),
    }


def fit_simple_ols(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    use_hc3: bool = False,
    n_grid: int = 80,
) -> dict[str, Any]:
    """Fit simple linear OLS (Weeks 6 & 7) strictly within observed [x_min, x_max]."""
    needed = list(dict.fromkeys([x_col, y_col, "year_frac", "_system", "_date_str"]))
    sub = df[needed].copy()
    sub[x_col] = pd.to_numeric(sub[x_col], errors="coerce")
    sub[y_col] = pd.to_numeric(sub[y_col], errors="coerce")
    sub = sub.dropna(subset=[x_col, y_col]).sort_values(["year_frac", "_system"], kind="mergesort")
    n = len(sub)
    if n < 4:
        return {
            "ok": False,
            "n": n,
            "reason": f"n={n} (< 4)",
        }
    if sub[x_col].nunique() < 2 or sub[y_col].nunique() < 2:
        return {
            "ok": False,
            "n": n,
            "reason": f"n={n} · 분산 0 (단일 값)",
        }

    x = sub[x_col].to_numpy(dtype=float)
    y = sub[y_col].to_numpy(dtype=float)
    X = np.column_stack([np.ones(n), x])
    core = _ols_core(X, y)
    df_res = core["df_resid"]
    t_crit = float(stats.t.ppf(0.975, df_res))
    z_crit = float(stats.norm.ppf(0.975))

    b0 = float(core["beta"][0])
    b1 = float(core["beta"][1])
    se_std = float(core["se_std"][1])
    se_hc3 = float(core["se_hc3"][1])

    t_std = b1 / se_std if se_std > 0 else float("nan")
    p_std = float(2.0 * stats.t.sf(abs(t_std), df_res)) if math.isfinite(t_std) else float("nan")
    ci_std = (b1 - t_crit * se_std, b1 + t_crit * se_std)

    # HC3 matches statsmodels OLS.fit(cov_type='HC3') (asymptotic normal z, use_t=False)
    t_hc3 = b1 / se_hc3 if se_hc3 > 0 else float("nan")
    p_hc3 = float(2.0 * stats.norm.sf(abs(t_hc3))) if math.isfinite(t_hc3) else float("nan")
    ci_hc3 = (b1 - z_crit * se_hc3, b1 + z_crit * se_hc3)

    se_act = se_hc3 if use_hc3 else se_std
    t_act = t_hc3 if use_hc3 else t_std
    p_act = p_hc3 if use_hc3 else p_std
    ci_act = ci_hc3 if use_hc3 else ci_std
    f_act = core["f_hc3"] if use_hc3 else core["f_std"]
    fp_act = core["fp_hc3"] if use_hc3 else core["fp_std"]

    # Strictly inside observed [x_min, x_max] (NO extrapolation — Week 7 p.26)
    # Evaluate predictions & intervals in standardized coordinates to avoid cancellation
    x_min = float(np.min(x))
    x_max = float(np.max(x))
    x_grid = np.linspace(x_min, x_max, n_grid)
    z_grid = (x_grid - core["x_means"][1]) / core["x_stds"][1]
    Zg = np.column_stack([np.ones(n_grid), z_grid])
    y_hat = Zg @ core["gamma"]

    cov_z_act = core["cov_z_hc3"] if use_hc3 else core["cov_z_std"]
    crit_act = z_crit if use_hc3 else t_crit
    var_mean = np.maximum(np.sum((Zg @ cov_z_act) * Zg, axis=1), 0.0)
    se_mean = np.sqrt(var_mean)
    mean_ci_low = y_hat - crit_act * se_mean
    mean_ci_high = y_hat + crit_act * se_mean

    # Individual 95% prediction interval matching statsmodels get_prediction().summary_frame()
    se_obs = np.sqrt(core["mse"] + var_mean)
    obs_ci_low = y_hat - crit_act * se_obs
    obs_ci_high = y_hat + crit_act * se_obs

    pearson_r = float(np.corrcoef(x, y)[0, 1])
    line = _run_line_diagnostics(X, y, core, sub)

    var_name = SCALE_META[x_col]["var_label"] if x_col in SCALE_META else ("Date (year)" if x_col == "year_frac" else x_col)

    return {
        "ok": True,
        "n": n,
        "x_col": x_col,
        "y_col": y_col,
        "var_name": var_name,
        "use_hc3": use_hc3,
        "x_min": x_min,
        "x_max": x_max,
        "b0": b0,
        "b1": b1,
        "se": se_act,
        "t": t_act,
        "p": p_act,
        "ci_low": ci_act[0],
        "ci_high": ci_act[1],
        "se_std": se_std,
        "t_std": t_std,
        "p_std": p_std,
        "ci_std": ci_std,
        "se_hc3": se_hc3,
        "t_hc3": t_hc3,
        "p_hc3": p_hc3,
        "ci_hc3": ci_hc3,
        "r2": core["r2"],
        "adj_r2": core["adj_r2"],
        "rse": core["rse"],
        "pearson_r": pearson_r,
        "f_stat": f_act,
        "f_pval": fp_act,
        "f_std": core["f_std"],
        "fp_std": core["fp_std"],
        "f_hc3": core["f_hc3"],
        "fp_hc3": core["fp_hc3"],
        "x_grid": x_grid,
        "y_hat": y_hat,
        "mean_ci_low": mean_ci_low,
        "mean_ci_high": mean_ci_high,
        "obs_ci_low": obs_ci_low,
        "obs_ci_high": obs_ci_high,
        "line": line,
    }


def fit_multi_ols(
    df: pd.DataFrame,
    x_cols: list[str],
    y_col: str,
    use_hc3: bool = False,
) -> dict[str, Any]:
    """Fit multiple OLS with F-test, Adjusted R², per-term t-test, VIF, and LINE diagnostics (Week 7)."""
    needed = list(dict.fromkeys(x_cols + [y_col, "year_frac", "_system", "_date_str", "_access"]))
    sub = df[needed].copy()
    for c in x_cols + [y_col]:
        sub[c] = pd.to_numeric(sub[c], errors="coerce")
    sub = sub.dropna(subset=x_cols + [y_col]).sort_values(["year_frac", "_system"], kind="mergesort")
    n = len(sub)
    k = len(x_cols)
    if n < k + 4:
        return {
            "ok": False,
            "n": n,
            "reason": f"n={n} (< {k + 4})",
        }
    if sub[y_col].nunique() < 2 or any(sub[c].nunique() < 2 for c in x_cols):
        return {
            "ok": False,
            "n": n,
            "reason": f"n={n} · 분산 0 (상수 열)",
        }

    X = np.column_stack([np.ones(n)] + [sub[c].to_numpy(dtype=float) for c in x_cols])
    if np.linalg.matrix_rank(X) < k + 1:
        return {
            "ok": False,
            "n": n,
            "reason": f"n={n} · 완전 다중공선성 (계수 부족)",
        }
    y = sub[y_col].to_numpy(dtype=float)
    core = _ols_core(X, y)
    df_res = core["df_resid"]
    t_crit = float(stats.t.ppf(0.975, df_res))
    z_crit = float(stats.norm.ppf(0.975))

    # VIF_j = 1 / (1 - R²_j) — exact Week 7 p.11 formula matching statsmodels variance_inflation_factor
    vifs: dict[str, float] = {}
    for col in x_cols:
        others = [c for c in x_cols if c != col]
        Xo = np.column_stack([np.ones(n)] + [sub[c].to_numpy(dtype=float) for c in others])
        yj = sub[col].to_numpy(dtype=float)
        sst_j = float(np.sum((yj - float(np.mean(yj))) ** 2))
        if sst_j > 0:
            bj, *_ = np.linalg.lstsq(Xo, yj, rcond=None)
            sse_j = float(np.sum((yj - Xo @ bj) ** 2))
            r2_j = 1.0 - sse_j / sst_j
            vifs[col] = 1.0 / max(1.0 - r2_j, 1e-12)
        else:
            vifs[col] = float("nan")

    terms: list[dict[str, Any]] = []
    for j, col in enumerate(x_cols, start=1):
        coef = float(core["beta"][j])
        se_std = float(core["se_std"][j])
        se_hc3 = float(core["se_hc3"][j])

        t_std = coef / se_std if se_std > 0 else float("nan")
        p_std = float(2.0 * stats.t.sf(abs(t_std), df_res)) if math.isfinite(t_std) else float("nan")
        ci_std = (coef - t_crit * se_std, coef + t_crit * se_std)

        t_hc3 = coef / se_hc3 if se_hc3 > 0 else float("nan")
        p_hc3 = float(2.0 * stats.norm.sf(abs(t_hc3))) if math.isfinite(t_hc3) else float("nan")
        ci_hc3 = (coef - z_crit * se_hc3, coef + z_crit * se_hc3)

        se_act = se_hc3 if use_hc3 else se_std
        t_act = t_hc3 if use_hc3 else t_std
        p_act = p_hc3 if use_hc3 else p_std
        ci_act = ci_hc3 if use_hc3 else ci_std

        terms.append(
            {
                "col": col,
                "label": SCALE_META.get(col, {}).get("var_label", col),
                "coef": coef,
                "se": se_act,
                "t": t_act,
                "p": p_act,
                "ci_low": ci_act[0],
                "ci_high": ci_act[1],
                "se_std": se_std,
                "t_std": t_std,
                "p_std": p_std,
                "ci_std": ci_std,
                "se_hc3": se_hc3,
                "t_hc3": t_hc3,
                "p_hc3": p_hc3,
                "ci_hc3": ci_hc3,
                "vif": vifs.get(col, float("nan")),
            }
        )

    line = _run_line_diagnostics(X, y, core, sub)
    f_act = core["f_hc3"] if use_hc3 else core["f_std"]
    fp_act = core["fp_hc3"] if use_hc3 else core["fp_std"]

    return {
        "ok": True,
        "n": n,
        "x_cols": x_cols,
        "y_col": y_col,
        "use_hc3": use_hc3,
        "b0": float(core["beta"][0]),
        "r2": core["r2"],
        "adj_r2": core["adj_r2"],
        "rse": core["rse"],
        "f_stat": f_act,
        "f_pval": fp_act,
        "f_std": core["f_std"],
        "fp_std": core["fp_std"],
        "f_hc3": core["f_hc3"],
        "fp_hc3": core["fp_hc3"],
        "terms": terms,
        "vifs": vifs,
        "actual": y,
        "access_ordered": sub["_access"].to_numpy(),
        "line": line,
    }


def format_ols_stat_line(res: dict[str, Any], mode: str) -> str:
    """Single concise numeric stat line (ZERO narrative prose).

    mode:
      - 'time_perf': Date -> MMLU/BBH (raw 0~1 per yr)
      - 'time_log10': Date -> log10(Scale) (decades/yr + multiplier/yr)
      - 'direct_scale': log10(Scale) -> MMLU/BBH (raw 0~1 per 10x)
    """
    if not res.get("ok"):
        return str(res.get("reason", "n < 4"))
    b1 = res["b1"]
    lo, hi = res["ci_low"], res["ci_high"]
    p_txt = format_p(res["p"])
    se_tag = " · HC3" if res.get("use_hc3") else ""
    stat_sym = "z" if res.get("use_hc3") else "t"

    if mode == "time_perf":
        return (
            f"b1={b1:+.3f}/yr · 95% CI {lo:+.3f}~{hi:+.3f} · "
            f"{stat_sym}={res['t']:.2f} · {p_txt} · R²={res['r2']:.3f}{se_tag}"
        )
    if mode == "time_log10":
        mult = 10.0 ** b1
        return (
            f"b1={b1:+.2f}/yr ({mult:.2f}x/yr) · 95% CI {lo:+.2f}~{hi:+.2f} · "
            f"{stat_sym}={res['t']:.2f} · {p_txt} · R²={res['r2']:.3f}{se_tag}"
        )
    # direct_scale
    return (
        f"b1={b1:+.3f}/10x · 95% CI {lo:+.3f}~{hi:+.3f} · "
        f"{stat_sym}={res['t']:.2f} · {p_txt} · R²={res['r2']:.3f} · RSE={res['rse']:.3f}{se_tag}"
    )


def evaluate_line_table(line: dict[str, Any]) -> list[dict[str, str]]:
    """Compact numeric Week 7 LINE 4-test table (ZERO prose interpretations)."""
    rp = line.get("reset_p")
    dw = line.get("dw")
    sp = line.get("shapiro_p")
    bp = line.get("bp_p")

    return [
        {
            "Assumption": "Linearity",
            "Test": "RESET",
            "Statistic / p": format_p_short(rp),
            "Threshold": "p ≥ 0.05",
            "Status": "-" if rp is None else ("Check" if rp < 0.05 else "OK"),
        },
        {
            "Assumption": "Independence",
            "Test": "Durbin-Watson",
            "Statistic / p": f"{dw:.2f}" if dw is not None else "-",
            "Threshold": "1.50 ~ 2.50",
            "Status": "-" if dw is None else ("OK" if 1.5 <= dw <= 2.5 else "Check"),
        },
        {
            "Assumption": "Normality",
            "Test": "Shapiro-Wilk",
            "Statistic / p": format_p_short(sp),
            "Threshold": "p ≥ 0.05",
            "Status": "-" if sp is None else ("Check" if sp < 0.05 else "OK"),
        },
        {
            "Assumption": "Equal Variance",
            "Test": "Breusch-Pagan",
            "Statistic / p": format_p_short(bp),
            "Threshold": "p ≥ 0.05",
            "Status": "-" if bp is None else ("Check" if bp < 0.05 else "OK"),
        },
    ]


def fit_custom_ols(
    df: pd.DataFrame,
    x_key: str,
    y_key: str,
    x_log: bool,
    y_log: bool,
    use_hc3: bool = False,
    n_grid: int = 80,
) -> dict[str, Any]:
    """Fit custom simple OLS for Tab 07 (Free Explorer) across any pair of the 13 variables.

    Reuses Weeks 6-7 `fit_simple_ols` strictly within observed [x_min, x_max] (zero
    extrapolation), guarding X == Y, non-positive values under log10, n < 4, and zero variance.
    """
    if x_key not in EXPLORER_VAR_META or y_key not in EXPLORER_VAR_META:
        return {
            "ok": False,
            "same_var": False,
            "n": 0,
            "x_key": x_key,
            "y_key": y_key,
            "x_log": False,
            "y_log": False,
            "reason": "알 수 없는 변수 선택입니다.",
        }

    x_meta = EXPLORER_VAR_META[x_key]
    y_meta = EXPLORER_VAR_META[y_key]
    x_col = x_meta["col"]
    y_col = y_meta["col"]
    x_is_log = bool(x_log and x_meta["allow_log"])
    y_is_log = bool(y_log and y_meta["allow_log"])

    x_ser = pd.to_numeric(df[x_col], errors="coerce") if x_col in df.columns else pd.Series(np.nan, index=df.index)
    y_ser = pd.to_numeric(df[y_col], errors="coerce") if y_col in df.columns else pd.Series(np.nan, index=df.index)

    x_valid_mask = x_ser.notna() & np.isfinite(x_ser)
    if x_is_log:
        x_valid_mask = x_valid_mask & (x_ser > 0)
    y_valid_mask = y_ser.notna() & np.isfinite(y_ser)
    if y_is_log:
        y_valid_mask = y_valid_mask & (y_ser > 0)

    n_view = len(df)
    n_x_valid = int(x_valid_mask.sum())
    n_y_valid = int(y_valid_mask.sum())

    if x_key == y_key:
        return {
            "ok": False,
            "same_var": True,
            "n": n_x_valid,
            "n_view": n_view,
            "n_x_valid": n_x_valid,
            "n_y_valid": n_y_valid,
            "n_open": int(((df["_access"] == "Open") & x_valid_mask).sum()),
            "n_closed": int(((df["_access"] == "Closed") & x_valid_mask).sum()),
            "x_key": x_key,
            "y_key": y_key,
            "x_log": x_is_log,
            "y_log": y_is_log,
            "reason": "동일한 변수(X = Y)를 선택했습니다. 서로 다른 두 변수를 선택해 주세요.",
        }

    pair_mask = x_valid_mask & y_valid_mask
    sub = df.loc[pair_mask, ["year_frac", "_system", "_date_str", "_access"]].copy()
    sub["_raw_x"] = x_ser.loc[pair_mask].to_numpy(dtype=float)
    sub["_raw_y"] = y_ser.loc[pair_mask].to_numpy(dtype=float)
    sub["_custom_x"] = np.log10(sub["_raw_x"]) if x_is_log else sub["_raw_x"]
    sub["_custom_y"] = np.log10(sub["_raw_y"]) if y_is_log else sub["_raw_y"]

    n_pair = len(sub)
    open_y = sub.loc[sub["_access"] == "Open", "_raw_y"]
    closed_y = sub.loc[sub["_access"] == "Closed", "_raw_y"]

    res = fit_simple_ols(sub, "_custom_x", "_custom_y", use_hc3=use_hc3, n_grid=n_grid)
    res.update(
        {
            "same_var": False,
            "x_key": x_key,
            "y_key": y_key,
            "x_log": x_is_log,
            "y_log": y_is_log,
            "n_view": n_view,
            "n_x_valid": n_x_valid,
            "n_y_valid": n_y_valid,
            "n_open": int(len(open_y)),
            "n_closed": int(len(closed_y)),
            "x_raw_med": float(sub["_raw_x"].median()) if n_pair > 0 else float("nan"),
            "y_raw_med": float(sub["_raw_y"].median()) if n_pair > 0 else float("nan"),
            "open_y_med": float(open_y.median()) if len(open_y) > 0 else float("nan"),
            "closed_y_med": float(closed_y.median()) if len(closed_y) > 0 else float("nan"),
            "var_name": f"log10({x_key})" if x_is_log else x_key,
        }
    )
    return res


def _fmt_custom_slope_num(val: float, y_kind: str, y_log: bool) -> str:
    if not math.isfinite(val):
        return "-"
    if y_log:
        if abs(val) >= 1e4 or (0 < abs(val) < 1e-3):
            return f"{val:+.2e}"
        return f"{val:+.3f}"
    if y_kind == "rating":
        if abs(val) >= 1e4 or (0 < abs(val) < 1e-2):
            return f"{val:+.2e}"
        return f"{val:+.1f}"
    if y_kind == "date":
        if abs(val) >= 1e4 or (0 < abs(val) < 1e-3):
            return f"{val:+.2e}"
        return f"{val:+.2f}"
    if y_kind == "score01":
        if abs(val) >= 1e4 or (0 < abs(val) < 1e-3):
            return f"{val:+.2e}"
        return f"{val:+.3f}"
    return f"{val:+.2e}"


def _fmt_custom_rse_num(val: float, y_kind: str, y_log: bool) -> str:
    if not math.isfinite(val):
        return "-"
    if y_log or y_kind == "score01":
        return f"{val:.3f}"
    if y_kind == "rating":
        return f"{val:.1f}"
    if y_kind == "date":
        return f"{val:.2f}"
    return f"{val:.2e}"


def format_custom_ols_stat_line(res: dict[str, Any]) -> str:
    """Concise scale-aware OLS stat line for Tab 07 (Free Explorer)."""
    if not res.get("ok"):
        return str(res.get("reason", "n < 4"))

    x_meta = EXPLORER_VAR_META[res["x_key"]]
    y_meta = EXPLORER_VAR_META[res["y_key"]]
    x_log = bool(res.get("x_log"))
    y_log = bool(res.get("y_log"))
    b1 = float(res["b1"])
    lo, hi = float(res["ci_low"]), float(res["ci_high"])
    p_txt = format_p(res["p"])
    se_tag = " · HC3" if res.get("use_hc3") else ""
    stat_sym = "z" if res.get("use_hc3") else "t"
    rse_txt = _fmt_custom_rse_num(float(res["rse"]), y_meta["kind"], y_log)

    if x_log and y_log:
        mult_str = f"{10.0 ** b1:.2f}x" if -6.0 <= b1 <= 6.0 else f"10^({b1:+.2f})x"
        return (
            f"b1={b1:+.3f} (X 10배→Y {mult_str}) · 95% CI {lo:+.3f}~{hi:+.3f} · "
            f"{stat_sym}={res['t']:.2f} · {p_txt} · R²={res['r2']:.3f} · RSE={rse_txt}{se_tag}"
        )
    if x_log and not y_log:
        b1_s = _fmt_custom_slope_num(b1, y_meta["kind"], False)
        lo_s = _fmt_custom_slope_num(lo, y_meta["kind"], False)
        hi_s = _fmt_custom_slope_num(hi, y_meta["kind"], False)
        return (
            f"b1={b1_s}/10x · 95% CI {lo_s}~{hi_s} · "
            f"{stat_sym}={res['t']:.2f} · {p_txt} · R²={res['r2']:.3f} · RSE={rse_txt}{se_tag}"
        )
    if (not x_log) and y_log and x_meta["kind"] == "date":
        mult_str = f"{10.0 ** b1:.2f}x/yr" if -6.0 <= b1 <= 6.0 else f"10^({b1:+.2f})x/yr"
        return (
            f"b1={b1:+.2f}/yr ({mult_str}) · 95% CI {lo:+.2f}~{hi:+.2f} · "
            f"{stat_sym}={res['t']:.2f} · {p_txt} · R²={res['r2']:.3f} · RSE={rse_txt}{se_tag}"
        )

    unit_suffix = "/yr" if x_meta["kind"] == "date" else ""
    b1_s = _fmt_custom_slope_num(b1, y_meta["kind"], y_log)
    lo_s = _fmt_custom_slope_num(lo, y_meta["kind"], y_log)
    hi_s = _fmt_custom_slope_num(hi, y_meta["kind"], y_log)
    return (
        f"b1={b1_s}{unit_suffix} · 95% CI {lo_s}~{hi_s} · "
        f"{stat_sym}={res['t']:.2f} · {p_txt} · R²={res['r2']:.3f} · RSE={rse_txt}{se_tag}"
    )
