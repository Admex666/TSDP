"""
Idősoros elemzés, töréspont-keresés és előrejelzési backtesting (III. fejezet).
- Change Point Detection: Átlátható, variancia/átlageltolódás alapú bináris szegmentálás (CUSUM / SSE minimalizálás)
- Mérkőzésszintű rolling-origin backtesting (Naiv, Bővülő átlag, Exponenciális simítás, ARIMA)
- Volatilitás és előrejelezhetőség kapcsolata
"""

from __future__ import annotations

import warnings
import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.holtwinters import SimpleExpSmoothing


def detect_single_changepoint(series: np.ndarray, min_seg: int = 4) -> dict[str, float | int | bool]:
    """
    Egyetlen domináns strukturális töréspont keresése az SSE-csökkenés (BIC-szerű küszöb) alapján.
    Átlátható, külső könyvtártól független megoldás rövid (18 pontos) sorozatokra.
    """
    n = len(series)
    if n < 2 * min_seg:
        return {"changepoint_idx": -1, "has_break": False, "r2_gain": 0.0, "mean_before": np.nan, "mean_after": np.nan}

    total_sse = float(np.sum((series - np.mean(series)) ** 2))
    best_sse = total_sse
    best_idx = -1

    for k in range(min_seg, n - min_seg + 1):
        left, right = series[:k], series[k:]
        sse = float(np.sum((left - np.mean(left)) ** 2) + np.sum((right - np.mean(right)) ** 2))
        if sse < best_sse:
            best_sse = sse
            best_idx = k

    r2_gain = (total_sse - best_sse) / total_sse if total_sse > 0 else 0.0
    # Jelentős töréspont, ha legalább 20%-kal csökkenti a varianciát
    has_break = bool(best_idx != -1 and r2_gain >= 0.20)
    return {
        "changepoint_idx": int(best_idx),
        "has_break": has_break,
        "r2_gain": round(float(r2_gain), 3),
        "mean_before": round(float(np.mean(series[:best_idx])), 3) if best_idx > 0 else np.nan,
        "mean_after": round(float(np.mean(series[best_idx:])), 3) if best_idx > 0 else np.nan,
    }


def detect_all_team_changepoints(df: pd.DataFrame, metric: str = "xGDiff") -> pd.DataFrame:
    """Futtatja a töréspont-keresést minden csapat idősorán."""
    rows = []
    for team, grp in df.groupby("Team"):
        grp = grp.sort_values(["Round", "Date"])
        vals = grp[metric].values.astype(float)
        rounds = grp["Round"].values
        res = detect_single_changepoint(vals, min_seg=4)
        cp_round = int(rounds[res["changepoint_idx"]]) if res["changepoint_idx"] > 0 else None
        rows.append({
            "Team": team,
            "Mutató": metric,
            "Fordulópont (Forduló)": cp_round,
            "Jelentős váltás": res["has_break"],
            "Magyarázott eltérés (R²)": res["r2_gain"],
            "Előtte átlag": res["mean_before"],
            "Utána átlag": res["mean_after"],
        })
    return pd.DataFrame(rows).sort_values("Magyarázott eltérés (R²)", ascending=False).reset_index(drop=True)


def rolling_origin_backtest(
    df: pd.DataFrame,
    target: str = "xGDiff",
    min_train: int = 6,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Mérkőzésszintű expanding-window (rolling-origin) backtesting:
    Naiv (utolsó meccs), Bővülő átlag, Exponenciális simítás, ARIMA(1,0,0).
    """
    team_rows = []
    pred_records = []

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for team, grp in df.groupby("Team"):
            grp = grp.sort_values(["Round", "Date"]).reset_index(drop=True)
            y = grp[target].values.astype(float)
            rounds = grp["Round"].values

            errs = {m: [] for m in ["Utolsó meccs (Naiv)", "Addigi átlag", "Súlyozott simítás", "ARIMA idősoros modell"]}

            for t in range(min_train, len(y)):
                train = y[:t]
                actual = y[t]

                # 1. Naiv
                p_naive = train[-1]
                # 2. Bővülő átlag
                p_mean = float(np.mean(train))
                # 3. Exponenciális simítás
                try:
                    ses = SimpleExpSmoothing(train, initialization_method="estimated").fit(optimized=True)
                    p_ses = float(ses.forecast(1)[0])
                except Exception:
                    p_ses = p_mean
                # 4. ARIMA(1,0,0)
                try:
                    ar = ARIMA(train, order=(1, 0, 0)).fit()
                    p_ar = float(ar.forecast(1)[0])
                except Exception:
                    p_ar = p_mean

                preds = {
                    "Utolsó meccs (Naiv)": p_naive,
                    "Addigi átlag": p_mean,
                    "Súlyozott simítás": p_ses,
                    "ARIMA idősoros modell": p_ar,
                }
                for m, p in preds.items():
                    errs[m].append(actual - p)
                pred_records.append({"Team": team, "Round": int(rounds[t]), "Actual": actual, **preds})

            for m, e_list in errs.items():
                e_arr = np.array(e_list)
                team_rows.append({
                    "Team": team,
                    "Modell": m,
                    "MAE": round(float(np.mean(np.abs(e_arr))), 3),
                    "RMSE": round(float(np.sqrt(np.mean(e_arr ** 2))), 3),
                })

    per_team_df = pd.DataFrame(team_rows)
    overall_df = (
        per_team_df.groupby("Modell", as_index=False)
        .agg(Átlag_MAE=("MAE", "mean"), Átlag_RMSE=("RMSE", "mean"))
        .sort_values("Átlag_RMSE")
        .reset_index(drop=True)
    )
    overall_df["Átlag_MAE"] = overall_df["Átlag_MAE"].round(3)
    overall_df["Átlag_RMSE"] = overall_df["Átlag_RMSE"].round(3)
    return overall_df, per_team_df
