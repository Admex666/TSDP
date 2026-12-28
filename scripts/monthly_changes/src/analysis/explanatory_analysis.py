"""
Magyarázó elemzés és esettanulmány-diagnosztika (II. fejezet).
- Korrelációs elemzés
- VIF multikollinearitás-szűrés
- Csapat-fixhatású OLS klaszterezett standard hibákkal és standardizált béta együtthatókkal
- 4 esettanulmány automatikus kiválasztása és 6 dimenziós diagnózisa
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor


def compute_vif(df: pd.DataFrame, predictors: list[str]) -> pd.DataFrame:
    """Kiszámítja a Variance Inflation Factor (VIF) értékeket a multikollinearitás ellenőrzésére."""
    sub = df[predictors].dropna()
    X = sm.add_constant(sub.astype(float))
    rows = []
    for i, col in enumerate(X.columns):
        if col == "const":
            continue
        vif_val = float(variance_inflation_factor(X.values, i))
        rows.append({"Változó": col, "VIF": round(vif_val, 2)})
    return pd.DataFrame(rows).sort_values("VIF", ascending=False).reset_index(drop=True)


def run_fe_clustered_ols(
    df: pd.DataFrame,
    target: str,
    predictors: list[str],
    entity_col: str = "Team",
) -> tuple[pd.DataFrame, dict[str, float]]:
    """
    Csapat-fixhatású OLS regresszió standardizált (beta) együtthatókkal,
    csapatra klaszterezett robusztus standard hibákkal.
    """
    cols = [target, entity_col] + predictors
    sub = df[cols].dropna().copy()

    # Folytonos változók standardizálása (z-score) a béta együtthatókhoz; bináris IsHome marad 0/1
    for col in [target] + predictors:
        if sub[col].nunique() > 2:
            std = sub[col].std(ddof=0)
            sub[col] = (sub[col] - sub[col].mean()) / (std if std > 0 else 1.0)
        else:
            sub[col] = sub[col].astype(float)

    # Csapat-fixhatás dummyk
    dummies = pd.get_dummies(sub[entity_col], prefix="FE", drop_first=True, dtype=float)
    X = pd.concat([sub[predictors], dummies], axis=1)
    X = sm.add_constant(X)
    y = sub[target].astype(float)

    model = sm.OLS(y, X).fit(cov_type="cluster", cov_kwds={"groups": sub[entity_col]})

    rows = []
    for p in predictors:
        rows.append({
            "Magyarázó tényező": p,
            "Hatás erőssége (Std. együttható)": round(float(model.params[p]), 3),
            "Bizonytalanság (SE)": round(float(model.bse[p]), 3),
            "t-érték": round(float(model.tvalues[p]), 2),
            "p-érték": round(float(model.pvalues[p]), 4),
            "Statisztikailag biztos (p<0.05)": bool(model.pvalues[p] < 0.05),
        })

    stats = {
        "n_obs": int(model.nobs),
        "r2": round(float(model.rsquared), 3),
        "r2_adj": round(float(model.rsquared_adj), 3),
    }
    return pd.DataFrame(rows).sort_values("Hatás erőssége (Std. együttható)", key=lambda s: s.abs(), ascending=False).reset_index(drop=True), stats


def select_and_diagnose_case_studies(
    df: pd.DataFrame,
    monthly_df: pd.DataFrame,
    vol_summary: pd.DataFrame,
) -> dict[str, dict]:
    """
    Kiválasztja a 4 esettanulmányt a handover.md 2.5 alapján és elkészíti
    a 6 dimenziós (ellenfélerősség, támadás, védekezés, hatékonyság, taktika, terhelés) diagnózisukat.
    """
    valid_m = monthly_df.copy()
    valid_m["PrevMatches"] = valid_m.groupby("Team")["Matches"].shift(1)
    valid_swings = valid_m[(valid_m["Matches"] >= 3) & (valid_m["PrevMatches"] >= 3)].dropna(subset=["Delta_PPM"])

    pos_row = valid_swings.sort_values("Delta_PPM", ascending=False).iloc[0]
    neg_row = valid_swings.sort_values("Delta_PPM", ascending=True).iloc[0]

    # Legnagyobb eredményesség - játékminőség eltérés (abszolút kumulált Points - xPTS)
    team_gap = df.groupby("Team", as_index=False).agg(
        TotalPoints=("Points", "sum"),
        Total_xPTS=("xPTS_Poisson", "sum"),
        Gap=("Points_minus_xPTS", "sum"),
    )
    gap_team = team_gap.iloc[team_gap["Gap"].abs().argmax()]["Team"]

    # Legnagyobb volatilitású csapat
    vol_team = vol_summary.sort_values("Osszesitett_Ingadozas", ascending=False).iloc[0]["Team"]

    def _six_dim_profile(team: str, focus_month: str | None = None) -> pd.DataFrame:
        t_df = df[df["Team"] == team].copy()
        if focus_month is not None:
            m_list = sorted(t_df["YearMonth"].unique())
            idx = m_list.index(focus_month)
            prev_m = m_list[idx - 1] if idx > 0 else focus_month
            before = t_df[t_df["YearMonth"] == prev_m]
            during = t_df[t_df["YearMonth"] == focus_month]
            label_a, label_b = f"Előző hónap ({prev_m})", f"Vizsgált hónap ({focus_month})"
        else:
            mid = t_df["Round"].median()
            before = t_df[t_df["Round"] <= mid]
            during = t_df[t_df["Round"] > mid]
            label_a, label_b = "1. félidő (R1–R9)", "2. félidő (R10–R18)"

        metrics = [
            ("Ellenfélerősség (Opp PPM Diff STD)", "Opp_PPM_Diff_STD"),
            ("Támadás (xG per 90)", "xG_per90"),
            ("Védekezés (xGA per 90)", "xGA_per90"),
            ("Helyzetkihasználás (Goals - xG)", "Goals_minus_xG"),
            ("Kapus/Védelmi eltérés (GA - xGA)", "GA_minus_xGA"),
            ("Taktika: Labdabirtoklás (%)", "Poss%"),
            ("Taktika: PPDA", "PPDA"),
            ("Taktika: Direct Speed", "DirectSpeed"),
            ("Terhelés: Pihenőnapok (átlag)", "RestDays"),
        ]
        rows = []
        for name, col in metrics:
            v1 = float(before[col].mean()) if len(before) > 0 else np.nan
            v2 = float(during[col].mean()) if len(during) > 0 else np.nan
            rows.append({
                "Dimenzió / Mutató": name,
                label_a: round(v1, 2) if not np.isnan(v1) else np.nan,
                label_b: round(v2, 2) if not np.isnan(v2) else np.nan,
                "Változás": round(v2 - v1, 2) if not (np.isnan(v1) or np.isnan(v2)) else np.nan,
            })
        return pd.DataFrame(rows)

    return {
        "positive_swing": {
            "team": pos_row["Team"],
            "month": pos_row["YearMonth"],
            "delta_ppm": round(float(pos_row["Delta_PPM"]), 2),
            "profile": _six_dim_profile(pos_row["Team"], pos_row["YearMonth"]),
        },
        "negative_swing": {
            "team": neg_row["Team"],
            "month": neg_row["YearMonth"],
            "delta_ppm": round(float(neg_row["Delta_PPM"]), 2),
            "profile": _six_dim_profile(neg_row["Team"], neg_row["YearMonth"]),
        },
        "quality_gap": {
            "team": gap_team,
            "gap_pts": round(float(team_gap[team_gap["Team"] == gap_team]["Gap"].iloc[0]), 2),
            "profile": _six_dim_profile(gap_team, None),
        },
        "highest_volatility": {
            "team": vol_team,
            "vol_idx": round(float(vol_summary[vol_summary["Team"] == vol_team]["Osszesitett_Ingadozas"].iloc[0]), 2),
            "profile": _six_dim_profile(vol_team, None),
        },
    }
