"""
Vizualizációs modul:
- Egységes, letisztult akadémiai / FiveThirtyEight stílusú Matplotlib ábrák
- Interaktív Plotly ábrák (havi heatmap, csapatonkénti formatrendek)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go


PALETTE = {
    "primary": "#1B4F72",
    "secondary": "#117864",
    "accent": "#C0392B",
    "gold": "#B7950B",
    "neutral": "#5D6D7E",
    "bg": "#FAFAFA",
    "grid": "#E5E7E9",
}


def apply_thesis_style() -> None:
    """Beállítja az egységes publikációs stílust a Matplotlib ábrákhoz."""
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": PALETTE["bg"],
        "axes.edgecolor": "#CCCCCC",
        "axes.grid": True,
        "grid.color": PALETTE["grid"],
        "grid.linestyle": "--",
        "grid.linewidth": 0.7,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
    })


def plot_interactive_monthly_heatmap(monthly_df: pd.DataFrame) -> go.Figure:
    """Interaktív Plotly Csapat × Hónap heatmap PPM értékekkel és n/max pont hoverrel."""
    pivot_ppm = monthly_df.pivot(index="Team", columns="YearMonth", values="PPM")
    pivot_n = monthly_df.pivot(index="Team", columns="YearMonth", values="Matches")
    pivot_pts = monthly_df.pivot(index="Team", columns="YearMonth", values="TotalPoints")
    pivot_max = monthly_df.pivot(index="Team", columns="YearMonth", values="MaxPoints")
    pivot_xgd = monthly_df.pivot(index="Team", columns="YearMonth", values="xGDiff_per90")

    # Csapatok sorrendje átlagos PPM szerint
    order = monthly_df.groupby("Team")["PPM"].mean().sort_values(ascending=True).index.tolist()
    pivot_ppm = pivot_ppm.loc[order]
    pivot_n = pivot_n.loc[order]
    pivot_pts = pivot_pts.loc[order]
    pivot_max = pivot_max.loc[order]
    pivot_xgd = pivot_xgd.loc[order]

    hover_text = []
    annot_text = []
    for t in pivot_ppm.index:
        row_h, row_a = [], []
        for m in pivot_ppm.columns:
            ppm = pivot_ppm.loc[t, m]
            n = pivot_n.loc[t, m]
            pts = pivot_pts.loc[t, m]
            mx = pivot_max.loc[t, m]
            xgd = pivot_xgd.loc[t, m]
            if pd.isna(ppm):
                row_h.append("")
                row_a.append("")
            else:
                flag = " (kis elemszám!)" if n < 3 else ""
                row_h.append(
                    f"<b>{t}</b> | {m}<br>"
                    f"PPM: <b>{ppm:.2f}</b> ({int(pts)}/{int(mx)} pont, n={int(n)}{flag})<br>"
                    f"xG-diff / 90: {xgd:+.2f}"
                )
                row_a.append(f"{ppm:.2f}<br>(n={int(n)})")
        hover_text.append(row_h)
        annot_text.append(row_a)

    fig = go.Figure(
        data=go.Heatmap(
            z=pivot_ppm.values,
            x=pivot_ppm.columns.tolist(),
            y=pivot_ppm.index.tolist(),
            colorscale="RdYlGn",
            zmin=0,
            zmax=3,
            text=annot_text,
            texttemplate="%{text}",
            hovertext=hover_text,
            hoverinfo="text",
            colorbar=dict(title="PPM"),
        )
    )
    fig.update_layout(
        title="Havi teljesítmény-heatmap (Pont / Meccs és mérkőzésszám n)",
        xaxis_title="Hónap",
        yaxis_title="",
        height=540,
        template="plotly_white",
        margin=dict(l=120, r=40, t=60, b=50),
    )
    return fig


def plot_interactive_team_trajectories(monthly_df: pd.DataFrame) -> go.Figure:
    """Interaktív Plotly vonaldiagram a csapatok havi PPM alakulásáról."""
    fig = px.line(
        monthly_df,
        x="YearMonth",
        y="PPM",
        color="Team",
        markers=True,
        hover_data={"Matches": True, "TotalPoints": True, "MaxPoints": True, "xGDiff_per90": ":.2f"},
        title="Csapatonkénti havi pont/meccs (PPM) pályák (kattintással szűrhető)",
    )
    fig.update_layout(
        yaxis_title="Pont / Meccs (PPM)",
        xaxis_title="Hónap",
        yaxis_range=[-0.1, 3.15],
        height=480,
        template="plotly_white",
    )
    return fig


def plot_performance_vs_volatility(vol_df: pd.DataFrame) -> plt.Figure:
    """4-kvadráns scatterplot: Átlagos teljesítmény (PPM) vs. Volatilitás (Composite Index)."""
    apply_thesis_style()
    fig, ax = plt.subplots(figsize=(9, 5.5))

    x = vol_df["PPM"]
    y = vol_df["Osszesitett_Ingadozas"]
    ax.scatter(x, y, s=110, color=PALETTE["primary"], alpha=0.85, edgecolors="white", linewidth=1.2)

    mx, my = x.mean(), y.mean()
    ax.axvline(mx, color=PALETTE["neutral"], linestyle="--", linewidth=1)
    ax.axhline(my, color=PALETTE["neutral"], linestyle="--", linewidth=1)

    for _, r in vol_df.iterrows():
        ax.annotate(r["Team"], (r["PPM"], r["Osszesitett_Ingadozas"]), xytext=(6, 4), textcoords="offset points", fontsize=9)

    ax.text(x.max(), y.max(), "Erős, de kiszámíthatatlan", ha="right", va="top", fontsize=9, color=PALETTE["accent"], alpha=0.8)
    ax.text(x.max(), y.min(), "Erős és megbízható", ha="right", va="bottom", fontsize=9, color=PALETTE["secondary"], alpha=0.8)
    ax.text(x.min(), y.max(), "Gyenge és kiszámíthatatlan", ha="left", va="top", fontsize=9, color=PALETTE["accent"], alpha=0.8)
    ax.text(x.min(), y.min(), "Gyenge, de stabil", ha="left", va="bottom", fontsize=9, color=PALETTE["neutral"], alpha=0.8)

    ax.set_title("Átlagos teljesítmény és ingadozás szétválasztása")
    ax.set_xlabel("Szezonális átlag: Pont / Meccs (PPM)")
    ax.set_ylabel("Összesített Ingadozási Mutató (0 = átlagos)")
    plt.tight_layout()
    return fig


def plot_points_vs_xpts(vol_df: pd.DataFrame) -> plt.Figure:
    """Összehasonlító ábra: Tényleges PPM vs. xPTS_Poisson per meccs."""
    apply_thesis_style()
    df_s = vol_df.sort_values("PPM", ascending=True)
    fig, ax = plt.subplots(figsize=(9, 5.2))

    y_pos = np.arange(len(df_s))
    ax.hlines(y=y_pos, xmin=df_s["xPTS_per_Match"], xmax=df_s["PPM"], color="#BDC3C7", linewidth=2.5, zorder=1)
    ax.scatter(df_s["xPTS_per_Match"], y_pos, color=PALETTE["neutral"], s=90, label="Várható pont (xPTS_Poisson)", zorder=2)
    ax.scatter(df_s["PPM"], y_pos, color=PALETTE["primary"], s=90, label="Tényleges pont (PPM)", zorder=3)

    ax.set_yticks(y_pos)
    ax.set_yticklabels(df_s["Team"])
    ax.set_xlabel("Pont / Meccs")
    ax.set_title("Eredményesség vs. Játékminőség: Tényleges PPM és xPTS_Poisson eltérése")
    ax.legend(loc="lower right")
    plt.tight_layout()
    return fig


def plot_regression_betas(reg_df: pd.DataFrame) -> plt.Figure:
    """Standardizált regressziós béta együtthatók ábrázolása 95%-os konfidencia-intervallummal."""
    apply_thesis_style()
    df_s = reg_df.sort_values("Hatás erőssége (Std. együttható)", ascending=True)
    fig, ax = plt.subplots(figsize=(8.5, 4.8))

    colors = [PALETTE["secondary"] if b > 0 else PALETTE["accent"] for b in df_s["Hatás erőssége (Std. együttható)"]]
    y_pos = np.arange(len(df_s))
    ci = 1.96 * df_s["Bizonytalanság (SE)"]

    ax.barh(y_pos, df_s["Hatás erőssége (Std. együttható)"], xerr=ci, color=colors, alpha=0.85, capsize=4, height=0.6)
    ax.axvline(0, color="black", linewidth=1)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(df_s["Magyarázó tényező"])
    ax.set_xlabel("Hatás erőssége (standardizált együttható ±95% hibahatár)")
    ax.set_title("Mi magyarázza a meccsenkénti pontszámot? (Többtényezős modell)")
    plt.tight_layout()
    return fig


def plot_team_trend_changepoint(df: pd.DataFrame, team: str, cp_round: int | None) -> plt.Figure:
    """Csapatszintű mérkőzésszintű trend (xG-diff, Rolling 5, EWMA 5) és töréspont."""
    apply_thesis_style()
    sub = df[df["Team"] == team].sort_values("Round")
    fig, ax = plt.subplots(figsize=(9, 4.2))

    ax.bar(sub["Round"], sub["xGDiff"], color="#D5DBDB", alpha=0.7, label="Meccs xG-diff (per 90)")
    ax.plot(sub["Round"], sub["Roll5_xGDiff"], color=PALETTE["primary"], linewidth=2.2, marker="o", markersize=4, label="Rolling 5 xG-diff")
    ax.plot(sub["Round"], sub["EWMA5_xGDiff"], color=PALETTE["secondary"], linewidth=2.0, linestyle="--", label="EWMA (span=5)")
    ax.axhline(0, color="black", linewidth=0.8)

    if cp_round is not None:
        ax.axvline(cp_round, color=PALETTE["accent"], linestyle=":", linewidth=2.2, label=f"Detektált töréspont (R{cp_round})")

    ax.set_title(f"{team} – Játékminőség-trend (xG-különbség) és fordulópont")
    ax.set_xlabel("Forduló")
    ax.set_ylabel("xG-diff / 90")
    ax.set_xticks(sub["Round"])
    ax.legend(loc="best", fontsize=8.5)
    plt.tight_layout()
    return fig


def plot_vol_vs_forecast_error(vol_df: pd.DataFrame, per_team_bt: pd.DataFrame) -> plt.Figure:
    """Volatilitás és előrejelzési hiba (ARIMA RMSE) kapcsolata."""
    apply_thesis_style()
    ar_err = per_team_bt[per_team_bt["Modell"] == "ARIMA idősoros modell"][["Team", "RMSE", "MAE"]]
    merged = vol_df.merge(ar_err, on="Team")

    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    ax.scatter(merged["xGDiff_Vol"], merged["RMSE"], s=100, color=PALETTE["primary"], alpha=0.85)
    for _, r in merged.iterrows():
        ax.annotate(r["Team"], (r["xGDiff_Vol"], r["RMSE"]), xytext=(5, 4), textcoords="offset points", fontsize=8.5)

    # Trendvonal
    m, b = np.polyfit(merged["xGDiff_Vol"], merged["RMSE"], 1)
    xs = np.linspace(merged["xGDiff_Vol"].min(), merged["xGDiff_Vol"].max(), 50)
    ax.plot(xs, m * xs + b, color=PALETTE["accent"], linestyle="--", linewidth=1.8, label=f"Trendvonal (meredekség={m:.2f})")

    ax.set_title("Ingadozás és előrejelezhetőség: xG-különbség szórása vs. Előrejelzési hiba")
    ax.set_xlabel("Játékminőség ingadozása (xG-különbség szórása)")
    ax.set_ylabel("Előrejelzési hiba nagysága (RMSE)")
    ax.legend()
    plt.tight_layout()
    return fig
