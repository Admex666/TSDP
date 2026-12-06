import glob
import os
import math
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import log_loss, brier_score_loss, roc_auc_score, accuracy_score
from sklearn.calibration import calibration_curve

DEFAULT_DATA_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "..", "datafiles")
)

VIDEO_AND_VOLUME_FEATURES = [
    "home_season_gpg",
    "away_season_gpg",
    "home_season_o25_rate",
    "away_season_o25_rate",
    "season_round",
    "h2h_o25_rate",
    "h2h_games",
    "home_scored_last5",
    "away_scored_last5",
]

MOVING_AVG_AND_SHOT_FEATURES = [
    "home_gf_ema",
    "away_gf_ema",
    "home_ga_ema",
    "away_ga_ema",
    "home_hst_ma5",
    "away_hst_ma5",
    "home_hst_against_ma5",
    "away_hst_against_ma5",
    "home_days_since",
    "away_days_since",
]

MARKET_CONTEXT_FEATURES = [
    "Implied_H_novig",
    "Implied_D_novig",
    "Implied_O25_novig",
]


def _season_from_filename(path: str) -> str:
    base = os.path.basename(path)
    code = base.split("_")[0]
    if len(code) == 4 and code.isdigit():
        return f"20{code[:2]}/20{code[2:]}"
    return code


def _coalesce_numeric(df: pd.DataFrame, candidates: list[str]) -> pd.Series:
    res = pd.Series(np.nan, index=df.index, dtype=float)
    for col in candidates:
        if col in df.columns:
            res = res.fillna(pd.to_numeric(df[col], errors="coerce"))
    return res


def load_e0_historical_data(data_dir: str = DEFAULT_DATA_DIR) -> pd.DataFrame:
    """Betölti az összes *_E0.csv fájlt egységesített O2.5 + 1X2 oddsokkal és lövésstatokkal."""
    pattern = os.path.join(data_dir, "*_E0.csv")
    files = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(f"Nem találhatók *_E0.csv fájlok itt: {data_dir}")

    frames = []
    for fpath in files:
        df = pd.read_csv(fpath)
        out = pd.DataFrame(index=df.index)
        out["Season"] = _season_from_filename(fpath)
        out["Date"] = df["Date"]
        out["HomeTeam"] = df["HomeTeam"]
        out["AwayTeam"] = df["AwayTeam"]
        out["FTHG"] = pd.to_numeric(df["FTHG"], errors="coerce")
        out["FTAG"] = pd.to_numeric(df["FTAG"], errors="coerce")
        out["HS"] = _coalesce_numeric(df, ["HS"])
        out["AS"] = _coalesce_numeric(df, ["AS"])
        out["HST"] = _coalesce_numeric(df, ["HST"])
        out["AST"] = _coalesce_numeric(df, ["AST"])

        out["O25_Odds"] = _coalesce_numeric(df, ["Avg>2.5", "BbAv>2.5", "B365>2.5", "P>2.5"])
        out["U25_Odds"] = _coalesce_numeric(df, ["Avg<2.5", "BbAv<2.5", "B365<2.5", "P<2.5"])
        out["H_Odds"] = _coalesce_numeric(df, ["AvgH", "BbAvH", "B365H", "PSH"])
        out["D_Odds"] = _coalesce_numeric(df, ["AvgD", "BbAvD", "B365D", "PSD"])
        out["A_Odds"] = _coalesce_numeric(df, ["AvgA", "BbAvA", "B365A", "PSA"])
        frames.append(out)

    full_df = pd.concat(frames, ignore_index=True)
    full_df = full_df.dropna(subset=["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG"]).copy()

    full_df["Date_dt"] = pd.to_datetime(full_df["Date"], dayfirst=True, format="mixed", errors="coerce")
    full_df = full_df.dropna(subset=["Date_dt"]).copy()
    full_df = full_df.sort_values(["Date_dt", "Season", "HomeTeam"], kind="mergesort").reset_index(drop=True)

    full_df["TotalGoals"] = full_df["FTHG"] + full_df["FTAG"]
    full_df["Over15"] = (full_df["TotalGoals"] >= 2).astype(int)
    full_df["Over25"] = (full_df["TotalGoals"] >= 3).astype(int)
    full_df["Implied_O25"] = np.where(full_df["O25_Odds"] > 1.0, 1.0 / full_df["O25_Odds"], np.nan)

    # Vig-mentesített O2.5 és 1X2 piaci valószínűségek
    raw_u25 = np.where(full_df["U25_Odds"] > 1.0, 1.0 / full_df["U25_Odds"], np.nan)
    ou_sum = full_df["Implied_O25"] + raw_u25
    full_df["Implied_O25_novig"] = np.where(ou_sum > 0, full_df["Implied_O25"] / ou_sum, full_df["Implied_O25"])

    raw_h = np.where(full_df["H_Odds"] > 1.0, 1.0 / full_df["H_Odds"], np.nan)
    raw_d = np.where(full_df["D_Odds"] > 1.0, 1.0 / full_df["D_Odds"], np.nan)
    raw_a = np.where(full_df["A_Odds"] > 1.0, 1.0 / full_df["A_Odds"], np.nan)
    hda_sum = raw_h + raw_d + raw_a
    full_df["Implied_H_novig"] = np.where(hda_sum > 0, raw_h / hda_sum, np.nan)
    full_df["Implied_D_novig"] = np.where(hda_sum > 0, raw_d / hda_sum, np.nan)

    return full_df


def compute_prematch_features(df: pd.DataFrame, ema_span: int = 6) -> pd.DataFrame:
    """
    Leakage-mentesen kiszámolja minden mérkőzéshez a meccs előtti állapotot:
    - Szezonbeli meccsszám, lőtt gólátlag, csapat-szintű O2.5 szezonarány
    - H2H (egymás elleni) meccsszám és Over 2.5 arány
    - Utolsó 5 meccs (gólszerzős meccsek száma, MA5 lőtt/kapott gól, MA5 HST/kapott HST)
    - EMA lőtt/kapott gól és pihenőnapok száma
    """
    alpha = 2.0 / (ema_span + 1.0)
    season_goals = {}       # (season, team) -> list of goals scored
    season_o25 = {}         # (season, team) -> list of Over25 (0/1)
    recent_gf = {}          # team -> list of goals scored
    recent_ga = {}          # team -> list of goals conceded
    recent_hst_for = {}     # team -> list of HST
    recent_hst_ag = {}      # team -> list of HST conceded
    ema_gf = {}             # team -> float
    ema_ga = {}             # team -> float
    last_match_date = {}    # team -> Timestamp
    h2h_over25 = {}         # frozenset({home, away}) -> list of 0/1

    records = []
    for row in df.itertuples(index=False):
        s = row.Season
        h = row.HomeTeam
        a = row.AwayTeam
        dt = row.Date_dt

        h_s_list = season_goals.get((s, h), [])
        a_s_list = season_goals.get((s, a), [])
        h_s_o25 = season_o25.get((s, h), [])
        a_s_o25 = season_o25.get((s, a), [])

        h_gf5 = recent_gf.get(h, [])[-5:]
        a_gf5 = recent_gf.get(a, [])[-5:]
        h_ga5 = recent_ga.get(h, [])[-5:]
        a_ga5 = recent_ga.get(a, [])[-5:]
        h_hst5 = [x for x in recent_hst_for.get(h, [])[-5:] if not np.isnan(x)]
        a_hst5 = [x for x in recent_hst_for.get(a, [])[-5:] if not np.isnan(x)]
        h_hsta5 = [x for x in recent_hst_ag.get(h, [])[-5:] if not np.isnan(x)]
        a_hsta5 = [x for x in recent_hst_ag.get(a, [])[-5:] if not np.isnan(x)]

        pair = frozenset((h, a))
        h2h_list = h2h_over25.get(pair, [])

        h_days = (dt - last_match_date[h]).days if h in last_match_date else np.nan
        a_days = (dt - last_match_date[a]).days if a in last_match_date else np.nan

        records.append({
            "home_season_games": len(h_s_list),
            "away_season_games": len(a_s_list),
            "season_round": (len(h_s_list) + len(a_s_list)) / 2.0,
            "home_season_gpg": float(np.mean(h_s_list)) if h_s_list else np.nan,
            "away_season_gpg": float(np.mean(a_s_list)) if a_s_list else np.nan,
            "home_season_o25_rate": float(np.mean(h_s_o25)) if h_s_o25 else np.nan,
            "away_season_o25_rate": float(np.mean(a_s_o25)) if a_s_o25 else np.nan,
            "h2h_games": len(h2h_list),
            "h2h_o25_rate": float(np.mean(h2h_list)) if h2h_list else np.nan,
            "home_last5_n": len(h_gf5),
            "away_last5_n": len(a_gf5),
            "home_scored_last5": int(sum(1 for g in h_gf5 if g > 0)),
            "away_scored_last5": int(sum(1 for g in a_gf5 if g > 0)),
            "home_gf_ma5": float(np.mean(h_gf5)) if h_gf5 else np.nan,
            "away_gf_ma5": float(np.mean(a_gf5)) if a_gf5 else np.nan,
            "home_ga_ma5": float(np.mean(h_ga5)) if h_ga5 else np.nan,
            "away_ga_ma5": float(np.mean(a_ga5)) if a_ga5 else np.nan,
            "home_gf_ema": ema_gf.get(h, np.nan),
            "away_gf_ema": ema_gf.get(a, np.nan),
            "home_ga_ema": ema_ga.get(h, np.nan),
            "away_ga_ema": ema_ga.get(a, np.nan),
            "home_hst_ma5": float(np.mean(h_hst5)) if h_hst5 else np.nan,
            "away_hst_ma5": float(np.mean(a_hst5)) if a_hst5 else np.nan,
            "home_hst_against_ma5": float(np.mean(h_hsta5)) if h_hsta5 else np.nan,
            "away_hst_against_ma5": float(np.mean(a_hsta5)) if a_hsta5 else np.nan,
            "home_days_since": min(h_days, 30) if not np.isnan(h_days) else np.nan,
            "away_days_since": min(a_days, 30) if not np.isnan(a_days) else np.nan,
        })

        # Frissítés a meccs után
        season_goals.setdefault((s, h), []).append(row.FTHG)
        season_goals.setdefault((s, a), []).append(row.FTAG)
        season_o25.setdefault((s, h), []).append(row.Over25)
        season_o25.setdefault((s, a), []).append(row.Over25)

        recent_gf.setdefault(h, []).append(row.FTHG)
        recent_gf.setdefault(a, []).append(row.FTAG)
        recent_ga.setdefault(h, []).append(row.FTAG)
        recent_ga.setdefault(a, []).append(row.FTHG)

        recent_hst_for.setdefault(h, []).append(row.HST)
        recent_hst_for.setdefault(a, []).append(row.AST)
        recent_hst_ag.setdefault(h, []).append(row.AST)
        recent_hst_ag.setdefault(a, []).append(row.HST)

        ema_gf[h] = row.FTHG if h not in ema_gf else alpha * row.FTHG + (1 - alpha) * ema_gf[h]
        ema_gf[a] = row.FTAG if a not in ema_gf else alpha * row.FTAG + (1 - alpha) * ema_gf[a]
        ema_ga[h] = row.FTAG if h not in ema_ga else alpha * row.FTAG + (1 - alpha) * ema_ga[h]
        ema_ga[a] = row.FTHG if a not in ema_ga else alpha * row.FTHG + (1 - alpha) * ema_ga[a]

        last_match_date[h] = dt
        last_match_date[a] = dt
        h2h_over25.setdefault(pair, []).append(row.Over25)

    feat_df = pd.DataFrame(records, index=df.index)
    return pd.concat([df, feat_df], axis=1)


def evaluate_betting_series(
    bets_df: pd.DataFrame,
    possible_matches: int,
    initial_bankroll: float = 100.0,
    stake_units: float = 1.0,
):
    """Közös bankroll-, kockázati- és szezonbontás-számító segédfüggvény."""
    if bets_df.empty:
        metrics = {
            "possible_matches": possible_matches,
            "bet_rate": 0.0,
            "n_bets": 0,
            "wins": 0,
            "win_rate": 0.0,
            "avg_odds": 0.0,
            "avg_implied": 0.0,
            "total_profit": 0.0,
            "roi": 0.0,
            "final_bankroll": initial_bankroll,
            "max_dd_units": 0.0,
            "max_dd_pct": 0.0,
            "max_losing_streak": 0,
            "profit_factor": 0.0,
            "sharpe_per_bet": 0.0,
            "z_score": 0.0,
            "p_value": 1.0,
        }
        return bets_df, metrics, pd.DataFrame()

    bets_df = bets_df.reset_index(drop=True).copy()
    bets_df["Bet_Num"] = np.arange(1, len(bets_df) + 1)
    bets_df["Profit"] = np.where(
        bets_df["Over25"] == 1,
        stake_units * (bets_df["O25_Odds"] - 1.0),
        -stake_units,
    )
    bets_df["Cum_Profit"] = bets_df["Profit"].cumsum()
    bets_df["Bankroll"] = initial_bankroll + bets_df["Cum_Profit"]
    bets_df["Peak_Bankroll"] = np.maximum(initial_bankroll, bets_df["Bankroll"].cummax())
    bets_df["Drawdown_Units"] = bets_df["Bankroll"] - bets_df["Peak_Bankroll"]
    bets_df["Drawdown_Pct"] = bets_df["Drawdown_Units"] / bets_df["Peak_Bankroll"] * 100.0

    max_streak = 0
    cur_streak = 0
    for outcome in bets_df["Over25"]:
        if outcome == 0:
            cur_streak += 1
            max_streak = max(max_streak, cur_streak)
        else:
            cur_streak = 0

    n_bets = len(bets_df)
    wins = int(bets_df["Over25"].sum())
    win_rate = wins / n_bets
    avg_implied = float(bets_df["Implied_O25"].mean())
    total_profit = float(bets_df["Profit"].sum())
    total_staked = n_bets * stake_units
    roi = (total_profit / total_staked) * 100.0

    gross_win = float(bets_df.loc[bets_df["Profit"] > 0, "Profit"].sum())
    gross_loss = float(-bets_df.loc[bets_df["Profit"] < 0, "Profit"].sum())
    profit_factor = (gross_win / gross_loss) if gross_loss > 0 else np.inf

    std_profit = float(bets_df["Profit"].std(ddof=1)) if n_bets > 1 else 0.0
    sharpe_per_bet = float(bets_df["Profit"].mean() / std_profit) if std_profit > 0 else 0.0

    se = math.sqrt(avg_implied * (1.0 - avg_implied) / n_bets) if 0 < avg_implied < 1 else 0.0
    z_score = ((win_rate - avg_implied) / se) if se > 0 else 0.0
    p_value = math.erfc(abs(z_score) / math.sqrt(2.0))

    metrics = {
        "possible_matches": possible_matches,
        "bet_rate": (n_bets / possible_matches * 100.0) if possible_matches > 0 else 0.0,
        "n_bets": n_bets,
        "wins": wins,
        "win_rate": win_rate * 100.0,
        "avg_odds": float(bets_df["O25_Odds"].mean()),
        "avg_implied": avg_implied * 100.0,
        "total_profit": total_profit,
        "roi": roi,
        "final_bankroll": float(bets_df["Bankroll"].iloc[-1]),
        "max_dd_units": float(bets_df["Drawdown_Units"].min()),
        "max_dd_pct": float(bets_df["Drawdown_Pct"].min()),
        "max_losing_streak": max_streak,
        "profit_factor": profit_factor,
        "sharpe_per_bet": sharpe_per_bet,
        "z_score": z_score,
        "p_value": p_value,
    }

    season_df = (
        bets_df.groupby("Season", as_index=False)
        .agg(
            Fogadások=("Over25", "count"),
            Nyertes=("Over25", "sum"),
            Win_Rate=("Over25", lambda x: round(x.mean() * 100, 2)),
            Átlag_Odds=("O25_Odds", lambda x: round(x.mean(), 2)),
            Profit_Unit=("Profit", lambda x: round(x.sum(), 2)),
        )
    )
    season_df["ROI_%"] = (season_df["Profit_Unit"] / (season_df["Fogadások"] * stake_units) * 100).round(2)

    return bets_df, metrics, season_df


def build_sample_summary(df: pd.DataFrame) -> dict:
    return {
        "total_matches": len(df),
        "seasons": df["Season"].nunique(),
        "date_min": df["Date_dt"].min().strftime("%Y-%m-%d") if len(df) else "-",
        "date_max": df["Date_dt"].max().strftime("%Y-%m-%d") if len(df) else "-",
        "avg_total_goals": float(df["TotalGoals"].mean()) if len(df) else 0.0,
        "base_o15_rate": float(df["Over15"].mean() * 100) if len(df) else 0.0,
        "base_o25_rate": float(df["Over25"].mean() * 100) if len(df) else 0.0,
        "avg_o25_odds": float(df["O25_Odds"].mean()) if len(df) else 0.0,
        "avg_implied_o25": float(df["Implied_O25"].mean() * 100) if len(df) else 0.0,
    }


def run_over25_backtest(
    df_feat: pd.DataFrame,
    min_season_games: int = 5,
    min_avg_goals: float = 1.0,
    min_h2h_games: int = 2,
    min_h2h_o25_rate: float = 0.80,
    min_scored_last5: int = 4,
    step4_mode: str = "Nincs odds szűrő (Step 1-3)",
    min_edge: float = 0.02,
    min_odds_cutoff: float = 1.50,
    initial_bankroll: float = 100.0,
    stake_units: float = 1.0,
):
    """Lefuttatja a 4 lépcsős primitív szűrőt és a bankroll backtestet O2.5-re."""
    work = df_feat.dropna(subset=["O25_Odds", "Implied_O25"]).copy()
    s0 = work
    s1 = s0[
        (s0["home_season_games"] >= min_season_games)
        & (s0["away_season_games"] >= min_season_games)
        & (s0["home_season_gpg"] >= min_avg_goals)
        & (s0["away_season_gpg"] >= min_avg_goals)
    ]
    s2 = s1[
        (s1["h2h_games"] >= min_h2h_games)
        & (s1["h2h_o25_rate"] >= min_h2h_o25_rate)
    ]
    s3 = s2[
        (s2["home_last5_n"] == 5)
        & (s2["away_last5_n"] == 5)
        & (s2["home_scored_last5"] >= min_scored_last5)
        & (s2["away_scored_last5"] >= min_scored_last5)
    ].copy()

    if step4_mode == "Walk-forward Edge szűrő (bővülő múltbeli Win Rate)":
        hist_outcomes = []
        selected_indices = []
        for idx, row in s3.iterrows():
            if len(hist_outcomes) >= 20:
                p_est = float(np.mean(hist_outcomes))
                if p_est - row["Implied_O25"] >= min_edge:
                    selected_indices.append(idx)
            hist_outcomes.append(row["Over25"])
        bets_df = s3.loc[selected_indices].copy()
    elif step4_mode == "Fix minimum odds küszöb":
        bets_df = s3[s3["O25_Odds"] >= min_odds_cutoff].copy()
    else:
        bets_df = s3.copy()

    funnel_df = pd.DataFrame([
        {
            "Lépés": "0. Teljes minta (érvényes O2.5 oddsszal)",
            "Meccsek": len(s0),
            "Megmaradt %": 100.0 if len(s0) else 0.0,
            "O2.5 Win Rate %": round(s0["Over25"].mean() * 100, 2) if len(s0) else 0.0,
        },
        {
            "Lépés": f"1. Szezon lőtt gól >= {min_avg_goals:.1f} (min {min_season_games} meccs)",
            "Meccsek": len(s1),
            "Megmaradt %": round(len(s1) / len(s0) * 100, 2) if len(s0) else 0.0,
            "O2.5 Win Rate %": round(s1["Over25"].mean() * 100, 2) if len(s1) else 0.0,
        },
        {
            "Lépés": f"2. H2H O2.5 >= {min_h2h_o25_rate*100:.0f}% (min {min_h2h_games} meccs)",
            "Meccsek": len(s2),
            "Megmaradt %": round(len(s2) / len(s0) * 100, 2) if len(s0) else 0.0,
            "O2.5 Win Rate %": round(s2["Over25"].mean() * 100, 2) if len(s2) else 0.0,
        },
        {
            "Lépés": f"3. Utolsó 5 meccs gólszerzés >= {min_scored_last5}/5",
            "Meccsek": len(s3),
            "Megmaradt %": round(len(s3) / len(s0) * 100, 2) if len(s0) else 0.0,
            "O2.5 Win Rate %": round(s3["Over25"].mean() * 100, 2) if len(s3) else 0.0,
        },
        {
            "Lépés": f"4. Végső fogadások ({step4_mode})",
            "Meccsek": len(bets_df),
            "Megmaradt %": round(len(bets_df) / len(s0) * 100, 2) if len(s0) else 0.0,
            "O2.5 Win Rate %": round(bets_df["Over25"].mean() * 100, 2) if len(bets_df) else 0.0,
        },
    ])

    sample_summary = build_sample_summary(s0)
    bets_df, metrics, season_df = evaluate_betting_series(
        bets_df, len(s0), initial_bankroll=initial_bankroll, stake_units=stake_units
    )
    return sample_summary, funnel_df, bets_df, metrics, season_df


def compute_vif(X_df: pd.DataFrame) -> pd.DataFrame:
    """Kiszámolja a VIF (Variance Inflation Factor) értékeket minden numerikus feature-re."""
    cols = list(X_df.columns)
    X_vals = X_df.values
    vifs = []
    for i, col in enumerate(cols):
        y_i = X_vals[:, i]
        X_other = np.delete(X_vals, i, axis=1)
        if X_other.shape[1] == 0:
            vifs.append(1.0)
            continue
        reg = LinearRegression().fit(X_other, y_i)
        r2 = reg.score(X_other, y_i)
        vif = 1.0 / max(1.0 - r2, 1e-6)
        vifs.append(round(float(vif), 2))
    return pd.DataFrame({"Feature": cols, "VIF": vifs}).sort_values("VIF", ascending=False).reset_index(drop=True)


def _eval_prob_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> dict:
    y_prob_c = np.clip(y_prob, 1e-6, 1.0 - 1e-6)
    return {
        "LogLoss": round(float(log_loss(y_true, y_prob_c)), 4),
        "Brier": round(float(brier_score_loss(y_true, y_prob_c)), 4),
        "ROC_AUC": round(float(roc_auc_score(y_true, y_prob_c)), 4),
        "Accuracy_%": round(float(accuracy_score(y_true, (y_prob_c >= 0.5).astype(int)) * 100), 2),
    }


def run_ml_experiment(
    df_feat: pd.DataFrame,
    feature_cols: list[str],
    train_end_season: str = "2021/2022",
    logreg_c: float = 0.5,
    gb_max_depth: int = 2,
    gb_min_samples_leaf: int = 60,
    bet_model_name: str = "Logisztikus Regresszió",
    min_edge: float = 0.02,
    initial_bankroll: float = 100.0,
    stake_units: float = 1.0,
):
    """
    Időrendi Train / Test bontással tanítja a Logisztikus Regressziót és a HistGradientBoosting-ot,
    összehasonlítja őket a Piaci Benchmarkkal (overfit ellenőrzés), kiszámolja a VIF-et és
    lefuttatja a Test halmazon a fogadási backtestet.
    """
    req_cols = list(dict.fromkeys(feature_cols + ["O25_Odds", "Implied_O25", "Implied_O25_novig", "Over25"]))
    work = df_feat.dropna(subset=req_cols).copy()

    train_df = work[work["Season"] <= train_end_season].copy()
    test_df = work[work["Season"] > train_end_season].copy()

    if train_df.empty or test_df.empty:
        raise ValueError("A választott szezonvágásnál üres a tanító vagy a teszthalmaz.")

    X_train_raw = train_df[feature_cols]
    y_train = train_df["Over25"].values
    X_test_raw = test_df[feature_cols]
    y_test = test_df["Over25"].values

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train_raw)
    X_test = scaler.transform(X_test_raw)

    # 1. Logisztikus Regresszió (L2)
    lr = LogisticRegression(C=logreg_c, max_iter=1000, random_state=42)
    lr.fit(X_train, y_train)
    lr_train_p = lr.predict_proba(X_train)[:, 1]
    lr_test_p = lr.predict_proba(X_test)[:, 1]

    # 2. Sekély Gradient Boosting (regularizált)
    gb = HistGradientBoostingClassifier(
        max_depth=gb_max_depth,
        min_samples_leaf=gb_min_samples_leaf,
        learning_rate=0.05,
        max_iter=120,
        l2_regularization=1.0,
        random_state=42,
    )
    gb.fit(X_train, y_train)
    gb_train_p = gb.predict_proba(X_train)[:, 1]
    gb_test_p = gb.predict_proba(X_test)[:, 1]

    # 3. Piaci Benchmark
    mkt_train_p = train_df["Implied_O25_novig"].values
    mkt_test_p = test_df["Implied_O25_novig"].values

    model_probs_train = {
        "Piaci Benchmark (No-Vig)": mkt_train_p,
        "Logisztikus Regresszió": lr_train_p,
        "Gradient Boosting": gb_train_p,
    }
    model_probs_test = {
        "Piaci Benchmark (No-Vig)": mkt_test_p,
        "Logisztikus Regresszió": lr_test_p,
        "Gradient Boosting": gb_test_p,
    }

    comp_rows = []
    for name in model_probs_train:
        tr_m = _eval_prob_metrics(y_train, model_probs_train[name])
        te_m = _eval_prob_metrics(y_test, model_probs_test[name])
        comp_rows.append({
            "Modell": name,
            "Train LogLoss": tr_m["LogLoss"],
            "Test LogLoss": te_m["LogLoss"],
            "LogLoss Δ (Test-Train)": round(te_m["LogLoss"] - tr_m["LogLoss"], 4),
            "Train Brier": tr_m["Brier"],
            "Test Brier": te_m["Brier"],
            "Train AUC": tr_m["ROC_AUC"],
            "Test AUC": te_m["ROC_AUC"],
            "Train Acc %": tr_m["Accuracy_%"],
            "Test Acc %": te_m["Accuracy_%"],
        })
    comparison_df = pd.DataFrame(comp_rows)

    # VIF és LogReg koefficiensek
    vif_df = compute_vif(X_train_raw)
    coef_df = pd.DataFrame({
        "Feature": feature_cols,
        "LogReg_Súly": np.round(lr.coef_[0], 4),
        "Abs_Súly": np.round(np.abs(lr.coef_[0]), 4),
    })
    feature_diag_df = coef_df.merge(vif_df, on="Feature", how="left").sort_values("Abs_Súly", ascending=False)
    corr_matrix = X_train_raw.corr().round(2)

    # Kalibrációs görbe adatok a teszthalmazon
    calib_data = {}
    for name, probs in model_probs_test.items():
        prob_true, prob_pred = calibration_curve(y_test, np.clip(probs, 1e-6, 1 - 1e-6), n_bins=8, strategy="quantile")
        calib_data[name] = (prob_pred, prob_true)

    # Backtest a Teszt halmazon a kiválasztott modellre
    test_eval = test_df.copy()
    test_eval["Model_Prob"] = model_probs_test[bet_model_name]
    test_eval["Edge"] = test_eval["Model_Prob"] - test_eval["Implied_O25_novig"]
    selected_bets = test_eval[test_eval["Edge"] >= min_edge].copy()

    bets_df, metrics, season_df = evaluate_betting_series(
        selected_bets, len(test_eval), initial_bankroll=initial_bankroll, stake_units=stake_units
    )

    sample_info = {
        "train_summary": build_sample_summary(train_df),
        "test_summary": build_sample_summary(test_df),
        "n_features": len(feature_cols),
    }

    return sample_info, comparison_df, feature_diag_df, corr_matrix, calib_data, bets_df, metrics, season_df


def run_walk_forward_optimizer(
    df_feat: pd.DataFrame,
    min_bets: int = 100,
    min_train_seasons: int = 3,
    initial_bankroll: float = 100.0,
    stake_units: float = 1.0,
):
    """
    Időrendi (Walk-Forward) keresés a Logisztikus Regresszióra:
    Minden tesztszezont kizárólag az addigi múltbeli szezonokon betanított modellel értékel.
    Visszaadja: (grid_df, best_row, best_bets_df, best_metrics, best_season_df, oof_summary)
    """
    all_feats = VIDEO_AND_VOLUME_FEATURES + MOVING_AVG_AND_SHOT_FEATURES + MARKET_CONTEXT_FEATURES
    stat_feats = VIDEO_AND_VOLUME_FEATURES + MOVING_AVG_AND_SHOT_FEATURES
    req = list(dict.fromkeys(all_feats + ["O25_Odds", "Implied_O25", "Implied_O25_novig", "Over25"]))
    work = df_feat.dropna(subset=req).copy()
    seasons = sorted(work["Season"].unique())

    if len(seasons) <= min_train_seasons:
        raise ValueError("Nincs elég szezon a walk-forward teszthez.")

    feature_sets = {
        "Minden mutató (Stat + Piaci odds)": all_feats,
        "Csak csapatstatok (Odds nélkül)": stat_feats,
    }
    c_values = [0.01, 0.05, 0.1, 0.25, 0.5, 1.0]
    edge_values = [0.00, 0.01, 0.02, 0.03, 0.04, 0.05]

    grid_rows = []
    best_score = -np.inf
    best_payload = None

    for fs_label, f_cols in feature_sets.items():
        for c_val in c_values:
            oof_parts = []
            for val_s in seasons[min_train_seasons:]:
                tr = work[work["Season"] < val_s]
                te = work[work["Season"] == val_s].copy()
                sc = StandardScaler()
                X_tr = sc.fit_transform(tr[f_cols])
                X_te = sc.transform(te[f_cols])
                lr = LogisticRegression(C=c_val, max_iter=1000, random_state=42).fit(X_tr, tr["Over25"].values)
                te["Model_Prob"] = lr.predict_proba(X_te)[:, 1]
                te["Edge"] = te["Model_Prob"] - te["Implied_O25_novig"]
                oof_parts.append(te)

            oof_df = pd.concat(oof_parts, ignore_index=True)
            ll_model = float(log_loss(oof_df["Over25"], np.clip(oof_df["Model_Prob"], 1e-6, 1 - 1e-6)))
            ll_mkt = float(log_loss(oof_df["Over25"], np.clip(oof_df["Implied_O25_novig"], 1e-6, 1 - 1e-6)))

            for edge_val in edge_values:
                sel = oof_df[oof_df["Edge"] >= edge_val].copy()
                bets_df, metrics, season_df = evaluate_betting_series(
                    sel, len(oof_df), initial_bankroll=initial_bankroll, stake_units=stake_units
                )
                if metrics["n_bets"] < min_bets:
                    continue

                row_dict = {
                    "Adatcsoport": fs_label,
                    "Fék (C)": c_val,
                    "Min. Előny (Edge)": edge_val,
                    "Modell Pontosság (LogLoss)": round(ll_model, 4),
                    "Piaci LogLoss": round(ll_mkt, 4),
                    "Fogadások": metrics["n_bets"],
                    "Fogadási arány %": round(metrics["bet_rate"], 1),
                    "Találat %": round(metrics["win_rate"], 1),
                    "ROI %": round(metrics["roi"], 2),
                    "Stabilitás (Sharpe)": round(metrics["sharpe_per_bet"], 3),
                    "Z-score": round(metrics["z_score"], 2),
                    "Max Visszaesés (u)": round(metrics["max_dd_units"], 1),
                }
                grid_rows.append(row_dict)

                # Robusztus rangsor: stabilitás (Sharpe), másodlagosan alacsonyabb LogLoss
                score = metrics["sharpe_per_bet"] - 0.5 * max(0.0, ll_model - ll_mkt)
                if score > best_score:
                    best_score = score
                    best_payload = (row_dict, bets_df, metrics, season_df, build_sample_summary(oof_df))

    grid_df = pd.DataFrame(grid_rows).sort_values(
        ["Stabilitás (Sharpe)", "ROI %"], ascending=False
    ).reset_index(drop=True)

    return grid_df, best_payload

