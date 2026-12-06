import streamlit as st
import pandas as pd
import numpy as np
import joblib
import pickle
import glob
import os
from datetime import datetime, date
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.express as px
from over25_backtest import (
    load_e0_historical_data,
    compute_prematch_features,
    run_over25_backtest,
    run_ml_experiment,
    run_walk_forward_optimizer,
    VIDEO_AND_VOLUME_FEATURES,
    MOVING_AVG_AND_SHOT_FEATURES,
    MARKET_CONTEXT_FEATURES,
)

# Streamlit oldal konfigurálása
st.set_page_config(
    page_title="⚽ Football Match Predictor",
    page_icon="⚽",
    layout="wide"
)

# Cache funkcióval betöltjük a modelleket
@st.cache_data
def load_models():
    """
    Modellek betöltése és cache-elése
    """
    try:
        # Betöltjük a fő artifact file-t
        model_files = glob.glob('models/football_model_*_artifacts.pkl')
        if model_files:
            latest_model = max(model_files, key=os.path.getctime)
            with open(latest_model, 'rb') as f:
                model_artifacts = pickle.load(f)
            
            models = model_artifacts['models']
            scaler = model_artifacts['scaler']
            feature_columns = model_artifacts['feature_columns']
            
            return models, scaler, feature_columns, True
        else:
            return None, None, None, False
            
    except Exception as e:
        return None, None, None, False

def prepare_new_data(match_data, feature_columns, scaler):
    """
    Előkészíti az új mérkőzés adatokat predikcióra
    """
    # Alap feature engineering
    df = pd.DataFrame([match_data])
    
    # Data cleaning
    if 'Date' in df.columns:
        df['Date'] = pd.to_datetime(df['Date'], errors='coerce')
    
    # Implied probabilities
    if all(col in match_data for col in ['AvgH', 'AvgD', 'AvgA']):
        df['Home_Implied_Prob'] = 1 / np.clip(df['AvgH'], 1.01, 1000)
        df['Draw_Implied_Prob'] = 1 / np.clip(df['AvgD'], 1.01, 1000)
        df['Away_Implied_Prob'] = 1 / np.clip(df['AvgA'], 1.01, 1000)
    
    # Hiányzó értékek kezelése
    for col in feature_columns:
        if col not in df.columns:
            df[col] = 0  # Default érték
    
    # Csak a szükséges oszlopok
    X_new = df[feature_columns]
    
    # Skálázás (feature nevek megőrzésével az sklearn warning elkerüléséhez)
    X_scaled = pd.DataFrame(
        scaler.transform(X_new),
        columns=feature_columns,
        index=X_new.index,
    )
    
    return X_scaled, df

def predict_match(models, X_new, odds_data=None, threshold=0.05):
    """
    Predikció készítése az összes modellel
    """
    predictions = {}
    
    for model_name, model in models.items():
        try:
            # Valószínűségek predikálása
            probs = model.predict_proba(X_new)[0]  # Csak az első mérkőzés
            pred_class = model.predict(X_new)[0]
            
            # Value bet számítás
            value_bets = {}
            if odds_data is not None:
                home_implied = 1 / odds_data['AvgH']
                draw_implied = 1 / odds_data['AvgD'] 
                away_implied = 1 / odds_data['AvgA']
                
                value_bets = {
                    'Home_Value': probs[0] > home_implied + threshold,
                    'Draw_Value': probs[1] > draw_implied + threshold,
                    'Away_Value': probs[2] > away_implied + threshold
                }
            
            predictions[model_name] = {
                'probabilities': probs,
                'predicted_class': pred_class,
                'value_bets': value_bets,
                'recommendation': get_recommendation(probs, value_bets, odds_data)
            }
            
        except Exception as e:
            st.error(f"Hiba {model_name} predikciójánál: {e}")
            predictions[model_name] = None
    
    return predictions

def get_recommendation(probs, value_bets, odds_data):
    """
    Ajánlás generálása a predikció alapján
    """
    if not value_bets:
        return "Nincs elég adat az ajánláshoz"
    
    recommendations = []
    outcomes = ['Home', 'Draw', 'Away']
    
    for i, outcome in enumerate(outcomes):
        if value_bets[f'{outcome}_Value']:
            recommendations.append(f"{outcome} win: {probs[i]:.1%} valószínűség")
    
    return " | ".join(recommendations) if recommendations else "Nincs érték fogadás"

def create_probability_chart(predictions):
    """
    Valószínűségek összehasonlító chart
    """
    fig = go.Figure()
    
    outcomes = ['Home', 'Draw', 'Away']
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c']
    
    for i, outcome in enumerate(outcomes):
        model_names = []
        probabilities = []
        
        for model_name, pred in predictions.items():
            if pred is not None:
                model_names.append(model_name)
                probabilities.append(pred['probabilities'][i] * 100)
        
        fig.add_trace(go.Bar(
            name=outcome,
            x=model_names,
            y=probabilities,
            marker_color=colors[i],
            text=[f'{p:.1f}%' for p in probabilities],
            textposition='auto'
        ))
    
    fig.update_layout(
        title='Model Predictions Comparison',
        xaxis_title='Models',
        yaxis_title='Probability (%)',
        barmode='group',
        height=400
    )
    
    return fig

def create_odds_comparison_chart(predictions, market_odds):
    """
    Fair odds vs Market odds összehasonlítás
    """
    fig = make_subplots(
        rows=1, cols=3,
        subplot_titles=('Home Win', 'Draw', 'Away Win'),
        specs=[[{"type": "bar"}, {"type": "bar"}, {"type": "bar"}]]
    )
    
    outcomes = ['Home', 'Draw', 'Away']
    market_odds_values = [market_odds['AvgH'], market_odds['AvgD'], market_odds['AvgA']]
    
    for i, outcome in enumerate(outcomes):
        model_names = []
        fair_odds = []
        
        for model_name, pred in predictions.items():
            if pred is not None:
                model_names.append(model_name)
                fair_odds.append(1 / pred['probabilities'][i])
        
        # Fair odds
        fig.add_trace(
            go.Bar(name='Fair Odds', x=model_names, y=fair_odds, 
                   marker_color='lightblue', showlegend=(i==0)),
            row=1, col=i+1
        )
        
        # Market odds (horizontal line)
        fig.add_hline(y=market_odds_values[i], line_dash="dash", 
                      line_color="red", row=1, col=i+1,
                      annotation_text=f"Market: {market_odds_values[i]:.2f}")
    
    fig.update_layout(height=400, title_text="Fair Odds vs Market Odds")
    return fig


def render_betting_results(
    bets_df: pd.DataFrame,
    metrics: dict,
    season_df: pd.DataFrame,
    baseline_o25_rate: float,
    initial_bankroll: float,
    extra_log_cols: list[str] | None = None,
):
    """Közös KPI metrikák, Bankroll line chart, szezonbontás és fogadási napló."""
    if metrics["n_bets"] == 0:
        st.warning("A megadott szűrőkkel nem maradt egyetlen fogadás sem. Lazíts a paramétereken!")
        return

    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric("Fogadások száma", f"{metrics['n_bets']}", delta=f"Nyertes: {metrics['wins']}")
    k2.metric(
        "Fogadási arány",
        f"{metrics['bet_rate']:.2f}%",
        delta=f"{metrics['n_bets']} / {metrics['possible_matches']:,} meccs",
    )
    k3.metric(
        "Win Rate %",
        f"{metrics['win_rate']:.1f}%",
        delta=f"{metrics['win_rate'] - baseline_o25_rate:+.1f}% vs alap",
    )
    k4.metric("ROI / Yield %", f"{metrics['roi']:+.2f}%")
    k5.metric("Összes Profit", f"{metrics['total_profit']:+.2f} u", delta=f"Záró BR: {metrics['final_bankroll']:.2f} u")
    k6.metric("Átlag O2.5 Odds", f"{metrics['avg_odds']:.2f}", delta=f"Implied: {metrics['avg_implied']:.1f}%")

    r1, r2, r3, r4, r5 = st.columns(5)
    r1.metric("Max Drawdown (u)", f"{metrics['max_dd_units']:.2f} u")
    r2.metric("Max Drawdown (%)", f"{metrics['max_dd_pct']:.1f}%")
    r3.metric("Max bukószéria", f"{metrics['max_losing_streak']} meccs")
    pf_text = f"{metrics['profit_factor']:.2f}" if np.isfinite(metrics['profit_factor']) else "∞"
    r4.metric("Profit Factor", pf_text)
    r5.metric("Z-score (vs implied)", f"{metrics['z_score']:+.2f}", delta=f"p = {metrics['p_value']:.3f}")

    st.subheader("📈 Bankroll alakulása a fogadások száma szerint")
    fig_br = go.Figure()
    fig_br.add_trace(go.Scatter(
        x=bets_df["Bet_Num"],
        y=bets_df["Bankroll"],
        mode="lines",
        name="Bankroll (unit)",
        line=dict(color="#1f77b4", width=2.5),
        customdata=np.stack([
            bets_df["Date_dt"].dt.strftime("%Y-%m-%d"),
            bets_df["HomeTeam"],
            bets_df["AwayTeam"],
            bets_df["FTHG"].astype(int),
            bets_df["FTAG"].astype(int),
            bets_df["O25_Odds"],
            bets_df["Profit"],
        ], axis=-1),
        hovertemplate=(
            "Fogadás #%{x}<br>"
            "Dátum: %{customdata[0]}<br>"
            "%{customdata[1]} %{customdata[3]}–%{customdata[4]} %{customdata[2]}<br>"
            "Odds: %{customdata[5]:.2f} | Profit: %{customdata[6]:+.2f} u<br>"
            "<b>Bankroll: %{y:.2f} u</b><extra></extra>"
        ),
    ))
    fig_br.add_hline(
        y=initial_bankroll,
        line_dash="dash",
        line_color="gray",
        annotation_text=f"Kezdő bankroll ({initial_bankroll:.0f} u)",
    )
    fig_br.update_layout(
        title="Bankroll alakulása (Fogadások sorszáma szerint)",
        xaxis_title="Fogadás sorszáma",
        yaxis_title="Bankroll (unit)",
        height=430,
        hovermode="x unified",
    )
    st.plotly_chart(fig_br, use_container_width=True)

    col_s, col_l = st.columns([1.2, 1.8])
    with col_s:
        st.markdown("**Szezononkénti bontás:**")
        st.dataframe(season_df, use_container_width=True, hide_index=True)
    with col_l:
        with st.expander("📋 Fogadási napló (szűrt meccsek)", expanded=False):
            base_cols = [
                "Bet_Num", "Season", "Date", "HomeTeam", "AwayTeam",
                "FTHG", "FTAG", "O25_Odds", "Over25", "Profit", "Bankroll",
            ]
            if extra_log_cols:
                base_cols = base_cols[:8] + [c for c in extra_log_cols if c in bets_df.columns] + base_cols[8:]
            st.dataframe(bets_df[base_cols], use_container_width=True, hide_index=True)

# Cache funkcióval betöltjük a backtest adatokat
@st.cache_data
def load_backtest_dataset(_cache_v: int = 3):
    df_raw = load_e0_historical_data()
    return compute_prematch_features(df_raw)


# Főoldal
st.title("⚽ Football Match Prediction System")
st.markdown("---")

tab_match, tab_backtest = st.tabs([
    "⚽ Match Details",
    "📊 Over 2.5 Strategy Backtest",
])

with tab_match:
    # Modellek betöltése
    models, scaler, feature_columns, models_loaded = load_models()

    if not models_loaded:
        st.error("❌ Nem sikerült betölteni a modelleket! Ellenőrizd, hogy létezik-e a 'models/' mappa a megfelelő fájlokkal.")
    else:
        st.success("✅ Modellek sikeresen betöltve!")
        st.info(f"📊 Elérhető modellek: {', '.join(models.keys())}")

    # Sidebar a beviteli mezőkkel
    with st.sidebar:
        st.header("📝 Match Details")
        
        # Alapadatok
        st.subheader("Basic Info")
        match_date = st.date_input("Match Date", value=date.today())
        home_team = st.text_input("Home Team", value="Manchester United")
        away_team = st.text_input("Away Team", value="Liverpool")
        
        # Odds
        st.subheader("📈 Market Odds")
        col1, col2, col3 = st.columns(3)
        with col1:
            avg_h = st.number_input("Home Win", min_value=1.01, value=2.50, step=0.01)
        with col2:
            avg_d = st.number_input("Draw", min_value=1.01, value=3.20, step=0.01)
        with col3:
            avg_a = st.number_input("Away Win", min_value=1.01, value=2.80, step=0.01)
        
        # Forma adatok
        st.subheader("📊 Recent Form (Last 5 matches)")
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("**Home Team**")
            home_goals_for_last_5 = st.slider("Goals scored per game", 0.0, 5.0, 1.4, 0.1, key="home_goals_for")
            home_goals_against_last_5 = st.slider("Goals conceded per game", 0.0, 5.0, 1.2, 0.1, key="home_goals_against")
            home_points_last_5 = st.slider("Avg points", 0.0, 3.0, 2.1, 0.1, key="home_form")

        with col2:
            st.markdown("**Away Team**")
            away_goals_for_last_5 = st.slider("Goals scored per game", 0.0, 5.0, 2.1, 0.1, key="away_goals_for")
            away_goals_against_last_5 = st.slider("Goals conceded per game", 0.0, 5.0, 0.8, 0.1, key="away_goals_against")
            away_points_last_5 = st.slider("Avg points", 0.0, 3.0, 2.8, 0.1, key="away_form")

        # További paraméterek
        st.subheader("⚙️ Additional Parameters")
        home_advantage = st.selectbox("Home Advantage", [0, 1], index=1)
        days_since_last_home = st.number_input("Days since last home match", min_value=1, value=7)
        days_since_last_away = st.number_input("Days since last away match", min_value=1, value=6)
        
        # Value bet threshold
        st.subheader("💰 Value Betting")
        threshold = st.slider("Value bet threshold", 0.01, 0.20, 0.05, 0.01)

    # Predikció gomb
    if models_loaded and st.button("🔮 Predict Match", type="primary"):
        # Match adatok összeállítása
        match_data = {
            'Date': match_date.strftime('%Y-%m-%d'),
            'HomeTeam': home_team,
            'AwayTeam': away_team,
            'AvgH': avg_h,
            'AvgD': avg_d,
            'AvgA': avg_a,
            'Home_Points_Last_5': home_points_last_5,
            'Away_Points_Last_5': away_points_last_5,
            'Home_Goals_For_Last_5': home_goals_for_last_5,
            'Away_Goals_For_Last_5': away_goals_for_last_5,
            'Home_Goals_Against_Last_5': home_goals_against_last_5,
            'Away_Goals_Against_Last_5': away_goals_against_last_5,
            'Home_Advantage': home_advantage,
            'Days_Since_Last_Home_Match': days_since_last_home,
            'Days_Since_Last_Away_Match': days_since_last_away
        }
        
        # Adatok előkészítése
        X_new, prepared_df = prepare_new_data(match_data, feature_columns, scaler)
        
        # Odds adatok
        odds_data = {
            'AvgH': avg_h,
            'AvgD': avg_d, 
            'AvgA': avg_a
        }
        
        # Predikció készítése
        predictions = predict_match(models, X_new, odds_data, threshold)
        
        # Eredmények megjelenítése
        st.markdown("---")
        st.header("🎯 Prediction Results")
        
        # Match info
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("🏠 Home Team", home_team)
        with col2:
            st.metric("📅 Date", match_date.strftime('%Y-%m-%d'))
        with col3:
            st.metric("✈️ Away Team", away_team)
        
        # Market odds display
        st.subheader("📊 Market Odds")
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Home Win", f"{avg_h:.2f}")
        with col2:
            st.metric("Draw", f"{avg_d:.2f}")
        with col3:
            st.metric("Away Win", f"{avg_a:.2f}")
        
        # Model predictions
        st.subheader("🤖 Model Predictions")
        
        for model_name, pred in predictions.items():
            if pred is None:
                continue
            
            with st.expander(f"📈 {model_name} Results", expanded=True):
                # Probabilities
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric(
                        "🏠 Home Win", 
                        f"{pred['probabilities'][0]:.1%}",
                        delta=f"Fair odds: {1/pred['probabilities'][0]:.2f}"
                    )
                with col2:
                    st.metric(
                        "🤝 Draw", 
                        f"{pred['probabilities'][1]:.1%}",
                        delta=f"Fair odds: {1/pred['probabilities'][1]:.2f}"
                    )
                with col3:
                    st.metric(
                        "✈️ Away Win", 
                        f"{pred['probabilities'][2]:.1%}",
                        delta=f"Fair odds: {1/pred['probabilities'][2]:.2f}"
                    )
                
                # Value bets
                if any(pred['value_bets'].values()):
                    st.success(f"💰 **Value Bets Found:** {pred['recommendation']}")
                    value_outcomes = [k.replace('_Value', '') for k, v in pred['value_bets'].items() if v]
                    st.info(f"🎯 Recommended bets: {', '.join(value_outcomes)}")
                else:
                    st.warning("⚠️ No value bets identified")
        
        # Charts
        st.subheader("📊 Visual Analysis")
        
        # Probability comparison chart
        prob_chart = create_probability_chart(predictions)
        st.plotly_chart(prob_chart, use_container_width=True)
        
        # Odds comparison chart
        odds_chart = create_odds_comparison_chart(predictions, odds_data)
        st.plotly_chart(odds_chart, use_container_width=True)
        
        # Summary table
        st.subheader("📋 Summary Table")
        summary_data = []
        
        for model_name, pred in predictions.items():
            if pred is not None:
                summary_data.append({
                    'Model': model_name,
                    'Home %': f"{pred['probabilities'][0]:.1%}",
                    'Draw %': f"{pred['probabilities'][1]:.1%}",
                    'Away %': f"{pred['probabilities'][2]:.1%}",
                    'Predicted': ['Home', 'Draw', 'Away'][pred['predicted_class']],
                    'Value Bets': ', '.join([k.replace('_Value', '') for k, v in pred['value_bets'].items() if v]) or 'None'
                })
        
        summary_df = pd.DataFrame(summary_data)
        st.dataframe(summary_df, use_container_width=True)

with tab_backtest:
    st.header("📊 Over 2.5 Goals – Stratégia & ML Backtest (Premier League E0)")
    st.caption(
        "A 2015/16–2024/25-ös Premier League (E0) adatokon, szigorúan meccs előtti "
        "(leakage-mentes) feature-ökből számolva."
    )

    try:
        df_feat = load_backtest_dataset()
    except Exception as e:
        st.error(f"Hiba a historikus adatok betöltésekor: {e}")
        st.stop()

    view_mode = st.radio(
        "Elemzési nézet:",
        [
            "🎯 Primitív stratégia (4 lépcsős szűrő)",
            "🤖 ML Modellek (Kézi próba)",
            "🧭 Robusztus Optimalizáló (Túlillesztés nélkül)",
        ],
        horizontal=True,
    )
    st.markdown("---")

    if view_mode == "🎯 Primitív stratégia (4 lépcsős szűrő)":
        with st.expander("⚙️ Stratégia és Bankroll Paraméterek", expanded=True):
            c1, c2, c3 = st.columns(3)
            with c1:
                min_avg_goals = st.slider("1. Min. szezon lőtt gól / meccs", 0.5, 2.5, 1.0, 0.1)
                min_season_games = st.number_input("Min. lejátszott szezonmeccs", min_value=1, max_value=15, value=5, step=1)
            with c2:
                min_h2h_o25_rate = st.slider("2. Min. H2H Over 2.5 arány", 0.0, 1.0, 0.80, 0.05)
                min_h2h_games = st.number_input("Min. H2H meccsszám", min_value=1, max_value=10, value=2, step=1)
            with c3:
                min_scored_last5 = st.slider("3. Utolsó 5 meccsből min. hányon lőtt gólt", 1, 5, 4, 1)
                step4_mode = st.selectbox(
                    "4. Lépés (Odds / Edge szűrő)",
                    [
                        "Nincs odds szűrő (Step 1-3)",
                        "Walk-forward Edge szűrő (bővülő múltbeli Win Rate)",
                        "Fix minimum odds küszöb",
                    ],
                )

            c4, c5, c6 = st.columns(3)
            with c4:
                initial_bankroll = st.number_input("Kezdő bankroll (unit)", min_value=10.0, value=100.0, step=10.0, key="prim_br")
            with c5:
                stake_units = st.number_input("Tét / fogadás (unit)", min_value=0.1, value=1.0, step=0.5, key="prim_stake")
            with c6:
                if step4_mode == "Walk-forward Edge szűrő (bővülő múltbeli Win Rate)":
                    min_edge = st.slider("Min. Edge (p_est - implied)", -0.05, 0.15, 0.02, 0.01, key="prim_edge")
                    min_odds_cutoff = 1.50
                elif step4_mode == "Fix minimum odds küszöb":
                    min_odds_cutoff = st.slider("Min. O2.5 odds", 1.20, 3.00, 1.65, 0.05, key="prim_odds")
                    min_edge = 0.02
                else:
                    min_edge = 0.02
                    min_odds_cutoff = 1.50

        sample_summary, funnel_df, bets_df, metrics, season_df = run_over25_backtest(
            df_feat=df_feat,
            min_season_games=int(min_season_games),
            min_avg_goals=float(min_avg_goals),
            min_h2h_games=int(min_h2h_games),
            min_h2h_o25_rate=float(min_h2h_o25_rate),
            min_scored_last5=int(min_scored_last5),
            step4_mode=step4_mode,
            min_edge=float(min_edge),
            min_odds_cutoff=float(min_odds_cutoff),
            initial_bankroll=float(initial_bankroll),
            stake_units=float(stake_units),
        )

        st.subheader("1️⃣ Leíró adatok a mintáról (Baseline)")
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Összes mérkőzés", f"{sample_summary['total_matches']:,}")
        m2.metric("Szezonok", f"{sample_summary['seasons']}", delta=f"{sample_summary['date_min']} → {sample_summary['date_max']}")
        m3.metric("Átl. gól / meccs", f"{sample_summary['avg_total_goals']:.2f}")
        m4.metric("Alap O2.5 arány", f"{sample_summary['base_o25_rate']:.1f}%", delta=f"O1.5: {sample_summary['base_o15_rate']:.1f}%")
        m5.metric("Átl. piaci O2.5 odds", f"{sample_summary['avg_o25_odds']:.2f}", delta=f"Implied: {sample_summary['avg_implied_o25']:.1f}%")

        st.markdown("**Szűrési tölcsér (Funnel):**")
        st.dataframe(funnel_df, use_container_width=True, hide_index=True)

        st.subheader("2️⃣ Backtest Teljesítmény Mutatók")
        render_betting_results(
            bets_df=bets_df,
            metrics=metrics,
            season_df=season_df,
            baseline_o25_rate=sample_summary["base_o25_rate"],
            initial_bankroll=float(initial_bankroll),
        )

    elif view_mode == "🤖 ML Modellek (Kézi próba)":
        st.info(
            "💡 **Hogyan működik ez röviden?** A gépi tanulás (ML) a korábbi szezonok meccsein megtanulja, "
            "milyen csapatstatokból lesz 3+ gól (Over 2.5), majd az **új, még nem látott szezonokon** élesben "
            "vizsgázik. Csak akkor fogadunk, ha a modell szerint **nagyobb az esély** a 3+ gólra, mint amit a bukmékeri odds mutat."
        )
        seasons_list = sorted(df_feat["Season"].unique())
        with st.expander("⚙️ ML Modell, Feature és Backtest Paraméterek", expanded=True):
            mc1, mc2, mc3 = st.columns(3)
            with mc1:
                default_split_idx = max(0, len(seasons_list) - 4)
                train_end_season = st.selectbox(
                    "Tanító halmaz vége (utána éles teszt)",
                    seasons_list[:-1],
                    index=min(default_split_idx, len(seasons_list) - 2),
                    help="Eddig a szezonig tanul a modell; az ezutáni szezonokon mérjük le, hogy a jövőben is működik-e.",
                )
                bet_model_name = st.selectbox(
                    "Melyik modell tippjeire fogadjunk?",
                    ["Logisztikus Regresszió", "Gradient Boosting", "Piaci Benchmark (No-Vig)"],
                    help="Logisztikus Regresszió = egyszerű, stabil súlyozás. Gradient Boosting = bonyolultabb, könnyebben túltanul.",
                )
            with mc2:
                use_video_feats = st.checkbox(
                    "Videó & volumen mutatók (szezon gól/O2.5, H2H, last 5)",
                    value=True,
                    help="A videóban szereplő szűrők számszerűsítve + meccsszámok.",
                )
                use_ma_feats = st.checkbox(
                    "Forma & lövések (EMA gólok, kapura lövések, pihenőnap)",
                    value=True,
                    help="Az utolsó meccsek súlyozott gól- és lövésformája.",
                )
                use_mkt_feats = st.checkbox(
                    "Piaci odds kontextus (1X2 & O2.5 No-Vig esélyek)",
                    value=True,
                    help="A bukmékerek által árazott esélyek árrés nélkül.",
                )
            with mc3:
                logreg_c = st.slider(
                    "LogReg Fék / Regularizáció (C)",
                    0.01, 5.0, 0.50, 0.05,
                    help="Kisebb érték = óvatosabb modell (kevésbé dől be a véletlen zajnak).",
                )
                gb_max_depth = st.slider("GB fa mélység (max_depth)", 1, 5, 2, 1, help="Nagyobb mélység = bonyolultabb szabályok, nagyobb túlilleszkedés veszély.")
                gb_min_leaf = st.slider("GB min. minta / ág", 20, 150, 60, 10, help="Hány meccs kell egy szabályhoz. Nagyobb szám = biztonságosabb.")

            mc4, mc5, mc6 = st.columns(3)
            with mc4:
                ml_initial_br = st.number_input("Kezdő bankroll (unit)", min_value=10.0, value=100.0, step=10.0, key="ml_br")
            with mc5:
                ml_stake = st.number_input("Tét / fogadás (unit)", min_value=0.1, value=1.0, step=0.5, key="ml_stake")
            with mc6:
                ml_min_edge = st.slider(
                    "Min. Előny (Edge) a fogadáshoz",
                    -0.02, 0.15, 0.02, 0.01,
                    key="ml_edge",
                    help="Pl. 0.02 = csak akkor fogadunk, ha a modell legalább +2%-kal esélyesebbnek látja az O2.5-öt a bukmékernél.",
                )

        selected_features = []
        if use_video_feats:
            selected_features.extend(VIDEO_AND_VOLUME_FEATURES)
        if use_ma_feats:
            selected_features.extend(MOVING_AVG_AND_SHOT_FEATURES)
        if use_mkt_feats:
            selected_features.extend(MARKET_CONTEXT_FEATURES)

        if not selected_features:
            st.warning("Válassz ki legalább egy mutató-csoportot a tanításhoz!")
            st.stop()

        (
            sample_info,
            comparison_df,
            feature_diag_df,
            corr_matrix,
            calib_data,
            bets_df,
            metrics,
            season_df,
        ) = run_ml_experiment(
            df_feat=df_feat,
            feature_cols=selected_features,
            train_end_season=train_end_season,
            logreg_c=float(logreg_c),
            gb_max_depth=int(gb_max_depth),
            gb_min_samples_leaf=int(gb_min_leaf),
            bet_model_name=bet_model_name,
            min_edge=float(ml_min_edge),
            initial_bankroll=float(ml_initial_br),
            stake_units=float(ml_stake),
        )

        tr_s = sample_info["train_summary"]
        te_s = sample_info["test_summary"]

        st.subheader("1️⃣ Tanító vs Teszt Minta (Leíró adatok)")
        dm1, dm2, dm3, dm4, dm5 = st.columns(5)
        dm1.metric("Tanító meccsek (Múlt)", f"{tr_s['total_matches']:,}", delta=f"{tr_s['seasons']} szezon ({tr_s['date_min']}→{tr_s['date_max']})")
        dm2.metric("Tanító alap O2.5", f"{tr_s['base_o25_rate']:.1f}%", delta=f"Átl. gól: {tr_s['avg_total_goals']:.2f}")
        dm3.metric("Teszt meccsek (Éles vizsga)", f"{te_s['total_matches']:,}", delta=f"{te_s['seasons']} szezon ({te_s['date_min']}→{te_s['date_max']})")
        dm4.metric("Teszt alap O2.5", f"{te_s['base_o25_rate']:.1f}%", delta=f"Átl. odds: {te_s['avg_o25_odds']:.2f}")
        dm5.metric("Felhasznált mutatók", f"{sample_info['n_features']} db")

        st.subheader("2️⃣ Tanító vs Éles Teszt Összehasonlítás (Túlilleszkedés ellenőrzése)")
        st.caption(
            "📖 **Mit nézz itt?** A **LogLoss** és a **Brier** az esélybecslés hibáját méri (**minél kisebb, annál jobb**). "
            "Ha egy modell a tanulóhalmazon sokkal jobb, mint a teszten (`LogLoss Δ` nagy pozitív, vagy `Train AUC` sokkal nagyobb mint `Test AUC`), "
            "akkor **túlilleszkedett** (csak bemagolta a múltat). A **Piaci Benchmark** a bukmékeri árrés nélküli átlagodds – ha ennél nem pontosabb a modell, nehéz nyerni."
        )
        st.dataframe(comparison_df, use_container_width=True, hide_index=True)

        col_cal, col_vif = st.columns([1.1, 1.2])
        with col_cal:
            st.markdown("**Megbízhatósági (Kalibrációs) görbe:**")
            st.caption("Ha a modell 60%-ot mond, tényleg ~60%-ban jön-e a 3+ gól? A szaggatott szürke vonal a tökéletes találat.")
            fig_cal = go.Figure()
            fig_cal.add_trace(go.Scatter(
                x=[0, 1], y=[0, 1], mode="lines", name="Tökéletes becslés",
                line=dict(dash="dash", color="gray"),
            ))
            for m_name, (p_pred, p_true) in calib_data.items():
                fig_cal.add_trace(go.Scatter(x=p_pred, y=p_true, mode="lines+markers", name=m_name))
            fig_cal.update_layout(
                xaxis_title="Modell által becsült esély",
                yaxis_title="Tényleges Over 2.5 arány",
                height=370,
                margin=dict(t=20, b=30),
            )
            st.plotly_chart(fig_cal, use_container_width=True)

        with col_vif:
            st.markdown("**Mire figyel a LogReg & Ismétlődés-mérő (VIF):**")
            st.caption("Nagyobb `Abs_Súly` = fontosabb tényező. A `VIF` azt méri, hogy egy mutató mennyire ismétli a többieket (5–10 felett már sok a duplikáció).")
            st.dataframe(feature_diag_df, use_container_width=True, hide_index=True, height=370)

        with st.expander("🔗 Mutatók összefüggése (Korrelációs Mátrix)", expanded=False):
            st.caption("Piros (+1) = együtt mozognak, Kék (-1) = ellentétesen mozognak, Fehér (0) = függetlenek egymástól.")
            fig_corr = px.imshow(
                corr_matrix,
                text_auto=True,
                color_continuous_scale="RdBu_r",
                zmin=-1,
                zmax=1,
                aspect="auto",
            )
            fig_corr.update_layout(height=600)
            st.plotly_chart(fig_corr, use_container_width=True)

        st.subheader(f"3️⃣ Éles Fogadási Backtest ({bet_model_name}, Min. Előny ≥ {ml_min_edge:.0%})")
        st.caption("📖 **Mit nézz itt?** Ha a `Z-score` 0 és +1.5 között van, az még lehet puszta szerencse; `Z > 2.0` (`p < 0.05`) felett beszélhetünk statisztikailag is hihető előnyről.")
        render_betting_results(
            bets_df=bets_df,
            metrics=metrics,
            season_df=season_df,
            baseline_o25_rate=te_s["base_o25_rate"],
            initial_bankroll=float(ml_initial_br),
            extra_log_cols=["Model_Prob", "Implied_O25_novig", "Edge"],
        )

    else:
        st.info(
            "🧭 **Mit csinál a Robusztus Optimalizáló?**\n\n"
            "Ha kézzel keresgéled, melyik 2 szezonban és melyik beállítással pozitív a ROI, az önámítás (túlilleszkedés). "
            "Ez az eszköz ehelyett **évről évre végigmegy az összes szezonon**: minden évben **csak az előző évekből tanul**, "
            "és kipróbálja a különböző fék (`C`) és minimális előny (`Edge`) kombinációkat.\n\n"
            "Olyan beállítást keresünk, ami **elég sok meccsre fogad**, **pontos az esélybecslése**, és a legkiegyensúlyozottabb hozamot adja."
        )

        with st.expander("⚙️ Optimalizáló beállítások", expanded=True):
            oc1, oc2, oc3, oc4 = st.columns(4)
            with oc1:
                opt_min_bets = st.number_input(
                    "Min. fogadásszám (hogy ne a szerencse döntsön)",
                    min_value=30, max_value=500, value=100, step=20,
                )
            with oc2:
                opt_min_train = st.number_input(
                    "Min. tanuló szezonok száma induláskor",
                    min_value=2, max_value=6, value=3, step=1,
                )
            with oc3:
                opt_br = st.number_input("Kezdő bankroll (unit)", min_value=10.0, value=100.0, step=10.0, key="opt_br")
            with oc4:
                opt_stake = st.number_input("Tét / fogadás (unit)", min_value=0.1, value=1.0, step=0.5, key="opt_stake")

        with st.spinner("Walk-forward teszt futtatása az összes beállításon..."):
            grid_df, best_payload = run_walk_forward_optimizer(
                df_feat=df_feat,
                min_bets=int(opt_min_bets),
                min_train_seasons=int(opt_min_train),
                initial_bankroll=float(opt_br),
                stake_units=float(opt_stake),
            )

        if best_payload is None or grid_df.empty:
            st.warning("Egyetlen kombináció sem érte el a megadott minimum fogadásszámot. Csökkentsd a minimum fogadásszámot!")
        else:
            best_row, best_bets, best_metrics, best_season_df, oof_summary = best_payload

            st.subheader("1️⃣ Automatikus Értékelés (Verdikt)")
            if best_metrics["roi"] > 0 and best_metrics["z_score"] >= 1.5:
                st.success(
                    f"✅ **Van bíztató, stabil kombináció!** ({best_row['Adatcsoport']}, Fék C={best_row['Fék (C)']}, Min. Előny={best_row['Min. Előny (Edge)']:.0%}) → "
                    f"**{best_metrics['roi']:+.2f}% ROI**, **{best_metrics['n_bets']} fogadáson**, Z-score: **{best_metrics['z_score']:+.2f}**."
                )
            elif best_metrics["roi"] > 0:
                st.warning(
                    f"⚠️ **Enyhén pozitív, de még nem elég meggyőző** ({best_row['Adatcsoport']}, Fék C={best_row['Fék (C)']}, Min. Előny={best_row['Min. Előny (Edge)']:.0%}) → "
                    f"**{best_metrics['roi']:+.2f}% ROI** ({best_metrics['n_bets']} fogadás), viszont a Z-score csak **{best_metrics['z_score']:+.2f}** (ez még lehet szerencse)."
                )
            else:
                st.warning(
                    f"📉 **Őszinte eredmény:** Hosszú távon ({oof_summary['seasons']} tesztszezonon, évről évre újra tanítva) "
                    f"a legstabilabb beállítás is **{best_metrics['roi']:+.2f}% ROI**-t ért el ({best_row['Adatcsoport']}, Fék C={best_row['Fék (C)']}, Min. Előny={best_row['Min. Előny (Edge)']:.0%}).\n\n"
                    "**Mit jelent ez?** Ezekből a meglévő alapstatisztikákból (gólátlag, lövések, forma) a Premier League bukmékerei már kinyerték az információt. "
                    "A pozitív hosszú távú profithoz erősebb adatok (pl. xG, hiányzók/sérülések) vagy kevésbé éles ligák (pl. másodosztályok) kellenek."
                )

            st.subheader("2️⃣ Kipróbált kombinációk rangsora (stabilitás szerint)")
            st.caption("Minél nagyobb a `Stabilitás (Sharpe)` és a `ROI %`, és minél kisebb a `Modell Pontosság (LogLoss)`, annál jobb. A `Piaci LogLoss` a bukmékerek pontossága.")
            st.dataframe(grid_df, use_container_width=True, hide_index=True, height=320)

            st.subheader("3️⃣ A legrobusztusabb beállítás részletes eredményei")
            render_betting_results(
                bets_df=best_bets,
                metrics=best_metrics,
                season_df=best_season_df,
                baseline_o25_rate=oof_summary["base_o25_rate"],
                initial_bankroll=float(opt_br),
                extra_log_cols=["Model_Prob", "Implied_O25_novig", "Edge"],
            )

# Footer
st.markdown("---")
st.markdown("⚽ **Football Match Predictor** | Powered by Machine Learning")
st.markdown("💡 *Tip: The app automatically calculates points per game from total points (Total Points ÷ 5)*")