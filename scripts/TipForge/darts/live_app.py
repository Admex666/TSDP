"""TipForge Darts Élő — Streamlit Live Value Betting & Phase Analytics Dashboard."""

from __future__ import annotations

import datetime as dt
from pathlib import Path
import time
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from live.evaluator import (
    LIVE_ODDS_LOG_PATH,
    MODELS_CACHE_PATH,
    PHASE_PRIOR_WEIGHTS,
    PPR_PRIOR_VISITS,
    PRIORS_CACHE_PATH,
    SET_ODDS_LOG_PATH,
    EvaluatedMatch,
    LiveEvaluator,
    _names_match,
    append_live_log,
    append_set_odds_log,
)
from live.notifier import (
    AlertTracker,
    _get_secret,
    dispatch_alerts,
    send_to_telegram,
)
from live.paper_trader import (
    load_paper_bets_summary,
    record_paper_bets,
    settle_pending_bets,
)
from live.sofascore_live import PHASE_ORDER, SofaScoreEventState, SofaScoreLiveClient
from live.tippmix_live import TippmixMatchOdds, TippmixScrapeResult, fetch_tippmix_matches

st.set_page_config(
    page_title="TipForge Darts Élő",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded",
)

PHASE_LABELS_HU: dict[str, str] = {
    "tomegeles": "Tömegelés",
    "setup": "Setup",
    "kiszallo": "Kiszálló",
    "befejezes": "Befejezés",
}


@st.cache_resource
def load_evaluator() -> LiveEvaluator:
    """Load cached player priors and in-play logistic models once per worker."""
    return LiveEvaluator(
        priors_path=PRIORS_CACHE_PATH,
        models_path=MODELS_CACHE_PATH,
    )


def _init_session_state() -> None:
    if "sofa_client" not in st.session_state:
        st.session_state.sofa_client = SofaScoreLiveClient()
    if "alert_tracker" not in st.session_state:
        st.session_state.alert_tracker = AlertTracker(cooldown_seconds=300.0)
    if "poll_data" not in st.session_state:
        st.session_state.poll_data = None
    if "last_poll_ts" not in st.session_state:
        st.session_state.last_poll_ts = None


def _build_unmatched_tippmix_events(
    sofa_events: list[SofaScoreEventState],
    tippmix_matches: list[TippmixMatchOdds],
) -> list[SofaScoreEventState]:
    """Create pre-match SofaScoreEventState wrappers for TippmixPro-only matches."""
    unmatched: list[SofaScoreEventState] = []
    for idx, tm in enumerate(tippmix_matches, start=1):
        already_matched = any(
            (_names_match(ev.home_player, tm.home_player) and _names_match(ev.away_player, tm.away_player))
            or (_names_match(ev.home_player, tm.away_player) and _names_match(ev.away_player, tm.home_player))
            for ev in sofa_events
        )
        if already_matched:
            continue

        unmatched.append(
            SofaScoreEventState(
                event_id=-idx,
                home_player=tm.home_player,
                away_player=tm.away_player,
                tournament="TippmixPro (Előzetes)",
                status_type="inprogress" if tm.is_live else "notstarted",
                status_description=tm.match_time_or_status or "Előzetes",
                is_live=tm.is_live,
                start_timestamp=0,
                home_sets=0,
                away_sets=0,
                home_legs=0,
                away_legs=0,
                total_legs_completed=0,
            )
        )
    return unmatched


def _run_refresh(
    evaluator: LiveEvaluator,
    use_tippmix: bool,
    min_edge_frac: float,
    telegram_enabled: bool,
    telegram_target: str,
) -> dict[str, Any]:
    """Fetch SofaScore + TippmixPro data, evaluate all matches, log & notify."""
    sofa_client: SofaScoreLiveClient = st.session_state.sofa_client
    tracker: AlertTracker = st.session_state.alert_tracker

    try:
        sofa_events = sofa_client.get_live_and_scheduled_states(
            include_scheduled=True,
            fetch_pbp_for_live=True,
        )
        sofa_error = ""
    except Exception as exc:
        sofa_events = []
        sofa_error = str(exc)

    if use_tippmix:
        tm_res = fetch_tippmix_matches()
    else:
        tm_res = TippmixScrapeResult(matches=[], ok=True, status="Kikapcsolva (csak SofaScore)")

    unmatched_events = _build_unmatched_tippmix_events(sofa_events, tm_res.matches)
    all_events = sofa_events + unmatched_events
    evaluated = evaluator.evaluate_all(all_events, tippmix_matches=tm_res.matches)

    # Sort: live first, then highest best_edge, then scheduled
    evaluated.sort(
        key=lambda m: (
            1 if m.is_live else 0,
            m.best_edge if m.best_edge is not None else -1.0,
            1 if (m.home_odds is not None or m.away_odds is not None) else 0,
        ),
        reverse=True,
    )

    logged_now = append_live_log(evaluated, log_path=LIVE_ODDS_LOG_PATH)
    try:
        append_set_odds_log(tm_res.set_odds, log_path=SET_ODDS_LOG_PATH)
    except Exception:
        pass
    try:
        paper_new = record_paper_bets(evaluated, min_edge=min_edge_frac)
    except Exception:
        paper_new = 0
    try:
        paper_settled = settle_pending_bets(sofa_client=sofa_client)
    except Exception:
        paper_settled = 0

    alerts_sent: list[str] = []
    if telegram_enabled:
        alerts_sent = dispatch_alerts(
            evaluated=evaluated,
            tracker=tracker,
            min_edge=min_edge_frac,
            to=telegram_target,
            dry_run=False,
        )

    event_map = {ev.event_id: ev for ev in all_events}
    return {
        "sofa_events": sofa_events,
        "all_events": all_events,
        "event_map": event_map,
        "sofa_error": sofa_error,
        "tm_res": tm_res,
        "evaluated": evaluated,
        "logged_now": logged_now,
        "paper_new": paper_new,
        "paper_settled": paper_settled,
        "alerts_sent": alerts_sent,
        "refreshed_at": dt.datetime.now().strftime("%H:%M:%S"),
    }


def _compute_side_metrics(
    evaluator: LiveEvaluator,
    event: SofaScoreEventState,
) -> tuple[dict[str, float], dict[str, float]]:
    """Compute Bayesian-blended 0-100 phase scores and PPR for Home and Away."""
    h_prior = evaluator.get_player_prior(event.home_player)
    a_prior = evaluator.get_player_prior(event.away_player)

    h_visits = event.home_stats.visits
    a_visits = event.away_stats.visits
    h_ppr = (PPR_PRIOR_VISITS * h_prior["ema_ppr"] + h_visits * event.home_stats.live_ppr) / (
        PPR_PRIOR_VISITS + h_visits
    )
    a_ppr = (PPR_PRIOR_VISITS * a_prior["ema_ppr"] + a_visits * event.away_stats.live_ppr) / (
        PPR_PRIOR_VISITS + a_visits
    )

    home_scores: dict[str, float] = {}
    away_scores: dict[str, float] = {}
    for ph in PHASE_ORDER:
        w = PHASE_PRIOR_WEIGHTS[ph]
        h_n = event.home_stats.phase_counts[ph]
        h_s = event.home_stats.phase_sums[ph]
        a_n = event.away_stats.phase_counts[ph]
        a_s = event.away_stats.phase_sums[ph]
        home_scores[ph] = (w * h_prior[f"ema_{ph}"] + h_s) / (w + h_n)
        away_scores[ph] = (w * a_prior[f"ema_{ph}"] + a_s) / (w + a_n)

    home_scores["ppr"] = h_ppr
    away_scores["ppr"] = a_ppr
    return home_scores, away_scores


def _count_log_rows(log_path: Path = LIVE_ODDS_LOG_PATH) -> int:
    if not log_path.exists():
        return 0
    try:
        df = pd.read_csv(log_path)
        return len(df)
    except Exception:
        return 0


def _build_matches_dataframe(
    evaluated: list[EvaluatedMatch],
    event_map: dict[int, SofaScoreEventState],
    min_edge_frac: float,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for m in evaluated:
        ev = event_map.get(m.event_id)
        if m.is_live:
            status_label = "🔴 ÉLŐ"
        elif ev is not None and ev.status_type == "finished":
            status_label = "🏁 Vége"
        else:
            desc = ev.status_description if ev and ev.status_description else "Előzetes"
            status_label = f"🕒 {desc}"

        odds_str = (
            f"{m.home_odds:.2f} / {m.away_odds:.2f}"
            if (m.home_odds is not None and m.away_odds is not None)
            else "—"
        )

        if m.best_edge is not None and m.best_side != "NONE":
            side_hu = "Hazai" if m.best_side == "HOME" else "Vendég"
            edge_str = f"{m.best_edge * 100:+.1f}% ({side_hu})"
        else:
            edge_str = "—"

        signals: list[str] = []
        is_value = m.best_edge is not None and m.best_edge >= min_edge_frac
        if is_value:
            signals.append("✅ VALUE")
        if m.comeback_flag:
            signals.append(f"🔥 {m.comeback_flag}")

        rows.append(
            {
                "Státusz": status_label,
                "Torna": m.tournament or "Ismeretlen",
                "Hazai": m.home_player,
                "Vendég": m.away_player,
                "Állás (Szett | Leg)": f"{m.home_sets}-{m.away_sets} | {m.home_legs}-{m.away_legs}",
                "Élő PPR (H / V)": f"{m.home_live_ppr:.1f} / {m.away_live_ppr:.1f}",
                "Modell P(H)": f"{m.p_phase_home * 100:.1f}%",
                "Odds (H / V)": odds_str,
                "Legjobb Előny": edge_str,
                "Jelzés": " | ".join(signals) if signals else "—",
                "_is_value": is_value,
                "_has_comeback": bool(m.comeback_flag),
            }
        )
    return pd.DataFrame(rows)


def _style_matches_table(df: pd.DataFrame) -> Any:
    def _highlight_row(row: pd.Series) -> list[str]:
        if row.get("_is_value", False):
            return ["background-color: rgba(16, 185, 129, 0.18); font-weight: 600;" for _ in row.index]
        if row.get("_has_comeback", False):
            return ["background-color: rgba(245, 158, 11, 0.16);" for _ in row.index]
        return ["" for _ in row.index]

    # Apply style using full df for condition, then hide helper columns
    styled = df.style.apply(_highlight_row, axis=1)
    return styled.hide(axis="columns", subset=["_is_value", "_has_comeback"])


def main() -> None:
    _init_session_state()
    evaluator = load_evaluator()

    # --- Sidebar ---
    with st.sidebar:
        st.header("🎯 Vezérlőpult")

        prior_count = len(evaluator.player_priors)
        by_leg_models = (
            evaluator.inplay_models.get("by_leg")
            or evaluator.inplay_models.get("match_leg_models")
            or evaluator.inplay_models.get("models")
            or {}
        )
        n_leg_models = len(by_leg_models) if isinstance(by_leg_models, dict) else 0
        has_unified = isinstance(evaluator.inplay_models.get("unified"), dict)
        model_count = n_leg_models + (1 if has_unified else 0)
        model_detail = f"{model_count} ({n_leg_models} leg + unified)" if (n_leg_models > 0 and has_unified) else str(model_count)
        st.caption(f"Betöltött priorok: **{prior_count}** játékos | In-play modellek: **{model_detail}**")

        st.divider()
        auto_refresh = st.toggle("Auto-frissítés (25 mp)", value=False)
        refresh_clicked = st.button("🔄 Azonnali frissítés", use_container_width=True, type="primary")

        use_tippmix = st.toggle(
            "TippmixPro szkennelés",
            value=True,
            help="Kikapcsolható gyors, csak SofaScore alapú módhoz korlátozott felhőkörnyezetben.",
        )

        min_edge_pct = st.slider(
            "Minimális előny (Edge %)",
            min_value=0.0,
            max_value=25.0,
            value=5.0,
            step=0.5,
        )
        min_edge_frac = min_edge_pct / 100.0

        st.divider()
        st.subheader("📲 Telegram értesítések")
        has_bot_token = bool(_get_secret("BOT_TOKEN"))
        if has_bot_token:
            st.success("🟢 BOT_TOKEN aktív")
        else:
            st.warning("🟡 BOT_TOKEN hiányzik (csak képernyős mód)")

        telegram_enabled = st.toggle(
            "Telegram értesítések küldése",
            value=False,
            disabled=not has_bot_token,
        )
        telegram_target = st.selectbox(
            "Célcsatorna",
            options=["owner", "group", "channel"],
            index=0,
        )

        if st.button("✉️ Teszt Telegram üzenet", use_container_width=True):
            if not has_bot_token:
                st.error("Nem küldhető: hiányzik a `BOT_TOKEN` környezeti változó vagy Streamlit secret.")
            else:
                ok = send_to_telegram(
                    "🎯 TipForge Darts Élő — Teszt üzenet sikeresen megérkezett!",
                    to=telegram_target,
                )
                if ok:
                    st.success(f"Teszt üzenet elküldve ({telegram_target}).")
                else:
                    st.error(f"Küldés sikertelen ({telegram_target} chat ID vagy hálózati hiba).")

    # --- Data Refresh ---
    if st.session_state.poll_data is None or refresh_clicked or auto_refresh:
        with st.spinner("Élő adatok és szorzók lekérése..."):
            st.session_state.poll_data = _run_refresh(
                evaluator=evaluator,
                use_tippmix=use_tippmix,
                min_edge_frac=min_edge_frac,
                telegram_enabled=telegram_enabled,
                telegram_target=telegram_target,
            )
            st.session_state.last_poll_ts = time.monotonic()

    poll_data: dict[str, Any] = st.session_state.poll_data
    sofa_events: list[SofaScoreEventState] = poll_data["sofa_events"]
    event_map: dict[int, SofaScoreEventState] = poll_data["event_map"]
    tm_res: TippmixScrapeResult = poll_data["tm_res"]
    evaluated: list[EvaluatedMatch] = poll_data["evaluated"]

    # --- Header ---
    st.title("🎯 TipForge Darts Élő — Szakasz-alapú Value Dashboard")
    st.caption(
        f"Utolsó frissítés: **{poll_data['refreshed_at']}** | "
        f"TippmixPro státusz: **{tm_res.status}**"
    )
    if poll_data["sofa_error"]:
        st.warning(f"SofaScore lekérési hiba: {poll_data['sofa_error']}")
    if use_tippmix and not tm_res.ok:
        st.warning(f"TippmixPro figyelmeztetés: {tm_res.status}")

    # --- Top KPI Metrics ---
    sofa_live_count = sum(1 for ev in sofa_events if ev.is_live)
    value_signals = [m for m in evaluated if m.best_edge is not None and m.best_edge >= min_edge_frac]
    comeback_signals = [m for m in evaluated if m.comeback_flag]
    total_snapshots = _count_log_rows(LIVE_ODDS_LOG_PATH)

    kpi1, kpi2, kpi3, kpi4 = st.columns(4)
    kpi1.metric(
        "Élő meccsek (SofaScore)",
        f"{sofa_live_count}",
        delta=f"{len(sofa_events)} összesen ma",
    )
    kpi2.metric(
        "TippmixPro meccsek",
        f"{len(tm_res.matches)}",
        delta="Aktív" if tm_res.ok else "Hiba",
    )
    kpi3.metric(
        f"Value jelzések (≥ {min_edge_pct:.1f}%)",
        f"{len(value_signals)}",
        delta=f"{len(comeback_signals)} balszerencsés tömegelő" if comeback_signals else None,
    )
    kpi4.metric(
        "Naplózott pillanatképek",
        f"{total_snapshots}",
        delta=f"+{poll_data['logged_now']} most" if poll_data["logged_now"] else None,
    )

    if poll_data["alerts_sent"]:
        st.toast(f"📲 {len(poll_data['alerts_sent'])} Telegram értesítés elküldve!")

    # --- Highlighted Signals ---
    if value_signals or comeback_signals:
        st.subheader("🚨 Aktív Value & Fordítási Jelzések")
        for m in value_signals:
            side_hu = "Hazai" if m.best_side == "HOME" else "Vendég"
            pick_player = m.home_player if m.best_side == "HOME" else m.away_player
            pick_odds = m.home_odds if m.best_side == "HOME" else m.away_odds
            odds_txt = f"@ {pick_odds:.2f}" if pick_odds else ""
            flag_txt = f" | 🔥 {m.comeback_flag}" if m.comeback_flag else ""
            st.success(
                f"**{m.home_player} vs {m.away_player}** — Tipp: **{pick_player} ({side_hu}) {odds_txt}** | "
                f"Előny: **+{(m.best_edge or 0.0) * 100:.1f}%** | Modell P(H): **{m.p_phase_home * 100:.1f}%**"
                f"{flag_txt}"
            )
        for m in comeback_signals:
            if m not in value_signals:
                st.warning(
                    f"🔥 **{m.home_player} vs {m.away_player}** — **{m.comeback_flag}** "
                    f"(Állás: {m.home_legs}-{m.away_legs}, Tömegelés diff: {m.live_tomegeles_diff:+.1f})"
                )

    # --- Live & Upcoming Matches Table ---
    st.subheader("📋 Élő és Előzetes Mérkőzések")
    if evaluated:
        matches_df = _build_matches_dataframe(evaluated, event_map, min_edge_frac)
        st.dataframe(
            _style_matches_table(matches_df),
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info("Jelenleg nincs elérhető SofaScore vagy TippmixPro mérkőzés.")

    # --- Match Inspector ---
    st.subheader("🔍 Mérkőzés Elemző (Szakasz-profil & PPR)")
    if evaluated:
        match_options = list(range(len(evaluated)))

        def _format_match_option(idx: int) -> str:
            m = evaluated[idx]
            prefix = "🔴 ÉLŐ" if m.is_live else "🕒 Előzetes"
            edge_part = f" | Előny: {m.best_edge * 100:+.1f}%" if m.best_edge is not None else ""
            return f"{prefix} | {m.home_player} vs {m.away_player} ({m.tournament}){edge_part}"

        selected_idx = st.selectbox(
            "Válassz mérkőzést a részletes összehasonlításhoz:",
            options=match_options,
            format_func=_format_match_option,
        )

        sel_match = evaluated[selected_idx]
        sel_event = event_map[sel_match.event_id]
        home_scores, away_scores = _compute_side_metrics(evaluator, sel_event)

        m_col1, m_col2, m_col3, m_col4 = st.columns(4)
        m_col1.metric("Modell P(Hazai) — Szakasz", f"{sel_match.p_phase_home * 100:.1f}%")
        m_col2.metric("Modell P(Hazai) — PPR", f"{sel_match.p_ppr_home * 100:.1f}%")
        m_col3.metric(
            "Körök (Hazai / Vendég)",
            f"{sel_match.home_visits} / {sel_match.away_visits}",
        )
        m_col4.metric(
            "TippmixPro Odds",
            f"{sel_match.home_odds:.2f} / {sel_match.away_odds:.2f}"
            if (sel_match.home_odds and sel_match.away_odds)
            else "Nincs odds",
        )

        categories = [PHASE_LABELS_HU[ph] for ph in PHASE_ORDER] + ["PPR"]
        home_vals = [home_scores[ph] for ph in PHASE_ORDER] + [home_scores["ppr"]]
        away_vals = [away_scores[ph] for ph in PHASE_ORDER] + [away_scores["ppr"]]
        max_y = max(105.0, max(home_vals + away_vals) + 12.0)

        fig = go.Figure(
            data=[
                go.Bar(
                    name=sel_match.home_player,
                    x=categories,
                    y=home_vals,
                    text=[f"{v:.1f}" for v in home_vals],
                    textposition="outside",
                    marker_color="#10B981",
                ),
                go.Bar(
                    name=sel_match.away_player,
                    x=categories,
                    y=away_vals,
                    text=[f"{v:.1f}" for v in away_vals],
                    textposition="outside",
                    marker_color="#3B82F6",
                ),
            ]
        )
        fig.update_layout(
            barmode="group",
            title=f"{sel_match.home_player} vs {sel_match.away_player} — Bayesi Élő Szakasz-mutatók (0–100) és PPR",
            yaxis_title="Mutató érték",
            yaxis_range=[0, max_y],
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            margin=dict(t=70, b=30, l=40, r=20),
            height=400,
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Választható mérkőzés az első sikeres adatlekérés után jelenik meg.")

    # --- Paper Betting & Automatic Settlement ---
    st.subheader("📝 Paper Betting & Automatikus Kiértékelés")
    clean_only = st.toggle(
        "Csak tiszta betek (hibás odds és hiányzó prior szűrése)",
        value=True,
    )
    paper_df, paper_summary = load_paper_bets_summary(clean_only=clean_only)
    p_cols = st.columns(5)
    p_cols[0].metric("Összes bet", paper_summary["total"])
    p_cols[1].metric(
        "Nyert / Vesztett / Függőben",
        f"{paper_summary['won']} / {paper_summary['lost']} / {paper_summary['pending']}",
    )
    p_cols[2].metric("Találati arány %", f"{paper_summary['win_rate']:.1f}%")
    p_cols[3].metric("Összes PnL (egység)", f"{paper_summary['total_pnl']:+.2f}")
    p_cols[4].metric("ROI %", f"{paper_summary['roi']:+.2f}%")
    if not paper_df.empty:
        display_paper_df = paper_df.iloc[::-1].rename(columns={"quality_flag": "Flag"})
        st.dataframe(display_paper_df, use_container_width=True, hide_index=True)
    else:
        st.info("Még nincs rögzített paper bet (`data/live/paper_bets.csv`).")

    # --- Recent live_odds_log.csv viewer ---
    st.subheader("📜 Legutóbbi naplózott pillanatképek (utolsó 20 sor)")
    if LIVE_ODDS_LOG_PATH.exists():
        try:
            log_df = pd.read_csv(LIVE_ODDS_LOG_PATH)
            if not log_df.empty:
                st.dataframe(log_df.tail(20).iloc[::-1], use_container_width=True, hide_index=True)
            else:
                st.info("A naplófájl jelenleg üres.")
        except Exception as exc:
            st.error(f"Hiba a naplófájl beolvasásakor: {exc}")
    else:
        st.info("Még nincs naplózott pillanatkép (`data/live/live_odds_log.csv`).")

    # --- Auto-refresh loop ---
    if auto_refresh:
        time.sleep(25)
        st.rerun()


if __name__ == "__main__":
    main()
