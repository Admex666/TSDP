"""Live match evaluator: name matching, Bayesian phase updating, edge & comeback detection."""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
import datetime as dt
import json
import math
from pathlib import Path
import re
import unicodedata
from typing import Any

from config import DATA_DIR, PROCESSED_DATA_DIR
from live.sofascore_live import PHASE_ORDER, SofaScoreEventState
from live.tippmix_live import TippmixMatchOdds, TippmixSetOdds

LIVE_DATA_DIR: Path = DATA_DIR / "live"
LIVE_ODDS_LOG_PATH: Path = LIVE_DATA_DIR / "live_odds_log.csv"
SET_ODDS_LOG_PATH: Path = LIVE_DATA_DIR / "set_odds_log.csv"
PRIORS_CACHE_PATH: Path = PROCESSED_DATA_DIR / "live_player_priors.json"
MODELS_CACHE_PATH: Path = PROCESSED_DATA_DIR / "live_inplay_models.json"

PHASE_PRIOR_WEIGHTS: dict[str, float] = {
    "tomegeles": 12.0,
    "setup": 8.0,
    "kiszallo": 6.0,
    "befejezes": 10.0,
}
PPR_PRIOR_VISITS: float = 15.0
DEFAULT_PRIOR_PPR: float = 82.0
DEFAULT_PRIOR_PHASE: float = 50.0


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def normalize_player_name(name: str) -> str:
    """Normalize player names across TippmixPro, SofaScore, and DartConnect."""
    text = unicodedata.normalize("NFKD", name or "")
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = text.strip().lower()
    # Handle "Surname, Firstname" format
    if "," in text:
        parts = [p.strip() for p in text.split(",") if p.strip()]
        if len(parts) == 2:
            text = f"{parts[1]} {parts[0]}"
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _names_match(name_a: str, name_b: str) -> bool:
    """Check whether two player names refer to the same player."""
    na = normalize_player_name(name_a)
    nb = normalize_player_name(name_b)
    if not na or not nb:
        return False
    if na == nb:
        return True
    ta = na.split()
    tb = nb.split()
    if not ta or not tb:
        return False
    # Exact token set match (handles "Luke Littler" vs "Littler Luke")
    if set(ta) == set(tb):
        return True
    # Initial + surname match ("L Littler" vs "Luke Littler")
    if ta[-1] == tb[-1] and len(ta[0]) >= 1 and len(tb[0]) >= 1 and ta[0][0] == tb[0][0]:
        return True
    # Surname + initial match ("Kist C." vs "Christian Kist")
    for short, other in ((ta, tb), (tb, ta)):
        if len(short) == 2 and len(short[1]) == 1 and len(other) >= 2:
            if short[0] == other[-1] and short[1] == other[0][0]:
                return True
    return False


@dataclass
class EvaluatedMatch:
    """Evaluated live or pre-match darts opportunity."""

    timestamp_utc: str
    event_id: int
    tournament: str
    home_player: str
    away_player: str
    is_live: bool
    home_sets: int
    away_sets: int
    home_legs: int
    away_legs: int
    total_legs_completed: int
    home_visits: int
    away_visits: int
    home_live_ppr: float
    away_live_ppr: float
    live_ppr_diff: float
    live_tomegeles_diff: float
    live_setup_diff: float
    live_kiszallo_diff: float
    live_befejezes_diff: float
    p_phase_home: float
    p_ppr_home: float
    home_odds: float | None
    away_odds: float | None
    edge_home: float | None
    edge_away: float | None
    best_side: str  # "HOME" | "AWAY" | "NONE"
    best_edge: float | None
    comeback_flag: str  # "" | "HOME: Balszerencsés tömegelő" | "AWAY: Balszerencsés tömegelő"
    home_prior_known: bool = True
    away_prior_known: bool = True


class LiveEvaluator:
    """Evaluates SofaScore match states + TippmixPro odds using cached priors & models."""

    def __init__(
        self,
        priors_path: Path = PRIORS_CACHE_PATH,
        models_path: Path = MODELS_CACHE_PATH,
    ) -> None:
        self.priors_path = priors_path
        self.models_path = models_path
        self.player_priors: dict[str, dict[str, float]] = {}
        self.inplay_models: dict[str, Any] = {}
        self._load_caches()

    def _load_caches(self) -> None:
        if self.priors_path.exists():
            try:
                raw = json.loads(self.priors_path.read_text(encoding="utf-8"))
                players = raw.get("players", raw) if isinstance(raw, dict) else {}
                for k, v in players.items():
                    if isinstance(v, dict):
                        self.player_priors[normalize_player_name(k)] = v
            except Exception:
                self.player_priors = {}

        if self.models_path.exists():
            try:
                self.inplay_models = json.loads(self.models_path.read_text(encoding="utf-8"))
            except Exception:
                self.inplay_models = {}

    @staticmethod
    def _pick_best_prior(candidates: list[dict[str, Any]]) -> dict[str, Any] | None:
        if not candidates:
            return None
        return max(
            candidates,
            key=lambda rec: (1 if rec.get("tier") == "pdc" else 0, int(rec.get("matches_played", 0) or 0)),
        )

    def _lookup_prior_record(self, player_name: str) -> dict[str, Any] | None:
        """Resolve a player prior by full name, multi-word surname, or abbreviated name."""
        norm = normalize_player_name(player_name)
        if not norm:
            return None

        # 1. Direct normalized key match ("cullen", "van gerwen", or full name if stored)
        if norm in self.player_priors:
            return self.player_priors[norm]

        tokens = norm.split()
        # 2. Full name -> surname suffix lookup ("Joe Cullen" -> "cullen", "Michael van Gerwen" -> "van gerwen")
        for start_idx in range(1, len(tokens)):
            suffix = " ".join(tokens[start_idx:])
            if suffix in self.player_priors:
                return self.player_priors[suffix]

        # 3. Surname + initial format ("Kist C." -> "kist", "van Veen G." -> "van veen")
        if len(tokens) >= 2 and len(tokens[-1]) == 1:
            prefix = " ".join(tokens[:-1])
            if prefix in self.player_priors:
                return self.player_priors[prefix]

        # 4. Fallback against full-name keys if present in cache, preferring PDC tier
        matches = [v for k, v in self.player_priors.items() if _names_match(norm, k)]
        return self._pick_best_prior(matches)

    def get_player_prior_with_status(self, player_name: str) -> tuple[dict[str, float], bool]:
        """Return ``(priors_dict, prior_found)`` for a player, with neutral fallback."""
        prior = self._lookup_prior_record(player_name)
        if prior is None:
            return (
                {
                    "ema_ppr": DEFAULT_PRIOR_PPR,
                    "ema_tomegeles": DEFAULT_PRIOR_PHASE,
                    "ema_setup": DEFAULT_PRIOR_PHASE,
                    "ema_kiszallo": DEFAULT_PRIOR_PHASE,
                    "ema_befejezes": DEFAULT_PRIOR_PHASE,
                },
                False,
            )
        return (
            {
                "ema_ppr": float(prior.get("ema_ppr", DEFAULT_PRIOR_PPR)),
                "ema_tomegeles": float(prior.get("ema_tomegeles", DEFAULT_PRIOR_PHASE)),
                "ema_setup": float(prior.get("ema_setup", DEFAULT_PRIOR_PHASE)),
                "ema_kiszallo": float(prior.get("ema_kiszallo", DEFAULT_PRIOR_PHASE)),
                "ema_befejezes": float(prior.get("ema_befejezes", DEFAULT_PRIOR_PHASE)),
            },
            True,
        )

    def get_player_prior(self, player_name: str) -> dict[str, float]:
        """Return pre-match EMA priors for a player, with neutral fallback."""
        prior, _ = self.get_player_prior_with_status(player_name)
        return prior

    def _predict_probs(
        self,
        leg_diff: int,
        set_diff: int,
        total_legs: int,
        ppr_diff: float,
        phase_diffs: dict[str, float],
    ) -> tuple[float, float]:
        """Predict ``(p_phase_home, p_ppr_home)`` using cached logistic models or fallback."""
        by_leg = (
            self.inplay_models.get("by_leg")
            or self.inplay_models.get("match_leg_models")
            or self.inplay_models.get("models")
            or {}
        )
        unified = self.inplay_models.get("unified")

        candidates: list[dict[str, Any]] = []
        if isinstance(by_leg, dict) and by_leg:
            bucket_key = str(max(1, min(8, total_legs)))
            bucket = by_leg.get(bucket_key) or by_leg.get("default")
            if isinstance(bucket, dict):
                candidates.append(bucket)
        if isinstance(unified, dict):
            candidates.append(unified)

        for bucket in candidates:
            p_phase = self._score_cached_logistic(
                bucket.get("state_phase_ppr") or bucket.get("state_phase"),
                leg_diff=leg_diff,
                total_legs=total_legs,
                ppr_diff=ppr_diff,
                phase_diffs=phase_diffs,
            )
            p_ppr = self._score_cached_logistic(
                bucket.get("state_ppr"),
                leg_diff=leg_diff,
                total_legs=total_legs,
                ppr_diff=ppr_diff,
                phase_diffs=phase_diffs,
            )
            if p_phase is not None and p_ppr is not None:
                return p_phase, p_ppr

        # Clamped calibrated logistic fallback (used only when no model cache is loaded)
        score_component = 0.55 * float(leg_diff) + 0.65 * float(set_diff)
        ppr_logit = max(-3.5, min(3.5, score_component + 0.055 * ppr_diff))
        phase_logit = max(
            -3.5,
            min(
                3.5,
                score_component
                + 0.032 * phase_diffs["tomegeles"]
                + 0.022 * phase_diffs["setup"]
                + 0.018 * phase_diffs["kiszallo"]
                + 0.020 * phase_diffs["befejezes"]
                + 0.020 * ppr_diff,
            ),
        )
        return _sigmoid(phase_logit), _sigmoid(ppr_logit)

    @staticmethod
    def _score_cached_logistic(
        model_spec: dict[str, Any] | None,
        leg_diff: int,
        ppr_diff: float,
        phase_diffs: dict[str, float],
        total_legs: int = 0,
    ) -> float | None:
        if not isinstance(model_spec, dict):
            return None
        features = model_spec.get("features")
        coefs = model_spec.get("coef")
        intercept = model_spec.get("intercept")
        if not isinstance(features, list) or not isinstance(coefs, list) or intercept is None:
            return None

        feat_map = {
            "leg_diff": float(leg_diff),
            "abs_leg_diff": float(abs(leg_diff)),
            "legs_played": float(max(0, total_legs)),
            "live_match_ppr_diff": float(ppr_diff),
            "live_tomegeles_diff": float(phase_diffs["tomegeles"]),
            "live_setup_diff": float(phase_diffs["setup"]),
            "live_kiszallo_diff": float(phase_diffs["kiszallo"]),
            "live_befejezes_diff": float(phase_diffs["befejezes"]),
        }
        means = model_spec.get("scaler_mean") or [0.0] * len(features)
        stds = model_spec.get("scaler_scale") or [1.0] * len(features)

        logit = float(intercept)
        for idx, fname in enumerate(features):
            val = feat_map.get(fname, 0.0)
            m = float(means[idx]) if idx < len(means) else 0.0
            s = float(stds[idx]) if idx < len(stds) and float(stds[idx]) > 1e-9 else 1.0
            logit += float(coefs[idx]) * ((val - m) / s)
        return _sigmoid(logit)

    def match_odds_to_event(
        self,
        event: SofaScoreEventState,
        tippmix_matches: list[TippmixMatchOdds],
    ) -> tuple[float | None, float | None]:
        """Find TippmixPro odds aligned with ``(event.home_player, event.away_player)``."""
        for tm in tippmix_matches:
            if _names_match(event.home_player, tm.home_player) and _names_match(event.away_player, tm.away_player):
                return tm.home_odds, tm.away_odds
            if _names_match(event.home_player, tm.away_player) and _names_match(event.away_player, tm.home_player):
                return tm.away_odds, tm.home_odds
        return None, None

    def evaluate_event(
        self,
        event: SofaScoreEventState,
        tippmix_matches: list[TippmixMatchOdds] | None = None,
    ) -> EvaluatedMatch:
        """Compute Bayesian live phase indices, probabilities, market edges, and comeback flag."""
        h_prior, home_prior_known = self.get_player_prior_with_status(event.home_player)
        a_prior, away_prior_known = self.get_player_prior_with_status(event.away_player)

        h_visits = event.home_stats.visits
        a_visits = event.away_stats.visits
        h_live_ppr = (
            PPR_PRIOR_VISITS * h_prior["ema_ppr"] + h_visits * event.home_stats.live_ppr
        ) / (PPR_PRIOR_VISITS + h_visits)
        a_live_ppr = (
            PPR_PRIOR_VISITS * a_prior["ema_ppr"] + a_visits * event.away_stats.live_ppr
        ) / (PPR_PRIOR_VISITS + a_visits)
        live_ppr_diff = h_live_ppr - a_live_ppr

        phase_diffs: dict[str, float] = {}
        for ph in PHASE_ORDER:
            w = PHASE_PRIOR_WEIGHTS[ph]
            h_n = event.home_stats.phase_counts[ph]
            h_s = event.home_stats.phase_sums[ph]
            a_n = event.away_stats.phase_counts[ph]
            a_s = event.away_stats.phase_sums[ph]
            h_val = (w * h_prior[f"ema_{ph}"] + h_s) / (w + h_n)
            a_val = (w * a_prior[f"ema_{ph}"] + a_s) / (w + a_n)
            phase_diffs[ph] = h_val - a_val

        leg_diff = event.home_legs - event.away_legs
        set_diff = event.home_sets - event.away_sets
        p_phase_home, p_ppr_home = self._predict_probs(
            leg_diff=leg_diff,
            set_diff=set_diff,
            total_legs=event.total_legs_completed,
            ppr_diff=live_ppr_diff,
            phase_diffs=phase_diffs,
        )

        home_odds, away_odds = self.match_odds_to_event(event, tippmix_matches or [])
        edge_home = (p_phase_home - (1.0 / home_odds)) if (home_odds and home_odds > 1.0) else None
        edge_away = ((1.0 - p_phase_home) - (1.0 / away_odds)) if (away_odds and away_odds > 1.0) else None

        best_side = "NONE"
        best_edge: float | None = None
        if edge_home is not None and edge_away is not None:
            if edge_home >= edge_away and edge_home > 0:
                best_side, best_edge = "HOME", edge_home
            elif edge_away > edge_home and edge_away > 0:
                best_side, best_edge = "AWAY", edge_away
        elif edge_home is not None and edge_home > 0:
            best_side, best_edge = "HOME", edge_home
        elif edge_away is not None and edge_away > 0:
            best_side, best_edge = "AWAY", edge_away

        # "Balszerencsés tömegelő": trailing by 1-2 legs while holding positive Tömegelés + Setup advantage
        scoring_setup_adv = phase_diffs["tomegeles"] + phase_diffs["setup"]
        comeback_flag = ""
        if -2 <= leg_diff <= -1 and scoring_setup_adv > 0.0:
            comeback_flag = "HOME: Balszerencsés tömegelő"
        elif 1 <= leg_diff <= 2 and scoring_setup_adv < 0.0:
            comeback_flag = "AWAY: Balszerencsés tömegelő"

        return EvaluatedMatch(
            timestamp_utc=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
            event_id=event.event_id,
            tournament=event.tournament,
            home_player=event.home_player,
            away_player=event.away_player,
            is_live=event.is_live,
            home_sets=event.home_sets,
            away_sets=event.away_sets,
            home_legs=event.home_legs,
            away_legs=event.away_legs,
            total_legs_completed=event.total_legs_completed,
            home_visits=h_visits,
            away_visits=a_visits,
            home_live_ppr=round(h_live_ppr, 2),
            away_live_ppr=round(a_live_ppr, 2),
            live_ppr_diff=round(live_ppr_diff, 2),
            live_tomegeles_diff=round(phase_diffs["tomegeles"], 2),
            live_setup_diff=round(phase_diffs["setup"], 2),
            live_kiszallo_diff=round(phase_diffs["kiszallo"], 2),
            live_befejezes_diff=round(phase_diffs["befejezes"], 2),
            p_phase_home=round(p_phase_home, 4),
            p_ppr_home=round(p_ppr_home, 4),
            home_odds=home_odds,
            away_odds=away_odds,
            edge_home=round(edge_home, 4) if edge_home is not None else None,
            edge_away=round(edge_away, 4) if edge_away is not None else None,
            best_side=best_side,
            best_edge=round(best_edge, 4) if best_edge is not None else None,
            comeback_flag=comeback_flag,
            home_prior_known=home_prior_known,
            away_prior_known=away_prior_known,
        )

    def evaluate_all(
        self,
        events: list[SofaScoreEventState],
        tippmix_matches: list[TippmixMatchOdds] | None = None,
    ) -> list[EvaluatedMatch]:
        """Evaluate a list of SofaScore events against TippmixPro odds."""
        return [self.evaluate_event(ev, tippmix_matches=tippmix_matches) for ev in events]


def append_live_log(
    evaluated: list[EvaluatedMatch],
    log_path: Path = LIVE_ODDS_LOG_PATH,
) -> int:
    """Append evaluated match snapshots to ``data/live/live_odds_log.csv``."""
    if not evaluated:
        return 0
    log_path.parent.mkdir(parents=True, exist_ok=True)
    file_exists = log_path.exists() and log_path.stat().st_size > 0
    rows = [asdict(item) for item in evaluated]
    fieldnames = list(rows[0].keys())

    if file_exists:
        with log_path.open("r", newline="", encoding="utf-8") as rf:
            existing_header = next(csv.reader(rf), [])
        if existing_header and existing_header != fieldnames:
            with log_path.open("r", newline="", encoding="utf-8") as rf:
                all_existing = list(csv.reader(rf))
            migrated = [fieldnames]
            for old_row in all_existing[1:]:
                row_map = dict(zip(existing_header, old_row))
                migrated.append([row_map.get(col, "") for col in fieldnames])
            with log_path.open("w", newline="", encoding="utf-8") as wf:
                csv.writer(wf).writerows(migrated)

    with log_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerows(rows)
    return len(rows)


def append_set_odds_log(
    set_odds: list[TippmixSetOdds],
    log_path: Path = SET_ODDS_LOG_PATH,
) -> int:
    """Append scraped TippmixPro set-winner odds to ``data/live/set_odds_log.csv``."""
    if not set_odds:
        return 0
    log_path.parent.mkdir(parents=True, exist_ok=True)
    file_exists = log_path.exists() and log_path.stat().st_size > 0
    rows = [asdict(item) for item in set_odds]
    fieldnames = list(rows[0].keys())

    with log_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerows(rows)
    return len(rows)
