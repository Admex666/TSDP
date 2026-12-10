"""Monte Carlo / Vectorized Leg & Match Simulator for 501 Darts.

Implements Phase 3 of ADR-002 (`knowledge/decisions/002_analysis_and_modeling_blueprint.md`):
- Vectorized 501 leg simulation (`simulate_legs`) using player scoring-bin and
  zone-based checkout profiles.
- Match-level Monte Carlo aggregation (`simulate_match`) supporting both
  `first_to_legs` and `best_of_sets` formats, computing win probabilities,
  handicaps, total-leg over/under lines, and expected 180s.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

BIN_ORDER: tuple[str, ...] = ("0", "1_59", "60_99", "100_139", "140_179", "180")

# Valid 3-dart scores in [140..177] (excludes impossible 163, 166, 169, 172, 173, 175, 176).
_VALID_140_177: np.ndarray = np.array(
    [s for s in range(140, 178) if s not in {163, 166, 169, 172, 173, 175, 176}],
    dtype=np.int32,
)

# Impossible 3-dart checkout totals in [101..170].
_BOGEY_NUMBERS: np.ndarray = np.array([159, 162, 163, 165, 166, 168, 169], dtype=np.int32)
_LEAVE_DOUBLES: np.ndarray = np.array([16, 20, 24, 32, 36, 40], dtype=np.int32)


@dataclass(frozen=True)
class PlayerProfile:
    """Normalized player scoring and checkout profile for leg simulation."""

    scoring_bins: dict[str, float]
    checkout_rate_le40: float
    checkout_rate_41_100: float
    checkout_rate_101_170: float
    stage_factor: float = 1.0


@dataclass(frozen=True)
class _CompiledProfile:
    """Pre-compiled NumPy-ready profile with normalized bin CDF."""

    bin_cdf: np.ndarray
    co_le40: float
    co_41_100: float
    co_101_170: float


def _get_field(obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _compile_profile(profile: PlayerProfile | dict[str, Any] | Any) -> _CompiledProfile:
    """Validate and compile a dict or attribute-based player profile."""
    raw_bins = _get_field(profile, "scoring_bins")
    if not isinstance(raw_bins, dict):
        raise ValueError("Profile must provide 'scoring_bins' as a dict.")

    stage_factor = float(_get_field(profile, "stage_factor", 1.0))
    if stage_factor <= 0.0:
        raise ValueError(f"stage_factor must be positive, got {stage_factor}.")

    weights = np.array(
        [max(0.0, float(raw_bins.get(k, 0.0))) for k in BIN_ORDER],
        dtype=np.float64,
    )
    if weights.sum() <= 0.0:
        raise ValueError("scoring_bins must have positive total weight.")

    if stage_factor != 1.0:
        # Smoothly tilt scoring distribution when stage_factor != 1.0.
        tilts = np.array(
            [1.0 / stage_factor, 1.0 / np.sqrt(stage_factor), 1.0, np.sqrt(stage_factor), stage_factor, stage_factor],
            dtype=np.float64,
        )
        weights = weights * tilts

    probs = weights / weights.sum()
    bin_cdf = np.cumsum(probs)
    bin_cdf[-1] = 1.0

    co_le40 = float(np.clip(float(_get_field(profile, "checkout_rate_le40")) * stage_factor, 0.01, 0.99))
    co_41_100 = float(np.clip(float(_get_field(profile, "checkout_rate_41_100")) * stage_factor, 0.005, 0.99))
    co_101_170 = float(np.clip(float(_get_field(profile, "checkout_rate_101_170")) * stage_factor, 0.001, 0.99))

    return _CompiledProfile(
        bin_cdf=bin_cdf,
        co_le40=co_le40,
        co_41_100=co_41_100,
        co_101_170=co_101_170,
    )


def profile_from_ppr(ppr: float) -> dict[str, Any]:
    """Build a realistic player profile dictionary from a 3-dart average (PPR).

    Higher PPR monotonically shifts scoring mass toward 100+/140+/180 bins
    and improves zone-based checkout rates.
    """
    t = float(np.clip((ppr - 50.0) / 60.0, 0.0, 1.0))

    raw = {
        "0": 0.03 * (1.0 - t) + 0.003 * t,
        "1_59": 0.55 * (1.0 - t) + 0.12 * t,
        "60_99": 0.30 * (1.0 - t) + 0.31 * t,
        "100_139": 0.10 * (1.0 - t) + 0.35 * t,
        "140_179": 0.018 * (1.0 - t) + 0.165 * t,
        "180": 0.002 * (1.0 - t) + 0.052 * t,
    }
    total = sum(raw.values())
    scoring_bins = {k: v / total for k, v in raw.items()}

    return {
        "scoring_bins": scoring_bins,
        "checkout_rate_le40": float(0.22 + 0.33 * t),
        "checkout_rate_41_100": float(0.10 + 0.24 * t),
        "checkout_rate_101_170": float(0.02 + 0.11 * t),
        "stage_factor": 1.0,
    }


def _sample_scoring_visits(bin_cdf: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    """Sample `n` 3-dart scores (>170 phase) from compiled bin CDF."""
    bins = np.searchsorted(bin_cdf, rng.random(n), side="right")
    bins = np.minimum(bins, 5)
    scores = np.zeros(n, dtype=np.int32)

    mask_1_59 = bins == 1
    if mask_1_59.any():
        scores[mask_1_59] = rng.integers(20, 60, size=int(mask_1_59.sum()), dtype=np.int32)

    mask_60_99 = bins == 2
    if mask_60_99.any():
        scores[mask_60_99] = rng.integers(60, 100, size=int(mask_60_99.sum()), dtype=np.int32)

    mask_100_139 = bins == 3
    if mask_100_139.any():
        scores[mask_100_139] = rng.integers(100, 140, size=int(mask_100_139.sum()), dtype=np.int32)

    mask_140_179 = bins == 4
    if mask_140_179.any():
        idx_140 = rng.integers(0, len(_VALID_140_177), size=int(mask_140_179.sum()))
        scores[mask_140_179] = _VALID_140_177[idx_140]

    mask_180 = bins == 5
    if mask_180.any():
        scores[mask_180] = 180

    return scores


def _simulate_player_turn(
    rem: np.ndarray,
    active: np.ndarray,
    prof: _CompiledProfile,
    player_darts: np.ndarray,
    player_180s: np.ndarray,
    winner_darts: np.ndarray,
    won_mask: np.ndarray,
    rng: np.random.Generator,
) -> None:
    """Simulate one 3-dart visit for all currently active legs."""
    idx = np.flatnonzero(active)
    if len(idx) == 0:
        return

    r = rem[idx]
    scoring_mask = r > 170
    co_mask = ~scoring_mask

    # --- Scoring phase (remaining > 170) ---
    if scoring_mask.any():
        s_idx = idx[scoring_mask]
        scores = _sample_scoring_visits(prof.bin_cdf, len(s_idx), rng)
        player_180s[s_idx] += (scores == 180).astype(np.int32)
        player_darts[s_idx] += 3

        # Cannot finish from >170 in one visit; remaining - score <= 1 is a bust.
        new_r = r[scoring_mask] - scores
        valid = new_r >= 2
        rem[s_idx[valid]] = new_r[valid]

    # --- Checkout phase (remaining <= 170) ---
    if co_mask.any():
        c_idx = idx[co_mask]
        rc = r[co_mask]

        p_co = np.empty(len(rc), dtype=np.float64)
        le40 = rc <= 40
        mid = (rc >= 41) & (rc <= 100)
        high = rc >= 101

        p_co[le40] = prof.co_le40
        p_co[mid] = prof.co_41_100
        p_co[high] = prof.co_101_170
        # Bogey numbers cannot be checked out in 3 darts.
        if high.any():
            p_co[np.isin(rc, _BOGEY_NUMBERS)] = 0.0

        hit = rng.random(len(rc)) < p_co

        if hit.any():
            h_idx = c_idx[hit]
            rh = rc[hit]
            win_d = np.full(len(rh), 3, dtype=np.int32)

            h_le40 = rh <= 40
            if h_le40.any():
                u_d = rng.random(int(h_le40.sum()))
                d_le40 = np.where(u_d < 0.45, 1, np.where(u_d < 0.80, 2, 3)).astype(np.int32)
                win_d[h_le40] = d_le40

            h_mid = (rh >= 41) & (rh <= 100)
            if h_mid.any():
                u_d = rng.random(int(h_mid.sum()))
                win_d[h_mid] = np.where(u_d < 0.55, 2, 3).astype(np.int32)

            player_darts[h_idx] += win_d
            winner_darts[h_idx] = player_darts[h_idx]
            rem[h_idx] = 0
            active[h_idx] = False
            won_mask[h_idx] = True

        miss = ~hit
        if miss.any():
            m_idx = c_idx[miss]
            rm = rc[miss]
            player_darts[m_idx] += 3
            new_rm = rm.copy()

            m_high = rm >= 101
            if m_high.any():
                n_mh = int(m_high.sum())
                setup = rng.integers(57, 101, size=n_mh, dtype=np.int32)
                cand = rm[m_high] - setup
                fallback = _LEAVE_DOUBLES[rng.integers(0, len(_LEAVE_DOUBLES), size=n_mh)]
                new_rm[m_high] = np.where(cand >= 2, cand, fallback)

            m_mid = (rm >= 41) & (rm <= 100)
            if m_mid.any():
                n_mm = int(m_mid.sum())
                setup = rng.integers(20, 61, size=n_mm, dtype=np.int32)
                cand = rm[m_mid] - setup
                fallback = _LEAVE_DOUBLES[rng.integers(0, len(_LEAVE_DOUBLES), size=n_mm)]
                new_rm[m_mid] = np.where((cand >= 2) & (cand <= 40), cand, fallback)

            m_le40 = rm <= 40
            if m_le40.any():
                rm_low = rm[m_le40]
                halve = rng.random(len(rm_low)) < 0.5
                reduced = np.where(rm_low % 2 == 0, np.maximum(2, rm_low // 2), np.maximum(2, rm_low - 1))
                new_rm[m_le40] = np.where(halve, reduced, rm_low)

            rem[m_idx] = new_rm


def simulate_legs(
    profile_a: PlayerProfile | dict[str, Any] | Any,
    profile_b: PlayerProfile | dict[str, Any] | Any,
    n_legs: int = 10_000,
    starter: int = 0,
    rng: np.random.Generator | None = None,
) -> dict[str, float]:
    """Simulate `n_legs` of 501 double-out between player A and player B.

    Args:
        profile_a: Player A profile (dict or attribute object).
        profile_b: Player B profile (dict or attribute object).
        n_legs: Number of independent legs to simulate.
        starter: 0 if player A throws first, 1 if player B throws first.
        rng: Optional NumPy Generator for reproducibility.

    Returns:
        Dictionary with `win_prob_a`, `mean_darts_per_leg`,
        `expected_180s_per_leg_a`, and `expected_180s_per_leg_b`.
    """
    if n_legs <= 0:
        raise ValueError(f"n_legs must be positive, got {n_legs}.")
    if starter not in (0, 1):
        raise ValueError(f"starter must be 0 or 1, got {starter}.")

    if rng is None:
        rng = np.random.default_rng()

    prof_a = _compile_profile(profile_a)
    prof_b = _compile_profile(profile_b)

    rem_a = np.full(n_legs, 501, dtype=np.int32)
    rem_b = np.full(n_legs, 501, dtype=np.int32)
    active = np.ones(n_legs, dtype=bool)

    darts_a = np.zeros(n_legs, dtype=np.int32)
    darts_b = np.zeros(n_legs, dtype=np.int32)
    winner_darts = np.zeros(n_legs, dtype=np.int32)
    won_a = np.zeros(n_legs, dtype=bool)
    won_b = np.zeros(n_legs, dtype=bool)
    count_180_a = np.zeros(n_legs, dtype=np.int32)
    count_180_b = np.zeros(n_legs, dtype=np.int32)

    turn_order = (0, 1) if starter == 0 else (1, 0)
    max_visits = 60

    for _ in range(max_visits):
        if not active.any():
            break
        for player in turn_order:
            if not active.any():
                break
            if player == 0:
                _simulate_player_turn(rem_a, active, prof_a, darts_a, count_180_a, winner_darts, won_a, rng)
            else:
                _simulate_player_turn(rem_b, active, prof_b, darts_b, count_180_b, winner_darts, won_b, rng)

    # Fallback if any pathological low-checkout leg exceeded max_visits
    if active.any():
        rem_tied = rem_a[active] <= rem_b[active]
        act_idx = np.flatnonzero(active)
        won_a[act_idx[rem_tied]] = True
        won_b[act_idx[~rem_tied]] = True
        winner_darts[act_idx] = np.where(rem_tied, darts_a[act_idx], darts_b[act_idx])

    return {
        "win_prob_a": float(won_a.mean()),
        "mean_darts_per_leg": float(winner_darts.mean()),
        "expected_180s_per_leg_a": float(count_180_a.mean()),
        "expected_180s_per_leg_b": float(count_180_b.mean()),
    }


def _simulate_first_to_legs_mc(
    p_hold_a: float,
    p_hold_b: float,
    target: int,
    n_matches: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized Monte Carlo for 'first to `target` legs' format."""
    max_legs = 2 * target - 1
    first_starter = rng.integers(0, 2, size=n_matches, dtype=np.int32)

    leg_indices = np.arange(max_legs, dtype=np.int32)[None, :]
    starters = (first_starter[:, None] + leg_indices) % 2
    p_a_wins = np.where(starters == 0, p_hold_a, 1.0 - p_hold_b)

    a_wins_leg = rng.random((n_matches, max_legs)) < p_a_wins
    cum_a = np.cumsum(a_wins_leg, axis=1)
    cum_b = np.cumsum(~a_wins_leg, axis=1)

    finished = (cum_a >= target) | (cum_b >= target)
    end_idx = np.argmax(finished, axis=1)
    row_idx = np.arange(n_matches)

    score_a = cum_a[row_idx, end_idx]
    score_b = cum_b[row_idx, end_idx]
    total_legs = end_idx + 1
    return score_a, score_b, total_legs


def _simulate_best_of_sets_mc(
    p_hold_a: float,
    p_hold_b: float,
    total_sets: int,
    legs_per_set: int,
    n_matches: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized Monte Carlo for 'best of `total_sets` sets' (first to `legs_per_set` per set)."""
    sets_to_win = total_sets // 2 + 1
    first_starter = rng.integers(0, 2, size=n_matches, dtype=np.int32)

    sets_a = np.zeros(n_matches, dtype=np.int32)
    sets_b = np.zeros(n_matches, dtype=np.int32)
    total_legs = np.zeros(n_matches, dtype=np.int32)

    max_legs_in_set = 2 * legs_per_set - 1
    leg_indices = np.arange(max_legs_in_set, dtype=np.int32)[None, :]

    for set_idx in range(total_sets):
        active = (sets_a < sets_to_win) & (sets_b < sets_to_win)
        if not active.any():
            break

        act_idx = np.flatnonzero(active)
        n_act = len(act_idx)
        set_starter = (first_starter[act_idx] + set_idx) % 2
        starters = (set_starter[:, None] + leg_indices) % 2
        p_a_wins = np.where(starters == 0, p_hold_a, 1.0 - p_hold_b)

        a_wins_leg = rng.random((n_act, max_legs_in_set)) < p_a_wins
        cum_a = np.cumsum(a_wins_leg, axis=1)
        cum_b = np.cumsum(~a_wins_leg, axis=1)

        finished = (cum_a >= legs_per_set) | (cum_b >= legs_per_set)
        end_idx = np.argmax(finished, axis=1)
        row_idx = np.arange(n_act)

        a_set_legs = cum_a[row_idx, end_idx]
        sets_a[act_idx] += (a_set_legs == legs_per_set).astype(np.int32)
        sets_b[act_idx] += (a_set_legs < legs_per_set).astype(np.int32)
        total_legs[act_idx] += end_idx + 1

    return sets_a, sets_b, total_legs


def simulate_match(
    profile_a: PlayerProfile | dict[str, Any] | Any,
    profile_b: PlayerProfile | dict[str, Any] | Any,
    format_type: str = "first_to_legs",
    target: int = 10,
    legs_per_set: int = 3,
    n_legs_sim: int = 10_000,
    n_matches_mc: int = 20_000,
    seed: int = 42,
) -> dict[str, Any]:
    """Simulate a full match between Home (A) and Away (B).

    Args:
        profile_a: Home player profile.
        profile_b: Away player profile.
        format_type: `"first_to_legs"` or `"best_of_sets"`.
        target: Legs needed to win (`first_to_legs`) or total max sets (`best_of_sets`, e.g. 3 or 7).
        legs_per_set: Legs needed to win a set in `best_of_sets` mode (default 3).
        n_legs_sim: Legs simulated per throw direction for `p_hold` estimation.
        n_matches_mc: Number of Monte Carlo match simulations.
        seed: Random seed for reproducibility.

    Returns:
        Dictionary containing `p_hold_a`, `p_hold_b`, `p_home_win`, `p_away_win`,
        `handicap_probs`, `expected_total_legs`, `total_legs_ou`, and `expected_180s`.
    """
    if format_type not in ("first_to_legs", "best_of_sets"):
        raise ValueError(f"Unsupported format_type: {format_type!r}")
    if target <= 0:
        raise ValueError(f"target must be positive, got {target}.")
    if legs_per_set <= 0:
        raise ValueError(f"legs_per_set must be positive, got {legs_per_set}.")
    if n_matches_mc <= 0:
        raise ValueError(f"n_matches_mc must be positive, got {n_matches_mc}.")

    # Use Common Random Numbers (CRN) across starter=0 and starter=1 to minimize
    # Monte Carlo variance in (p_hold_a - p_hold_b) and preserve exact symmetry.
    res_a_start = simulate_legs(
        profile_a, profile_b, n_legs=n_legs_sim, starter=0, rng=np.random.default_rng(seed)
    )
    res_b_start = simulate_legs(
        profile_a, profile_b, n_legs=n_legs_sim, starter=1, rng=np.random.default_rng(seed)
    )
    rng = np.random.default_rng(seed + 1)

    p_hold_a = res_a_start["win_prob_a"]
    p_hold_b = 1.0 - res_b_start["win_prob_a"]

    if format_type == "first_to_legs":
        score_a, score_b, total_legs = _simulate_first_to_legs_mc(
            p_hold_a, p_hold_b, target=target, n_matches=n_matches_mc, rng=rng
        )
    else:
        score_a, score_b, total_legs = _simulate_best_of_sets_mc(
            p_hold_a, p_hold_b, total_sets=target, legs_per_set=legs_per_set, n_matches=n_matches_mc, rng=rng
        )

    margin = score_a - score_b
    p_home_win = float((score_a > score_b).mean())
    p_away_win = float((score_b > score_a).mean())

    handicap_probs = {
        "home_-1.5": float((margin > 1.5).mean()),
        "home_-2.5": float((margin > 2.5).mean()),
        "away_-1.5": float((margin < -1.5).mean()),
        "away_-2.5": float((margin < -2.5).mean()),
    }

    expected_total_legs = float(total_legs.mean())

    ou_lines = sorted({4.5, 7.5, 9.5, 12.5, 15.5, 17.5, float(int(round(expected_total_legs))) - 0.5})
    total_legs_ou = {
        f"over_{line:.1f}": float((total_legs > line).mean())
        for line in ou_lines
        if line > 0.0
    }

    avg_180s_per_leg = 0.5 * (
        res_a_start["expected_180s_per_leg_a"]
        + res_a_start["expected_180s_per_leg_b"]
        + res_b_start["expected_180s_per_leg_a"]
        + res_b_start["expected_180s_per_leg_b"]
    )
    expected_180s = float(expected_total_legs * avg_180s_per_leg)

    return {
        "p_hold_a": float(p_hold_a),
        "p_hold_b": float(p_hold_b),
        "p_home_win": p_home_win,
        "p_away_win": p_away_win,
        "handicap_probs": handicap_probs,
        "expected_total_legs": expected_total_legs,
        "total_legs_ou": total_legs_ou,
        "expected_180s": expected_180s,
    }
