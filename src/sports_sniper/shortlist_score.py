"""Small prospective shortlist: fixed inference and eligibility, never wager placement."""
from __future__ import annotations

import math
import numpy as np

ARMS = ("consensus", "blend25", "logistic005")
MARKETS = ("player_points", "player_assists")
FEATURES = ("consensus_logit", "book_logit", "model_logit", "model_present", "line", "minutes_to_start", "over_decimal", "under_decimal")
PRICING = dict(devig_method="power", reference_weights={"pinnacle":3.0}, sharp_books=["pinnacle"],
               max_quote_age_seconds=300, max_book_skew_seconds=180, closing_window_minutes=22.0, bet_books=["fanduel"])
RULES = dict(sport="nba", book="fanduel", markets=list(MARKETS), arms=list(ARMS), min_ev=0.04,
             selection_minutes_before_start=[15, 45], max_quote_age_seconds=300,
             max_check_delay_seconds=300, max_forecast_age_hours=6, max_public_requests=16,
             public_runtime_seconds=90, state="co", hypothetical_stake=1.0,
             min_days=21, min_games=20, min_checked_exact_closes=50,
             min_exact_close_coverage=0.90, min_check_coverage=0.90, min_available_fraction=0.80,
             monthly_cost=30.0, betting_authorized=False, account_checks_required=True,
             forecast_version="nba-props-v2-availability",
             forecast_policy="daily refits under the pinned production recipe; saved input and fit digest per decision",
             forecast_timing="independently observed by this experiment before the offer; source timestamp alone is insufficient",
             unit="first qualifying offer per player-game-market; no later replacement",
             missing_model_policy="retain control and missing challenger probability; never backfill")


def logit(p):
    p = min(1-1e-5, max(1e-5, float(p)))
    return math.log(p/(1-p))


def sigmoid(x):
    return 1/(1+math.exp(-max(-700, min(700, float(x)))))


def probabilities(offer, artifacts):
    market = float(offer["consensus_probability"])
    raw = offer.get("model_probability")
    if raw is None or not math.isfinite(float(raw)) or not 0 <= raw <= 1:
        return dict(consensus=market, blend25=None, logistic005=None)
    values = np.asarray([logit(market), logit(offer["book_probability"]), logit(raw), 1.0, offer["line"],
                         offer["minutes_to_start"], offer["over_decimal"], offer["under_decimal"]], dtype=float)
    a = artifacts[offer["market"]]
    values = np.where(np.isfinite(values), values, a["medians"])
    z = (values-np.asarray(a["mean"])) / np.asarray(a["scale"])
    initial = sigmoid(float(z @ np.asarray(a["coefficient"]))+a["intercept"])
    calibrated = sigmoid(a["calibration_intercept"]+a["calibration_coefficient"]*logit(initial))
    return dict(consensus=market, blend25=0.75*market+0.25*float(raw), logistic005=calibrated)


def decisions(offer, artifacts):
    out = {}
    for arm, p in probabilities(offer, artifacts).items():
        if p is None:
            out[arm] = dict(probability_over=None, selected=False, reason="missing_verified_forecast", side=None, ev=None)
            continue
        over, under = p*offer["over_decimal"]-1, (1-p)*offer["under_decimal"]-1
        side = "over" if over >= under else "under"
        out[arm] = dict(probability_over=p, side=side, probability=p if side=="over" else 1-p,
                        ev=max(over,under), selected=max(over,under)>=RULES["min_ev"],
                        reason="selected" if max(over,under)>=RULES["min_ev"] else "below_fixed_ev_threshold")
    return out
