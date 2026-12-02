"""Read-only, exact-line inputs for the model tournament. No paid API requests."""
from __future__ import annotations

from collections import Counter
from dataclasses import replace
from datetime import timedelta
import sqlite3

import pandas as pd
from sqlalchemy import create_engine

from sports_sniper import backtest, settlement
from sports_sniper.consensus import consensus_for
from sports_sniper.providers import models, results, saved_quotes


def readonly_engine(url):
    if not url.startswith("sqlite:///") or ":memory:" in url:
        raise ValueError("The tournament requires the saved SQLite database, opened read-only.")
    from pathlib import Path
    uri = Path(url.removeprefix("sqlite:///")).resolve().as_uri() + "?mode=ro"
    return create_engine("sqlite://", creator=lambda: sqlite3.connect(uri, uri=True))


def native_cutoffs(prices, dsn):
    """Require both teams and a unique native game; use the earliest known schedule."""
    import psycopg2
    conn = psycopg2.connect(dsn or saved_quotes.default_dsn(), options="-c timezone=UTC -c statement_timeout=20000")
    conn.set_session(readonly=True)
    out = {}
    try:
        with conn.cursor() as cur:
            cur.execute("""SELECT game_id, home_team, away_team, min(tip_utc)
                FROM nbaprops.game_projections GROUP BY game_id, home_team, away_team""")
            nba = cur.fetchall()
            cur.execute("SELECT game_id,home_team_abbr,away_team_abbr,start_ts_utc FROM raw.nfl_games")
            nfl = cur.fetchall()
        for event, g in prices.groupby("event_id", sort=False):
            row = g.iloc[0]
            if " @ " not in row.event_name:
                continue
            away, home = row.event_name.split(" @ ", 1)
            names = results.NBA_TEAMS if row.sport == "nba" else results.NFL_TEAMS
            aliases = {"BRO": "BKN", "OKL": "OKC", "NO": "NO", "LA": "LA"}
            h, a = names.get(home), names.get(away)
            matches = [(str(i), pd.Timestamp(t)) for i, nh, na, t in (nba if row.sport == "nba" else nfl)
                       if t is not None and h and a and aliases.get(nh, nh) == h and aliases.get(na, na) == a
                       and abs((pd.Timestamp(t) - row.commence_time).total_seconds()) <= 900]
            if len({i for i, _ in matches}) == 1:
                out[event] = min([t for _, t in matches] + list(g.commence_time))
    finally:
        conn.close()
    return out


def build_offers(prices, settings, cutoffs):
    """First valid paired offer per book/line; later observations are diagnostics only.

    Missing later quotes are UNKNOWN, not verified disappearances. Each side's own
    update time is checked. Latest family snapshot cannot be replaced by an older
    snapshot just because that older snapshot contains a more convenient line.
    """
    out, counts = [], Counter()
    for event, event_rows in prices.groupby("event_id", sort=False):
        cutoff = cutoffs.get(event)
        if cutoff is None:
            counts["events_without_unique_native_schedule"] += 1
            continue
        event_rows = event_rows[event_rows.observed_at < cutoff]
        family_looks = {m: sorted(g.observed_at.unique()) for m, g in event_rows.groupby("market")}
        quotes, conflicts = {}, set()
        for row in event_rows.itertuples(index=False):
            if not settlement.stat_names(row.sport, row.market):
                counts["unsupported_market_quotes"] += 1
                continue
            if pd.isna(row.line) or abs(float(row.line) % 1 - 0.5) > 1e-8:
                counts["non_half_integer_quotes"] += 1
                continue
            age = (row.observed_at - row.last_update).total_seconds()
            if not 0 <= age <= settings.max_quote_age_seconds:
                counts["stale_or_future_quotes"] += 1
                continue
            q = replace(backtest._quote(row), commence_time=cutoff)
            key = (q.observed_at, q.market, q.player_key, q.line, q.book, q.side)
            if key in quotes and quotes[key].price != q.price:
                conflicts.add(key)
            quotes[key] = q
        counts["conflicting_quotes"] += len(conflicts)
        for key in conflicts:
            quotes.pop(key, None)
        # Remove incomplete or internally asynchronous pairs before consensus.
        pairs = {}
        for key, q in quotes.items():
            pairs.setdefault(key[:-1], {})[q.side] = q
        for key, sides in list(pairs.items()):
            if not {"over", "under"}.issubset(sides) or abs((sides["over"].last_update - sides["under"].last_update).total_seconds()) > settings.max_book_skew_seconds:
                del pairs[key]
        by_line = {}
        for (at, market, player, line, book), sides in pairs.items():
            by_line.setdefault((market, player, line), {}).setdefault(at, {})[book] = sides
        for (market, player, line), looks in by_line.items():
            for book in settings.bet_books:
                chosen = None
                for at in sorted(looks):
                    books = looks[at]
                    sides = books.get(book)
                    if sides is None:
                        continue
                    over = sides["over"]
                    refs = {b: s for b, s in books.items() if all(abs((q.last_update - over.last_update).total_seconds()) <= settings.max_book_skew_seconds for q in s.values())}
                    ref = consensus_for(over, refs, method=settings.devig_method, weights=settings.reference_weights,
                                        sharp_books=tuple(settings.sharp_books), max_skew_seconds=settings.max_book_skew_seconds)
                    if ref is None or not ref.has_sharp:
                        continue
                    chosen = dict(sport=over.sport, event_id=event, event_name=over.event_name, commence_time=cutoff,
                                  book=book, market=market, player=over.player, player_key=player, line=line,
                                  line_key=f"{line:g}", observed_at=at, over_decimal=over.decimal,
                                  under_decimal=sides["under"].decimal,
                                  book_probability=backtest.fair_probability(over, sides["under"], settings.devig_method),
                                  consensus_probability=ref.probability, reference_books=list(ref.books),
                                  reference_updated_at=min(q.last_update for b, s in refs.items() if b != book for q in s.values()),
                                  book_updated_at=min(q.last_update for q in sides.values()),
                                  delay_over_decimal=None, delay_under_decimal=None, delay_observed_at=None,
                                  close_probability=None, close_observed_at=None)
                    break
                if chosen is None:
                    continue
                later = [pd.Timestamp(t) for t in family_looks[market] if t > chosen["observed_at"]]
                if later and later[0] - chosen["observed_at"] <= timedelta(minutes=25):
                    sides = looks.get(later[0], {}).get(book)
                    if sides:
                        chosen.update(delay_over_decimal=sides["over"].decimal, delay_under_decimal=sides["under"].decimal,
                                      delay_observed_at=later[0])
                if later and cutoff - later[-1] <= timedelta(minutes=settings.closing_window_minutes):
                    books = looks.get(later[-1], {})
                    # A synthetic probe identifies the execution book; all reference
                    # probabilities still come from observed exact two-sided quotes.
                    probe = replace(over, observed_at=later[-1], last_update=later[-1])
                    refs = {b: s for b, s in books.items() if all(abs((q.last_update - probe.last_update).total_seconds()) <= settings.max_book_skew_seconds for q in s.values())}
                    close = consensus_for(probe, refs, method=settings.devig_method, weights=settings.reference_weights,
                                          sharp_books=tuple(settings.sharp_books), max_skew_seconds=settings.max_book_skew_seconds)
                    if close is not None and close.has_sharp:
                        chosen.update(close_probability=close.probability, close_observed_at=later[-1])
                out.append(chosen)
    return pd.DataFrame(out), dict(counts)


def load(settings):
    engine = readonly_engine(settings.database_url)
    try:
        prices = backtest.load_prices(engine)
    finally:
        engine.dispose()
    if prices.empty:
        return pd.DataFrame(), {"stored_quotes": 0}
    cutoffs = native_cutoffs(prices, settings.results_dsn)
    offers, exclusions = build_offers(prices, settings, cutoffs)
    if offers.empty:
        return offers, exclusions
    offers = backtest.grade(offers, settings)
    values, versions = models.over_probabilities(settings.results_dsn, offers)
    offers["model_probability"], offers["model_version"] = values, versions
    return offers, dict(exclusions, stored_quotes=len(prices), events=len(cutoffs), offers=len(offers),
                        model_covered=int(offers.model_probability.notna().sum()))
