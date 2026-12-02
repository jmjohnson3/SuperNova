"""Shared dashboard reads without the Streamlit runtime or cache decorators."""
import pandas as pd
from sqlalchemy import select, func
from sports_sniper import db

def opportunity_query(since, source, books=()):
    table = db.OpportunityRow.__table__
    # Bound the time slice before ranking. Otherwise SQLite can scan the entire historical
    # identity index to avoid sorting, even when an observation-time index exists.
    recent = select(*table.c).where(table.c.observed_at >= since).cte('recent').prefix_with('MATERIALIZED')
    ranked = select(*recent.c, func.row_number().over(
        partition_by=[recent.c[c] for c in db.BET], order_by=(recent.c.observed_at.desc(), recent.c.id.desc())
    ).label('_position')).subquery()
    query = select(*[ranked.c[c.name] for c in table.c], db.EventSeen.last_observed_at.label('_event_seen')).outerjoin(
        db.EventSeen, db.EventSeen.event_id == ranked.c.event_id).where(ranked.c._position == 1, ranked.c.data_source == source)
    if books:
        query = query.where(ranked.c.book.in_(books))
    return query.order_by(ranked.c.observed_at, ranked.c.id)

def read_opportunities(engine, since, source, books=()):
    with engine.connect() as conn:
        frame = pd.read_sql(opportunity_query(since, source, books), conn)
    frame = db.utc(frame, ['commence_time', 'observed_at', 'last_update', '_event_seen'])
    # Empty SQL results have object dtypes; an empty object mask makes pandas select
    # columns instead of rows, dropping the schema on quiet slates/source changes.
    for column in ('has_sharp', 'is_longshot', 'is_best_price'):
        frame[column] = frame[column].astype(bool)
    frame['superseded'] = frame._event_seen.notna() & (frame.observed_at < frame._event_seen)
    return frame.drop(columns=['_event_seen'])

def availability(frame, now, maximum_age_minutes):
    """Always re-evaluate expiration after a cache hit. Never stamp cached quotes with `now`."""
    frame = frame.copy()
    age = (now-frame.observed_at).dt.total_seconds()/60
    frame['available'] = ~frame.superseded & (frame.commence_time > now) & (age <= maximum_age_minutes)
    return frame

def read_paper_bets(engine, limit=None):
    table = db.PaperBet.__table__
    chosen = select(*table.c).order_by(table.c.created_at.desc(), table.c.id.desc())
    if limit is not None:
        chosen = chosen.limit(limit)
    chosen = chosen.subquery()
    columns = [chosen.c[c.name] for c in table.c if c.name != 'link']
    query = select(*columns, func.coalesce(chosen.c.link, db.OpportunityRow.link).label('link')).outerjoin(
        db.OpportunityRow, db.OpportunityRow.id == chosen.c.opportunity_id).order_by(chosen.c.created_at.desc(), chosen.c.id.desc())
    with engine.connect() as conn:
        frame = pd.read_sql(query, conn)
    return db.utc(frame, ['created_at', 'commence_time', 'price_observed_at', 'settled_at', 'closing_observed_at'])

def read_prices(engine, since, upcoming_after=None, sport=None, latest_groups=()):
    """Filter in SQL; optional last observation per event/book/player/market for forecasts."""
    table = db.PriceRow.__table__
    query = select(*table.c).where(table.c.observed_at >= since)
    if upcoming_after is not None:
        query = query.where(table.c.commence_time > upcoming_after)
    if sport is not None:
        query = query.where(table.c.sport == sport)
    # ORDER BY the primary key can make SQLite scan the entire price archive,
    # ignoring the observation-time index. Materialize the bounded slice first.
    recent = query.cte('recent_prices').prefix_with('MATERIALIZED')
    query = select(*recent.c)
    if latest_groups:
        # Keep every side and alternate at the newest group observation, not just one row.
        query = query.add_columns(func.max(recent.c.observed_at).over(
            partition_by=[recent.c[c] for c in latest_groups]).label('_latest')).subquery()
        query = select(*[query.c[c.name] for c in table.c]).where(query.c.observed_at == query.c._latest)
        query = query.order_by(query.selected_columns.id)
    else:
        query = query.order_by(recent.c.id)
    with engine.connect() as conn:
        frame = pd.read_sql(query, conn)
    return db.utc(frame, ['commence_time', 'observed_at', 'last_update'])
