"""The day's saved player props, independent of strategy eligibility. Read-only."""
from datetime import datetime, time, timedelta, timezone
import math
from zoneinfo import ZoneInfo

from sqlalchemy import select, func, or_
from sqlalchemy.orm import Session

from sports_sniper import db, odds_math
from sports_sniper.consensus import consensus_for
from sports_sniper.markets import market_label
from sports_sniper.normalize import Quote
from sports_sniper.opportunities import describe

DAY_ZONE = ZoneInfo('America/Denver')


def day_bounds(now):
    day = now.astimezone(DAY_ZONE).date()
    start = datetime.combine(day, time(), DAY_ZONE)
    return day, start.astimezone(timezone.utc), (start+timedelta(days=1)).astimezone(timezone.utc)


def books(settings):
    return list(dict.fromkeys(['fanduel', 'draftkings', *settings.bet_books]))


def price_rows(engine, now):
    """Latest exact selection for today's events; retain disappeared selections as history."""
    _, start, end = day_bounds(now)
    p = db.PriceRow.__table__
    recent = select(*p.c).join(db.Scan, db.Scan.id==p.c.scan_id).where(
        db.Scan.source!='sample', p.c.sport.in_(('nba','nfl','mlb')),
        p.c.commence_time>=start, p.c.commence_time<end, p.c.observed_at<=now,
        or_(*[p.c.market.startswith(prefix, autoescape=True) for prefix in ('player_','batter_','pitcher_')])
    ).cte('day_prices').prefix_with('MATERIALIZED')
    ranked = select(*recent.c, func.row_number().over(
        partition_by=[recent.c[k] for k in ('sport','event_id','book','player_key','market','line_key','side')],
        order_by=(recent.c.observed_at.desc(), recent.c.id.desc())).label('_rank')).subquery()
    query = select(*[ranked.c[c.name] for c in p.c], db.EventSeen.last_observed_at.label('_event_seen')).outerjoin(
        db.EventSeen, db.EventSeen.event_id==ranked.c.event_id).where(ranked.c._rank==1)
    with Session(engine) as session:
        rows = [dict(row) for row in session.execute(query).mappings()]
    from .manual_prices import merge
    return merge(engine,now,rows)


def catalog(engine, settings, now):
    targets = books(settings)
    source_rows, current = {}, {}
    for row in price_rows(engine, now):
        if row['side'] not in ('over','under','yes','no') or not row['player_key'] or not row['player']:
            continue
        line = row['line']
        if line is not None and (not math.isfinite(line) or line<0): continue
        if row['side'] in ('over','under') and line is None: continue
        try: decimal = odds_math.american_to_decimal(row['price'])
        except (ValueError, TypeError): continue
        observed, updated, start = [db.as_utc(row[k]) for k in ('observed_at','last_update','commence_time')]
        if updated>now or updated>observed: continue
        seen = db.as_utc(row['_event_seen']) if row['_event_seen'] else None
        expires = min(start, updated+timedelta(seconds=settings.max_quote_age_seconds),
                      observed+timedelta(minutes=settings.fresh_minutes))
        live = now<expires and (seen is None or observed>=seen)
        key = (row['sport'],row['event_id'],row['player_key'],row['market'],line)
        q = Quote(**{k:row[k] for k in ('sport','event_id','event_name','book','market','player','player_key','line','side','price','link')},
                  decimal=decimal, commence_time=start, observed_at=observed, last_update=updated)
        identity = (key,q.book,q.side)
        source_rows[identity] = (q, expires, live,
            'Game started' if start<=now else 'Not in latest scan' if seen and observed<seen else 'Current price' if live else 'Needs fresh price')
        if live: current.setdefault(key,{}).setdefault(q.book,{})[q.side] = q
    legs = []
    from sports_sniper.parlay import STATS
    for (key, book, side), (q, expires, live, status) in source_rows.items():
        if book not in targets: continue
        reference, probability = None, None
        if live:
            # Both sides of each reference must be fresh, from the same event/line,
            # and near the target's update time. The target book is excluded.
            peers = {b:sides for b,sides in current.get(key,{}).items()
                     if all(abs((r.last_update-q.last_update).total_seconds())<=settings.max_book_skew_seconds
                            for r in sides.values())}
            reference = consensus_for(q,peers,method=settings.devig_method,weights=settings.reference_weights,
                sharp_books=tuple(settings.sharp_books),max_skew_seconds=settings.max_book_skew_seconds,
                uncertainty_floor=settings.uncertainty_floor,soft_only_multiplier=settings.soft_only_multiplier)
            if reference and (q.line is None or not float(q.line).is_integer()): probability=reference.probability
        note = ('No current reference probability for this saved price.' if not live else
                'No fresh paired reference prices for this exact line.' if reference is None else
                'Reference odds exclude pushes; an unconditional probability is unavailable at this integer line.' if probability is None else None)
        supported = (q.market.removesuffix('_alternate') in STATS.get(q.sport,{}).values()
                     and q.side in ('over','under') and q.line is not None and not float(q.line).is_integer())
        legs.append(dict(id=len(legs),sport=q.sport,event_id=q.event_id,event_name=q.event_name,commence_time=q.commence_time,
            book=book,player=q.player,player_key=q.player_key,market=q.market,market_label=market_label(q.market),line=q.line,
            side=side,selection_label=describe(side,q.line),price=q.price,decimal=q.decimal,link=q.link,
            probability=probability,probability_note=note,reference_books=list(reference.books) if reference else [],
            observed_at=q.observed_at,updated_at=q.last_update,expires_at=expires,current=live,price_status=status,
            team=None,model_prediction=None,model_probability=None,model_at=None,model_version=None,
            calculation_supported=supported))
    legs.sort(key=lambda r:(not r['current'], r['commence_time']<=now, r['commence_time'],r['sport'],r['player'],r['market'],
                           r['line'] if r['line'] is not None else -1,targets.index(r['book']),r['side']))
    for index,leg in enumerate(legs): leg['id']=index
    day,_,_ = day_bounds(now)
    return dict(legs=legs,books=targets,slate_date=day.isoformat(),slate_timezone=DAY_ZONE.key,
        current_count=sum(r['current'] for r in legs),coverage_note='All saved player-prop offers for this day. Markets the feed has not collected are unavailable here.')
