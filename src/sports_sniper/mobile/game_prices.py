"""Current manually collected game odds, beside (never replacing) forecast-time lines."""
import json
import math
from sports_sniper import db, odds_math
from sports_sniper.markets import book_label
from sports_sniper.normalize import parse_time
from .manual_prices import snapshots
from .parlay_slip import book_url


def rows(engine, settings, now):
    seen,result=set(),[]
    for snap in snapshots(engine,now,'lines'):
        key=(snap.sport,snap.event_id)
        if key in seen:continue
        seen.add(key);event=json.loads(snap.payload);observed=db.as_utc(snap.observed_at)
        tip=db.as_utc(snap.commence_time)
        for book in event.get('bookmakers') or []:
            if book.get('key') not in settings.bet_books:continue
            for market in book.get('markets') or []:
                if market.get('key') not in ('spreads','totals'):continue
                updated=parse_time(market.get('last_update') if market.get('last_update') is not None else book.get('last_update'))
                valid=updated is not None and updated<=observed
                current=valid and tip>now and 0<=(now-updated).total_seconds()<settings.max_quote_age_seconds
                for offer in market.get('outcomes') or []:
                    try:
                        odds_math.american_to_decimal(offer['price']);line=float(offer['point'])
                        if not math.isfinite(line):continue
                    except (KeyError,ValueError,TypeError):continue
                    result.append({'Sport':snap.sport.upper(),'Game':f"{event.get('away_team','?')} @ {event.get('home_team','?')}",
                        'Starts':tip.isoformat(),'Book':book_label(book['key']),'Market':market['key'].title(),
                        'Side':offer.get('name'),'Line':line,'Odds':f"{int(offer['price']):+d}",
                        'Quote updated':updated.isoformat() if valid else None,'Observed':observed.isoformat(),
                        'Status':'Current saved price' if current else 'Needs fresh price' if tip>now else 'Game started',
                        'Bet':book_url(offer.get('link'),book['key'],settings.link_state) if current else None})
    return result
