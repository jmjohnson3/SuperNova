"""Display-only forecasts and selection-preserving sportsbook handoff."""
import math
from urllib.parse import parse_qs, urlsplit

import numpy as np
import pandas as pd

from sports_sniper import parlay_legs
from sports_sniper.markets import book_label, market_label

BOOK_DOMAINS = {'fanduel': ('fanduel.com',), 'draftkings': ('draftkings.com',),
    'espnbet': ('espnbet.com', 'thescore.bet'), 'betmgm': ('betmgm.com',),
    'fanatics': ('fanatics.com',), 'betrivers': ('betrivers.com',)}


def number(value):
    try:
        result = float(value)
        return result if math.isfinite(result) else None
    except (TypeError, ValueError):
        return None


def forecast(props, leg, now):
    empty = dict(model_prediction=None, model_probability=None, model_at=None, model_version=None)
    if leg.get('line') is None or leg.get('side') not in ('over','under'):
        return empty
    if props is None or props.empty:
        return empty
    required = {'sport', 'player_key', 'market', 'start', 'made_at', 'projection'}
    if not required.issubset(props.columns):
        return empty
    tip = pd.Timestamp(leg['commence_time'])
    found = props[(props.sport == leg['sport']) & (props.player_key == leg['player_key']) &
        (props.market == leg['market'].removesuffix('_alternate'))].copy()
    if found.empty:
        return empty
    starts = pd.to_datetime(found.start, utc=True, errors='coerce')
    made = pd.to_datetime(found.made_at, utc=True, errors='coerce')
    found = found[(abs(starts-tip) <= pd.Timedelta(seconds=60)) & (made <= now) & (made < tip)]
    if leg.get('team') and 'team' in found:
        found = found[found.team == leg['team']]
    if found.empty:
        return empty
    row = found.sort_values('made_at', ascending=False).iloc[0]
    # Prefer the independent stat forecast where an NFL line-anchored value also exists.
    projected = number(row.get('raw')) if leg['sport'] == 'nfl' else None
    projected = projected if projected is not None else number(row.get('projection'))
    if projected is not None and projected < 0: projected = None
    probability = None
    if leg['sport'] == 'nba':
        mu, a, b = (number(row.get(k)) for k in ('projection', 'disp_a', 'disp_b'))
        if all(x is not None and x >= 0 for x in (mu, a, b)) and a > 0:
            from nba_props.model import p_over
            # On an integer line an under must exclude a push.
            threshold = leg['line'] if leg['side'] == 'over' else math.ceil(leg['line'])-1
            over = float(p_over(np.array([mu]), np.array([threshold]), a, b)[0])
            probability = over if leg['side'] == 'over' else 1-over
    elif number(row.get('line')) == leg['line']:
        over = number(row.get('model_over'))
        if over is not None:
            if leg['side'] == 'over': probability = over
            elif not float(leg['line']).is_integer(): probability = 1-over
    if probability is not None and not 0 <= probability <= 1:
        probability = None
    return dict(model_prediction=projected, model_probability=probability,
        model_at=row.made_at, model_version=row.get('model'))


def book_url(value, book, state):
    if not isinstance(value, str): return None
    value = value.replace('{state}', state.lower())
    try:
        u = urlsplit(value)
        domains = BOOK_DOMAINS.get(book, ())
        if (u.scheme != 'https' or u.username or u.password or u.port is not None or
                not any(u.hostname == host or (u.hostname or '').endswith('.'+host) for host in domains)):
            return None
    except ValueError:
        return None
    return value


def handoff(legs, state):
    book = legs[0]['book']
    links = [book_url(leg.get('link'), book, state) for leg in legs]
    combined = None
    if book == 'fanduel':
        from nfl_pipeline.fanduel_links import selections, single_betslip_url
        if all(link and len(selections(link)) == 1 for link in links):
            combined = single_betslip_url(links[0]) if len(links) == 1 else parlay_legs.parlay_link(book, links)
            if combined and len(selections(combined)) != len(legs): combined = None
    elif book == 'draftkings' and all(links):
        outcomes = [parse_qs(urlsplit(link).query).get('outcomes', []) for link in links]
        if all(len(ids) == 1 and ids[0] and not any(c in ids[0] for c in '+ \t\r\n') for ids in outcomes):
            combined = links[0] if len(links) == 1 else parlay_legs.parlay_link(book, links)
    return dict(book=book, book_name=book_label(book), url=combined, mode='prefill' if combined else 'individual',
        legs=[dict(id=leg['id'], player=leg.get('player'), side=leg['side'], line=leg.get('line'),
                   market=market_label(leg['market']), price=leg.get('price'), link=link)
              for leg, link in zip(legs, links)],
        expires_at=min(leg['expires_at'] for leg in legs), wager_placed=False)
