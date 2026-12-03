"""Read-only schedule and collection overview. A heartbeat never proves a usable price."""
import ast
from datetime import timedelta

from sqlalchemy import select, func
from sqlalchemy.orm import Session

from sports_sniper import db, predictions
from sports_sniper.config import ROOT
from sports_sniper.normalize import parse_time, player_key
from sports_sniper.providers.results import NBA_TEAMS, NFL_TEAMS
from sports_sniper.providers.saved_quotes import default_dsn
from .reader import connect


def team(sport, value):
    value = (NBA_TEAMS if sport == 'nba' else NFL_TEAMS if sport == 'nfl' else {}).get(value, value)
    value = {'BRO':'BKN', 'OKL':'OKC', 'LAR':'LA'}.get(value, value)
    return player_key(value)


def constants(path):
    """Read displayed timing rules without importing or executing a scanner."""
    out = {}
    try:
        for node in ast.parse(path.read_text(encoding='utf-8-sig')).body:
            if isinstance(node, ast.Assign):
                try: value = ast.literal_eval(node.value)
                except (ValueError, TypeError): continue
                for target in node.targets:
                    if isinstance(target, ast.Name): out[target.id] = value
    except (OSError, SyntaxError): pass
    return out


def windows(sport, start):
    if sport in ('nba', 'ncaaf'):
        rules = constants(ROOT/'src/sharp_pipeline/scan.py')
        horizon = rules.get('LINES_HORIZON')
        props = rules.get('PROPS_HORIZON') if sport == 'nba' else None
        selection = rules.get('DECISION_WINDOW')
    elif sport == 'nfl':
        rules = constants(ROOT/'src/nfl_pipeline/sharp_strategy.py')
        selection = rules.get('STAKE_WINDOW_MINUTES')
        horizon = selection[1]+15 if selection else None
        props = horizon
    else: return {}
    return dict(lines_from=start-timedelta(minutes=horizon) if horizon else None,
                props_from=start-timedelta(minutes=props) if props else None,
                selection_from=start-timedelta(minutes=selection[1]) if selection else None,
                selection_until=start-timedelta(minutes=selection[0]) if selection else None)


def collection_state(now, start, plan, updated, max_age):
    if start <= now: return 'Game started'
    if updated and 0 <= (now-updated).total_seconds() <= max_age: return 'Fresh saved quote'
    due = plan.get('lines_from') or plan.get('props_from')
    if due and now < due: return 'Waiting for planned window'
    if due: return 'No fresh quote in active window'
    return 'Collection schedule unverified'


SCHEDULES = {
    'nba': ('raw.nba_games', 'game_slug', 'start_ts_utc', 'away_team_abbr', 'home_team_abbr'),
    'nfl': ('raw.nfl_games', 'game_id', 'start_ts_utc', 'away_team_abbr', 'home_team_abbr'),
    'ncaaf': ('ncaaf.games', 'game_id', 'start_date', 'away_team', 'home_team'),
    'mlb': ('raw.mlb_games', 'game_slug', 'start_ts_utc', 'away_team_abbr', 'home_team_abbr'),
}


def schedules(dsn, now):
    games, issues = [], []
    connection = connect(dsn or default_dsn())
    try:
        for sport, (table, ident, tip, away, home) in SCHEDULES.items():
            try:
                with connection.cursor() as cur:
                    cur.execute('SELECT to_regclass(%s)', (table,))
                    if cur.fetchone()[0] is None:
                        issues.append(sport.upper()+' schedule unavailable'); continue
                    cur.execute(f'SELECT {ident}, {tip}, {away}, {home} FROM {table} '
                                f'WHERE {tip} >= %s AND {tip} < %s ORDER BY {tip} LIMIT 200',
                                (now-timedelta(hours=3), now+timedelta(hours=24)))
                    for game_id, start, a, h in cur.fetchall():
                        games.append(dict(sport=sport, game_id=str(game_id), start=parse_time(start), away=a, home=h))
            except Exception:
                connection.rollback(); issues.append(sport.upper()+' schedule read failed')
        # The NBA props pipeline has its own saved schedule in game projections;
        # the older MSF schedule may stop at the previous season. Disclose that
        # this fallback cannot reveal games for which no forecast was saved.
        if not any(g['sport']=='nba' for g in games):
            try:
                with connection.cursor() as cur:
                    cur.execute('SELECT to_regclass(%s)',('nbaprops.game_projections',))
                    if cur.fetchone()[0] is not None:
                        cur.execute('''SELECT DISTINCT ON(game_id) game_id,tip_utc,away_team,home_team
                            FROM nbaprops.game_projections WHERE tip_utc >= %s AND tip_utc < %s AND run_at_utc <= %s
                            ORDER BY game_id,run_at_utc DESC''',(now-timedelta(hours=3),now+timedelta(hours=24),now))
                        fallback=cur.fetchall()
                        for game_id,start,a,h in fallback:
                            games.append(dict(sport='nba',game_id=str(game_id),start=parse_time(start),away=a,home=h,
                                              schedule_source='Saved NBA forecasts'))
                        if fallback: issues.append('NBA schedule uses saved forecasts; games without forecasts may be missing')
            except Exception:
                connection.rollback(); issues.append('NBA saved forecast schedule unavailable')
    finally: connection.close()
    return games, issues


def forecast_times(dsn, now):
    """Small aggregate reads; never fetch full player histories to report readiness."""
    sources = {
        'nba': [('games','nbaprops.game_projections','tip_utc','away_team','home_team','run_at_utc'),
                ('props','nbaprops.projections','tip_utc','opponent','team','run_at_utc')],
        'ncaaf': [('games','ncaaf.projections','start_date','away_team','home_team','generated_at_utc')],
    }
    found, issues = [], []
    connection = connect(dsn or default_dsn())
    try:
        for sport, specs in sources.items():
            for kind, table, tip, away, home, made in specs:
                try:
                    with connection.cursor() as cur:
                        cur.execute('SELECT to_regclass(%s)', (table,))
                        if cur.fetchone()[0] is None:
                            issues.append(f'{sport.upper()} {kind} forecasts unavailable'); continue
                        cur.execute(f'SELECT {tip},{away},{home},max({made}) FROM {table} '
                            f'WHERE {tip} >= %s AND {tip} < %s AND {made} <= %s AND {made} < {tip} '
                            f'GROUP BY {tip},{away},{home}', (now-timedelta(hours=3),now+timedelta(hours=24),now))
                        for start, a, h, at in cur.fetchall():
                            found.append(dict(sport=sport, kind=kind, start=parse_time(start), away=a, home=h, at=parse_time(at)))
                except Exception:
                    connection.rollback(); issues.append(f'{sport.upper()} {kind} forecast read failed')
        for sport, kind, table, key, made in [
            ('nfl','games','bets.nfl_game_predictions','game_id','updated_at_utc'),
            ('nfl','props','bets.nfl_player_prop_predictions','game_id','updated_at_utc'),
            ('mlb','games','bets.mlb_game_predictions','game_slug','predicted_at_utc')]:
            try:
                with connection.cursor() as cur:
                    cur.execute('SELECT to_regclass(%s)', (table,))
                    if cur.fetchone()[0] is None:
                        issues.append(f'{sport.upper()} {kind} forecasts unavailable'); continue
                    cur.execute(f'SELECT {key},max({made}) FROM {table} WHERE game_date_et BETWEEN %s AND %s '
                        f'AND {made} <= %s GROUP BY {key}', ((now-timedelta(days=1)).date(),(now+timedelta(days=2)).date(),now))
                    for game_id, at in cur.fetchall():
                        found.append(dict(sport=sport, kind=kind, game_id=str(game_id), at=parse_time(at)))
            except Exception:
                connection.rollback(); issues.append(f'{sport.upper()} {kind} forecast read failed')
    finally: connection.close()
    return found, issues


def matches(game, record, unordered=False):
    if game['sport'] != record['sport']: return False
    if record.get('game_id') and 'start' not in record: return game['game_id'] == record['game_id']
    if not record.get('start') or abs((game['start']-record['start']).total_seconds()) > 1200: return False
    one = [team(game['sport'], game[k]) for k in ('away','home')]
    two = [team(game['sport'], record[k]) for k in ('away','home')]
    return sorted(one) == sorted(two) if unordered else one == two


def build(engine, settings, now, load_report):
    try: games, issues = schedules(settings.results_dsn, now)
    except Exception: games, issues = [], ['Schedule database unavailable']
    try: forecasts, errors = forecast_times(settings.results_dsn, now); issues += errors
    except Exception: forecasts = []; issues.append('Forecast database unavailable')
    with Session(engine) as session:
        quotes = session.execute(select(db.PriceRow.sport,db.PriceRow.event_name,db.PriceRow.commence_time,
            func.max(db.PriceRow.observed_at),func.max(db.PriceRow.last_update)).join(db.Scan)
            .where(db.Scan.source!='sample',db.PriceRow.book.in_(settings.bet_books),
                db.PriceRow.commence_time>=now-timedelta(hours=3),db.PriceRow.commence_time<now+timedelta(hours=24),
                db.PriceRow.observed_at>=now-timedelta(hours=36),db.PriceRow.observed_at<=now,db.PriceRow.last_update<=now)
            .group_by(db.PriceRow.sport,db.PriceRow.event_name,db.PriceRow.commence_time)).all()
    observed = []
    for sport, name, start, collected, updated in quotes:
        parts = name.split(' @ ')
        if len(parts)==2: observed.append(dict(sport=sport,away=parts[0],home=parts[1],start=parse_time(start),
                                                observed=parse_time(collected),updated=parse_time(updated)))
    rows = []
    for g in sorted(games, key=lambda x:x['start']):
        plan = windows(g['sport'],g['start'])
        quote = max((r for r in observed if matches(g,r)),key=lambda r:r['updated'],default=None)
        forecast = {}
        for kind in ('games','props'):
            matching = [r['at'] for r in forecasts if r['kind']==kind and r.get('at') and r['at']<g['start'] and matches(g,r,kind=='props')]
            at = max(matching,default=None)
            forecast[kind] = dict(at=at, status=('Saved' if (now-at).total_seconds()<=86400 else 'Saved over 24h ago') if at else
                                 'Not tracked here' if kind=='props' and g['sport'] in ('ncaaf','mlb') else 'No matching saved forecast')
        rows.append(dict(g, plan=plan, forecasts=forecast, quote_at=quote['updated'] if quote else None,
            collected_at=quote['observed'] if quote else None,
            collection=collection_state(now,g['start'],plan,quote['updated'] if quote else None,settings.max_quote_age_seconds)))
    health = []
    for name, filename in [('NBA / NCAA collector','sharp_multi_state.json'),('NFL collector','nfl_sharp_watch_state.json')]:
        report = load_report(filename) or {}; at = parse_time(report.get('updated_at'))
        age = (now-at).total_seconds() if at else None
        health.append(dict(source=name,at=at,status='Recent heartbeat' if age is not None and 0<=age<=1200 else 'Heartbeat old / unknown',
                           note='A heartbeat confirms activity, not fresh prices.'))
    for source in (load_report('nba_role_evidence_latest.json') or {}).get('source_health',[]):
        at=parse_time(source.get('last_observed_at')); age=(now-at).total_seconds() if at else None
        health.append(dict(source={'nba_lineups':'NBA lineups','espn_injuries':'NBA injuries'}.get(source.get('source'),'NBA context'),at=at,
            status='Failed' if source.get('last_status') not in ('ok','success') else
                   'Recent successful refresh' if age is not None and 0<=age<=1800 else 'Last success is old / unknown'))
    return dict(games=rows, health=health, issues=issues, sections=[],
        notice='Saved schedule for the next 24 hours and games recently started. Times use your device timezone. Windows are plans; credit limits and source availability can delay collection.')
