"""On-demand dashboard views. Saved data only; no scans, fitting or wager authorization."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
import json
import logging
import math
import threading
import time
from urllib.parse import urlparse

import pandas as pd
from sqlalchemy import select, func
from sqlalchemy.orm import Session

from sports_sniper import db
from sports_sniper.config import ROOT
from sports_sniper.markets import book_label, market_label
from sports_sniper.opportunities import describe

TABS = [
    ('today', 'Today', 'Overview', 'Upcoming games, forecast readiness, collection health and planned scans.'),
    ('board', 'Opportunity Board', 'Prices', 'Compare the saved prices and evidence behind each offer.'),
    ('predictions', 'Predictions', 'Forecasts', 'Game spreads, totals and player projections beside the stored line.'),
    ('nfl-report', 'NFL Report', 'Forecasts', 'Weekly matchup packets, injuries and saved sportsbook lines.'),
    ('longshots', 'Longshot Hunter', 'Prices', 'Higher payouts, with priced offers and thin evidence kept separate.'),
    ('radar', 'Breakout Radar', 'Forecasts', 'Changes in recent minutes, role and opportunity from game logs.'),
    ('parlay', 'Parlay Lab', 'Research', 'Compare forecasts, build your slip, then review the picks at your sportsbook.'),
    ('movement', 'Line Movement', 'Prices', 'How exact-line prices changed between saved observations.'),
    ('performance', 'Performance', 'Results', 'Paper records, calibration and returns at checked prices.'),
    ('paper', 'Paper Bets', 'Results', 'Search the ledger of simulated entries, results and profits.'),
    ('backtest', 'Backtest', 'Research', 'Saved rule comparisons, walk-forward results and bankroll simulations.'),
    ('models', 'Model Comparison', 'Research', 'Saved probability scores and model-versus-market research.'),
    ('shortlist', 'Frozen Shortlist', 'Research', 'Prospective strategy evidence and account price checks.'),
    ('profit', 'Profit Audit', 'Results', 'Original and checked prices, missing evidence and operating costs.'),
    ('arbs', 'Arbitrage & Middles', 'Prices', 'Compare both sides across books using saved prices.'),
]
CATALOG = {key: dict(id=key, title=title, group=group, description=description) for key, title, group, description in TABS}
log = logging.getLogger(__name__)


def clean(value):
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, (datetime, pd.Timestamp)):
        return value.isoformat()
    if value is None or value is pd.NA or value is pd.NaT:
        return None
    if hasattr(value, 'item'):
        return clean(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def fmt(value, kind='number'):
    if value is None or pd.isna(value):
        return 'Unknown'
    if kind == 'pct': return f'{value:.1%}'
    if kind == 'money': return f'${value:+,.2f}'
    if kind == 'odds': return f'{int(value):+d}'
    if kind == 'time': return db.as_utc(value).isoformat()
    return f'{value:,.1f}' if isinstance(value, float) else str(value)


def link(value, settings):
    if not isinstance(value, str): return None
    value = value.replace('{state}', settings.link_state.lower())
    parsed = urlparse(value)
    return value if parsed.scheme == 'https' and parsed.hostname and not parsed.username else None


def title(row):
    return f"{row.player} {describe(row.side, None if pd.isna(row.line) else row.line)} {market_label(row.market)}"


def section(name, rows=(), note='', **extra):
    rows = rows.to_dict('records') if isinstance(rows, pd.DataFrame) else list(rows)
    return dict(title=name, rows=clean(rows), note=note, **extra)


def report(name):
    try:
        path = ROOT/'reports'/name
        return json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None


def report_section(name, filename, keys=('groups',), note=''):
    data = report(filename)
    if not data:
        return section(name, note='This report is unavailable. No readiness or profit is inferred.')
    rows = []
    for key in keys:
        for r in data.get(key, []):
            # Explicit report keys only; never expose raw provider receipts or secrets.
            rows.append({k.replace('_', ' ').capitalize(): v for k, v in r.items()
                         if not isinstance(v, (dict, list)) and k not in ('receipt_token', 'endpoint')})
    return section(name, rows, note, source_at=data.get('built_at'), source_status=data.get('status'))


def markdown_sections(path, allowed=None):
    """Render stored research tables as native UI, never as untrusted HTML."""
    if not path.exists(): return [section('Saved report', note='No saved report is available yet.')]
    parts, heading, text, rows, columns = [], 'Report', [], [], []
    def flush():
        if allowed is None or allowed(heading):
            parts.append(section(heading, rows, '\n'.join(text), source_at=datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat()))
    for line_ in path.read_text(encoding='utf-8').splitlines():
        if line_.startswith('## '):
            flush(); heading, text, rows, columns = line_[3:], [], [], []
        elif line_.startswith('|'):
            cells = [c.strip() for c in line_.strip('|').split('|')]
            if all(not c or set(c) <= set('-: ') for c in cells): continue
            if not columns: columns = cells
            elif cells != columns: rows.append(dict(zip(columns, cells)))
        elif not line_.startswith('# '):
            text.append(line_)
    flush()
    return parts


class Panels:
    def __init__(self, engine, settings):
        self.engine, self.settings = engine, settings
        self.pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix='mobile-panel')
        self.price_pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix='mobile-price')
        self.enrichment_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='mobile-evidence')
        self.forecast_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='mobile-forecast')
        self.lock, self.entries = threading.Lock(), {}
        self.last_good = {}
        self.enrichments = {}
        self.scan_revision = None
        self.completed_at = {}
        self.invalidated = set()
        self.stop = threading.Event()
        self.warmer = None
        self.last_requested = time.monotonic()

    def start_warming(self):
        """Warm read-only views at server startup and while the app is being used."""
        def warm():
            while not self.stop.is_set():
                if time.monotonic()-self.last_requested < 900:
                    for key in ('predictions', 'paper'):
                        self.get(key, _background=True)
                self.stop.wait(30)
        self.warmer = threading.Thread(target=warm, name='mobile-view-warmup', daemon=True)
        self.warmer.start()

    def close(self):
        self.stop.set()
        if self.warmer: self.warmer.join(timeout=1)
        self.pool.shutdown(wait=False, cancel_futures=True)
        self.price_pool.shutdown(wait=False, cancel_futures=True)
        self.enrichment_pool.shutdown(wait=False, cancel_futures=True)
        self.forecast_pool.shutdown(wait=False, cancel_futures=True)

    def invalidate_prices(self):
        with self.lock:
            self.invalidated.update(('today','predictions','board','longshots','movement','arbs','parlay'))

    def timed_build(self, key, queued):
        started = time.monotonic()
        try:
            value = self.build(key)
        finally:
            # TTL starts at completion: a slow cold build must be delivered once,
            # rather than discarded and endlessly rebuilt on the next poll.
            with self.lock: self.completed_at[key] = (queued, time.monotonic())
        value['timings'] = dict(value.get('timings', {}), queue_ms=round((started-queued)*1000, 1),
                                build_ms=round((time.monotonic()-started)*1000, 1))
        log.info('Mobile panel %s queue_ms=%s build_ms=%s', key,
                 value['timings']['queue_ms'], value['timings']['build_ms'])
        return value

    def get(self, key, refresh=False, *, _background=False):
        if key not in CATALOG: raise KeyError(key)
        now = time.monotonic()
        revision = None
        if key == 'parlay' and self.engine is not None:
            from .parlay_catalog import day_bounds
            from . import store
            with Session(self.engine) as session:
                revision = (session.scalar(select(func.max(db.Scan.id)).where(db.Scan.source != 'sample')),
                            session.scalar(select(func.max(store.OddsSnapshot.id))),
                            day_bounds(datetime.now(timezone.utc))[0].isoformat())
        with self.lock:
            if not _background: self.last_requested = now
            entry = self.entries.get(key)
            ttl = 30 if key in ('today', 'board', 'longshots', 'movement', 'arbs', 'parlay', 'shortlist') else 120
            if entry and entry[0].done() and not entry[0].cancelled() and entry[0].exception() is None:
                self.last_good[key] = entry[0].result()
            new_scan = key == 'parlay' and revision != self.scan_revision
            completed = self.completed_at.get(key)
            cached_at = completed[1] if entry and completed and completed[0] == entry[1] else entry[1] if entry else now
            if not entry or (entry[0].done() and (key in self.invalidated or new_scan or now-cached_at > ttl or refresh and now-cached_at > 5)):
                pool = (self.forecast_pool if key == 'predictions' else self.price_pool
                        if key in ('board', 'longshots', 'parlay') else self.pool)
                entry = (pool.submit(self.timed_build, key, now), now)
                self.entries[key] = entry
                self.invalidated.discard(key)
                if key == 'parlay': self.scan_revision = revision
            previous = self.last_good.get(key)
            # Only informational views may return an earlier snapshot during refresh.
            # Live quote views and parlay/shortlist actions always wait for their rebuild.
            can_reuse = key in ('today', 'predictions', 'paper', 'performance', 'backtest', 'models', 'profit', 'nfl-report', 'radar')
            if previous and previous.get('generated_at'):
                age = (datetime.now(timezone.utc)-datetime.fromisoformat(previous['generated_at'])).total_seconds()
                can_reuse = can_reuse and 0 <= age <= 600
            else:
                can_reuse = False
        if not entry[0].done():
            if can_reuse:
                return dict(status='ready', **previous, refreshing=True, stale=True)
            return dict(status='loading', **CATALOG[key])
        try:
            result = entry[0].result()
            if key == 'parlay': result = self.enriched_snapshot(result)
            return dict(status='ready', **result, refreshing=False, stale=False)
        except Exception as exc:
            log.warning('Mobile panel %s failed: %s', key, type(exc).__name__)
            if can_reuse:
                return dict(status='ready', **previous, refreshing=False, stale=True, refresh_error='Refresh failed; this is the previous snapshot.')
            return dict(status='error', **CATALOG[key], message='This view could not read its saved data. Try Refresh.', error=type(exc).__name__)

    def prices(self, hours=36, upcoming=False):
        from sports_sniper.dashboard.queries import read_prices
        from .manual_prices import latest
        now = datetime.now(timezone.utc)
        data = read_prices(self.engine, now-timedelta(hours=hours), now if upcoming else None)
        with Session(self.engine) as s:
            ids = list(s.scalars(select(db.Scan.id).where(db.Scan.source != 'sample')))
        data = data[data.scan_id.isin(ids)]
        manual,_ = latest(self.engine,now)
        manual = [r for r in manual if r['observed_at']>=now-timedelta(hours=hours) and (not upcoming or r['commence_time']>now)]
        if manual:data=pd.concat([data,pd.DataFrame(manual)],ignore_index=True)
        return data

    def newest(self, hours=3, current=True):
        # Current views reject older observations below anyway. Avoid loading
        # hours of unusable snapshots just to render a short-lived quote list.
        read_hours = min(hours, self.settings.fresh_minutes/60) if current else hours
        data = self.prices(read_hours, upcoming=current)
        if data.empty: return data
        data = data[data.observed_at == data.groupby('event_id').observed_at.transform('max')]
        if current:
            now = datetime.now(timezone.utc)
            with Session(self.engine) as session:
                seen = {r.event_id:db.as_utc(r.last_observed_at) for r in session.scalars(select(db.EventSeen))}
            from .manual_prices import latest as manual_latest
            for (_,event),at in manual_latest(self.engine,now)[1].items():seen[event]=max(seen.get(event,at),at)
            latest = data.event_id.map(seen)
            data = data[latest.isna() | (data.observed_at >= latest)]
            data = data[(data.observed_at <= now) & (data.last_update <= now) &
                (data.last_update >= now-timedelta(seconds=self.settings.max_quote_age_seconds)) &
                (data.observed_at >= now-timedelta(minutes=self.settings.fresh_minutes))]
        return data

    def build(self, key):
        now = datetime.now(timezone.utc)
        method = getattr(self, key.replace('-', '_'))
        value = self.parlay(now, enrich=False) if key == 'parlay' else method(now)
        return clean(dict(**CATALOG[key], generated_at=now.isoformat(), research_only=True, **value))

    def enriched_snapshot(self, value):
        """Publish prices first. Slow forecast reads cannot delay or renew a quote."""
        if not value.get('enrichment_pending'): return value
        generation = value['generated_at']
        with self.lock:
            future = self.enrichments.get(generation)
            if future is None:
                # Bound queued work when several scans arrive during a slow source read.
                for old, pending in list(self.enrichments.items()):
                    if old != generation and (pending.done() or pending.cancel()):
                        del self.enrichments[old]
                future = self.enrichment_pool.submit(self.enrich_parlay, value)
                self.enrichments[generation] = future
        if not future.done(): return value
        try:
            return future.result()
        except Exception as exc:
            log.warning('Parlay evidence failed: %s', type(exc).__name__)
            return dict(value, enrichment_pending=False, revision='evidence-failed',
                        model_sources_unavailable=['saved forecasts'])

    def parlay_snapshot(self, generation):
        """Keep the displayed slip usable until its quotes expire or are superseded."""
        with self.lock:
            values = [self.last_good.get('parlay')]
            entry = self.entries.get('parlay')
            if entry and entry[0].done() and not entry[0].cancelled() and entry[0].exception() is None:
                values.append(entry[0].result())
            found = next((v for v in values if v and v.get('generated_at') == generation), None)
        if found: return dict(self.enriched_snapshot(found), status='ready')
        return self.get('parlay')

    def board(self, now, longshots=False):
        from sports_sniper.dashboard.queries import read_opportunities
        from sports_sniper.normalize import Quote
        from sports_sniper.opportunities import detect
        from .manual_prices import latest
        frames = [read_opportunities(self.engine, now-timedelta(hours=36), src, tuple(self.settings.bet_books)) for src in ('saved', 'live')]
        manual,seen=latest(self.engine,now)
        with Session(self.engine) as session:
            scheduled={r.event_id:db.as_utc(r.last_observed_at) for r in session.scalars(select(db.EventSeen))}
        current_manual=[Quote(**{k:r[k] for k in Quote.__dataclass_fields__}) for r in manual
            if r['commence_time']>now and r['observed_at']>=now-timedelta(minutes=self.settings.fresh_minutes)
            and r['observed_at']>=seen.get((r['sport'],r['event_id']),r['observed_at'])
            and now-timedelta(seconds=self.settings.max_quote_age_seconds)<=r['last_update']<=r['observed_at']
            and r['observed_at']>=scheduled.get(r['event_id'],r['observed_at'])]
        found=detect(current_manual,self.settings)
        if found:frames.append(pd.DataFrame([dict(o.record(),id=None,superseded=False,data_source='mobile_manual') for o in found]))
        data = pd.concat(frames, ignore_index=True)
        if longshots: data = data[data.price >= self.settings.longshot_min_american]
        rows, thin = [], []
        for r in data.sort_values(['conservative_ev', 'ev'], ascending=False).itertuples():
            expiry = min(r.commence_time, r.observed_at+timedelta(minutes=self.settings.fresh_minutes),
                         r.last_update+timedelta(seconds=self.settings.max_quote_age_seconds))
            current = not r.superseded and r.observed_at <= now and r.last_update <= now and expiry > now
            if seen.get((r.sport,r.event_id),r.observed_at)>r.observed_at:current=False
            row = {'Offer':title(r), 'Game':r.event_name, 'Sport':r.sport.upper(), 'Book':book_label(r.book),
                'Odds':fmt(r.price, 'odds'), 'Estimated EV':fmt(r.ev, 'pct'), 'Conservative EV':fmt(r.conservative_ev, 'pct'),
                'Evidence':r.evidence, 'Model chance':fmt(r.model_probability, 'pct'),
                'Market chance':fmt(r.probability, 'pct'), 'Model prediction':'Not stored with this decision', 'Seen':fmt(r.observed_at, 'time'),
                'Quote updated':fmt(r.last_update, 'time'), 'Explanation':r.explanation,
                'Collection':'Manual refresh' if r.data_source=='mobile_manual' else 'Scheduled',
                '_quote_at':r.last_update.isoformat(), '_link':link(r.link, self.settings), '_opportunity_id':r.id if r.status == 'priced' and r.data_source!='mobile_manual' else None, '_current':bool(current), '_expires_at':expiry.isoformat()}
            if r.sport in ('nba', 'nfl') and r.market.startswith('player_'):
                row['_parlay'] = dict(book=r.book, sport=r.sport, event_id=r.event_id,
                    player_key=r.player_key, market=r.market, line=r.line, side=r.side, price=r.price)
            if r.status != 'priced': thin.append(row)
            elif r.ev >= self.settings.min_ev and r.conservative_ev > self.settings.min_conservative_ev and r.evidence in ('strong', 'moderate') and r.is_best_price:
                rows.append(row)
        rows.sort(key=lambda r: not r['_current'])
        parts = [section('Saved opportunities', rows, 'Current means the saved quote passes its freshness checks. Verify the price in your sportsbook. The model is a separate comparison.', kind='offers')]
        if longshots: parts.append(section('Insufficient pricing evidence', thin, 'No two-sided fair probability: these are not selections.'))
        return dict(sections=parts, metrics=[dict(label='Current offers',value=sum(r['_current'] for r in rows)), dict(label='Saved offers', value=len(rows))])

    def longshots(self, now): return self.board(now, True)

    def predictions(self, now):
        from .game_prices import rows as game_price_rows
        from sports_sniper import predictions
        from sports_sniper.predictions_format import games_table, props_table
        from sports_sniper.dashboard.queries import read_prices
        from .reader import connect
        prices = read_prices(self.engine, now-timedelta(hours=12), now, sport='nba', latest_groups=('player_key','market','book'))
        from .manual_prices import latest as manual_latest
        manual,seen = manual_latest(self.engine,now)
        manual = [r for r in manual if r['sport']=='nba' and r['commence_time']>now]
        if manual: prices=pd.concat([prices,pd.DataFrame(manual)],ignore_index=True)
        if not prices.empty:
            latest=pd.to_datetime(prices.event_id.map({event:at for (sport,event),at in seen.items() if sport=='nba'}),utc=True)
            prices=prices[latest.isna() | (prices.observed_at>=latest)]
        game_parts, prop_parts, unavailable = [], [], []
        readers = [('NCAA games', predictions.ncaaf_games, (), game_parts),
            ('NBA games', predictions.nba_games, (), game_parts),
            ('NFL games', predictions.nfl_games, (), game_parts),
            ('NBA props', predictions.nba_props, (prices,), prop_parts),
            ('NFL props', predictions.nfl_props, (), prop_parts)]
        for name, reader, args, target in readers:
            try:
                part = reader(self.settings.results_dsn, now, *args, connect=connect)
                if not part.empty: target.append(part)
            except Exception as exc:
                unavailable.append(name+' ('+type(exc).__name__+')')
        games = pd.concat(game_parts, ignore_index=True) if game_parts else pd.DataFrame(columns=predictions.GAME_COLUMNS)
        games = predictions.with_gaps(games).sort_values(['start','home'])
        props = pd.concat(prop_parts, ignore_index=True) if prop_parts else pd.DataFrame(columns=predictions.PROP_COLUMNS)
        for column in ('projection','line','model_over','market_over'):
            props[column] = pd.to_numeric(props[column], errors='coerce')
        props['gap'] = props.projection-props.line
        props = props.sort_values(['start','game','player','stat'])
        prop_rows = props_table(props).to_dict('records')
        for row, p in zip(prop_rows, props.itertuples()):
            row.update({'Over odds':fmt(p.over_price,'odds'), 'Under odds':fmt(p.under_price,'odds'),
                'Model version':p.model})
        return dict(sections=[section('Games · spreads & totals', games_table(games), 'Saved model forecasts and market lines. A forecast lean is not an authorized bet.', kind='game_forecast'),
            section('Player props', prop_rows, 'Model chance is for the over at the displayed line. Find current prices before choosing a side.', kind='prop_forecast'),
            section('Latest refreshed game odds', game_price_rows(self.engine,self.settings,now),
                'Manual refresh quotes. Forecasts above retain their original lines and timestamps. A saved price does not confirm availability in your account.')],
            notice=('Temporarily unavailable: '+', '.join(unavailable)+'. Refresh to retry; other available forecasts are shown.' if unavailable else None))

    def nfl_report(self, now):
        from sports_sniper.nfl_report_data import packet_folder, list_packets, default_index, game_text, bet_rows
        paths = list_packets(packet_folder())
        if not paths: return dict(sections=[section('Matchup packets', note='No NFL matchup packets have been saved yet.')])
        # Keep recent and upcoming slates; each packet remains a separately dated section.
        index = default_index(paths, now.astimezone().date())
        chosen = paths[max(0,index-1):index+5]
        parts = []
        for path in chosen:
            packet = json.loads(path.read_text(encoding='utf-8'))
            for game in packet.get('games', []):
                rows = []
                for r in bet_rows(game):
                    edge = r.pop('edge')
                    r['_link'] = link(edge.get('link'), self.settings)
                    rows.append(r)
                parts.append(section(f"{packet['slate']} · {game['matchup']}", rows, game_text(packet, game),
                    source_at=packet.get('report_time_utc')))
        return dict(sections=parts, notice='Stored matchup information, not picks. Packet times and quoted prices may be earlier than now.')

    def paper_frame(self):
        from sports_sniper.dashboard.queries import read_paper_bets
        data = read_paper_bets(self.engine)
        return data[data.data_source != 'sample'].copy()

    def paper(self, now):
        data = self.paper_frame()
        rows = [{'Pick':title(r), 'Game':r.event_name, 'Sport':r.sport.upper(), 'Book':book_label(r.book),
            'Status':r.status, 'Odds':fmt(r.price,'odds'), 'Paper stake':fmt(r.stake,'money'),
            'Paper profit':fmt(r.profit,'money'), 'Actual stat':fmt(r.result_value), 'Entered':fmt(r.created_at,'time'),
            'Strategy':r.strategy, 'Replayed':'Yes' if r.replayed else 'No', 'Closing value':fmt(r.closing_line_value,'pct'),
            '_bet_id':r.id if r.strategy == db.STRATEGY_AUTO else None, '_link':link(r.link,self.settings)} for r in data.itertuples()]
        return dict(sections=[section('Paper ledger', rows, 'Simulated wagers only. Strategies and replayed entries remain identifiable.', kind='ledger')])

    def performance(self, now):
        from sports_sniper import performance
        from sports_sniper.settlement import profit
        all_bets = self.paper_frame()
        data = all_bets[(all_bets.strategy == db.STRATEGY_AUTO) & ~all_bets.replayed]
        def summary(name, group):
            r = performance.summarize(group)
            return {'Group':name, 'Bets':r['bets'], 'W–L–P':f"{r['won']}-{r['lost']}-{r['push']}", 'Pending':r['open'],
                'Void':r['void'], 'Paper profit':fmt(r['profit'],'money'), 'ROI':fmt(r['roi'],'pct'),
                'ROI standard error (games)':fmt(r['roi_se'],'pct'), 'Closing value':fmt(r['closing_value'],'pct'), 'Closes':r['closing_count']}
        parts = [section('Automatic v2 · forward paper results', [summary('All',data)], 'Original observed prices. These are not actual wager profits.')]
        for column in ('sport','book','market','side'):
            parts.append(section('By '+column, [summary(str(k),g) for k,g in data.groupby(column)]))
        checks = db.load_checks(self.engine)
        if not checks.empty: checks = checks[checks.data_source != 'sample']
        checked = performance.checked_returns(data, checks, profit)
        parts.append(section('At personally checked prices', [summary('Checked subset',checked)], 'Repriced at the first recorded account check; missing checks are not wins or zero returns.'))
        parts.append(section('Price availability', [performance.availability(checks)]))
        parts.append(section('Probability calibration', performance.calibration(data), 'Probability bands on decided forward paper bets. Compare the estimate with the observed frequency.'))
        return dict(sections=parts)

    def movement(self, now):
        from sports_sniper.movement import moves
        changed = moves(self.prices(), self.settings.line_move_threshold)
        rows = [{'Offer':title(r), 'Game':r.event_name, 'Sport':r.sport.upper(), 'Book':book_label(r.book),
            'First odds':fmt(r.first_price,'odds'), 'Latest odds':fmt(r.last_price,'odds'),
            'Break-even change':fmt(r.break_even_change,'pct'), 'Best saved odds':fmt(r.best_now,'odds'),
            'Best book':book_label(r.best_book), 'Latest seen':fmt(r.last_seen,'time'), '_link':link(r.link,self.settings)} for r in changed.itertuples()]
        return dict(sections=[section('Exact-line price movement', rows, 'First seen is the first saved observation, not necessarily the opening price. Latest saved prices may be stale.')])

    def backtest(self, now):
        return dict(sections=markdown_sections(ROOT/'reports/sniper_backtest_latest.md', lambda h: h not in ('Model against market (NBA)', 'NBA candidate: uncertainty measured on later games, calibration by statistic','Breakout signals','Longshot ladder model')),
            notice='Saved historical research at observed prices. Exploring these results does not change the frozen strategies.')

    def models(self, now):
        from .model_comparison import sections
        return dict(sections=sections(now, report)+markdown_sections(ROOT/'reports/sniper_backtest_latest.md', lambda h: h.startswith(('Model against','NBA candidate'))),
            notice='Lower probability error is better. Historical comparisons and prospectively frozen experiments are separate evidence.')

    def today(self, now):
        from .overview import build
        return build(self.engine, self.settings, now, report)

    def radar(self, now):
        from sports_sniper import breakout
        logs = self.history()
        data = breakout.radar(logs, self.newest(), now.astimezone(breakout.results.EASTERN).date())
        rows = [{'Player':r.player, 'Sport':r.sport.upper(), 'Team':r.team, 'Signal':r.label,
            'Earlier average':fmt(r.baseline), 'Recent average':fmt(r.recent), 'Change':fmt(r.share,'pct'),
            'Last game':str(r.last_game), 'Explanation':r.explanation} for r in data.itertuples()]
        return dict(sections=[section('Recent opportunity changes',rows,'Game-log signals only; injuries and news are not read by this diagnostic.')]+
            markdown_sections(ROOT/'reports/sniper_backtest_latest.md',lambda h:h=='Breakout signals'))

    def shortlist(self, now):
        data = report('shortlist_trial_latest.json')
        if not data: return dict(sections=[section('Prospective evidence',note='Report unavailable. No readiness is inferred.')])
        rows = []
        for g in data.get('groups',[]):
            for arm in g.get('arms',[]):
                account = arm.get('execution',{}).get('account',{})
                rows.append({'Market':g['market'],'Model':arm['arm'],'Selected completed':arm['selected'],
                    'W–L':f"{arm['paper_wins']}-{arm['paper_losses']}",'Paper profit':fmt(arm['paper_profit'],'money'),
                    'Exact closes':arm['exact_closes'],'Account checks with exact closes':account.get('checked_prices_with_exact_closes'),
                    'Review':arm['review_status']})
        active = [a for a in data.get('active_checks',[]) if 0 <= (now-datetime.fromisoformat(a['captured_at'].replace('Z','+00:00'))).total_seconds() <= 300]
        health = report('shortlist_health_latest.json') or {}
        return dict(sections=[section('Frozen strategy comparison',rows,source_at=data.get('built_at'))], active_checks=active,
            notice='Paper only. Review requires 21 days, 20 games and 50 account checks paired with exact closes, plus coverage and uncertainty checks. Collection health: '+str(health.get('status','unknown')))

    def profit(self, now):
        return dict(metrics=[dict(label='Data subscription',value='$30 / month'),dict(label='Verified actual net profit',value='Unreconciled')],
            notice='Paper scenarios overlap; do not add model-arm profits or costs together. Missing observations remain unknown.',
            sections=[report_section('After operating costs','verified_profit_review_latest.json',note='Hypothetical $1 stakes. Cost allocation is estimated; actual invoices and wagers remain unreconciled.'),
                report_section('Original vs checked prices','obtainable_profit_latest.json'),
                report_section('Collection and checking delays','execution_measurement_latest.json'),
                report_section('Account checking sessions','account_price_sessions_latest.json')])

    def arbs(self, now):
        from sports_sniper import arbs
        prices = arbs.current(self.newest(), now, timedelta(minutes=self.settings.fresh_minutes))
        data = arbs.find(prices, list(self.settings.bet_books), .10)
        rows = []
        for r in data.itertuples():
            rows.append({'Player':r.player,'Game':r.event_name,'Type':r.kind,'Statistic':market_label(r.stat),
                'Over':f'{r.over_line:g} · {book_label(r.over_book)} {r.over_price:+d}',
                'Under':f'{r.under_line:g} · {book_label(r.under_book)} {r.under_price:+d}',
                'Return if miss':fmt(r.miss_return,'pct'),'Return if middle':fmt(r.hit_return,'pct'),
                'Break-even chance':fmt(r.break_even,'pct'),'Seen':fmt(r.observed_at,'time'),
                '_link':link(r.over_link,self.settings),'_second_link':link(r.under_link,self.settings)})
        return dict(sections=[section('Cross-book prices',rows,'Both sides must actually be obtainable. Calculated payout relationships are not a guarantee of execution. Middles shown cost at most 10% if they miss.')]+
            markdown_sections(ROOT/'reports/sniper_middles_latest.md'))

    def parlay(self, now, enrich=True):
        from .parlay_catalog import catalog
        data = catalog(self.engine, self.settings, now)
        value = dict(data, sections=[], correlations_available=False,
            availability=(dict(reason='no_saved_props_today', message="No player-prop prices have been saved for today's games yet.",
                max_quote_age_seconds=self.settings.max_quote_age_seconds,
                collection_hint='Prices appear after the scheduled collector saves them. You can review player forecasts in Predictions.',
                refresh_hint='This view reloads saved quotes automatically; it does not request new sportsbook prices.') if not data['legs'] else None),
            model_sources_unavailable=[], enrichment_pending=bool(data['legs']), revision='prices', notice=None)
        return self.enrich_parlay(value, now) if enrich and data['legs'] else value

    def enrich_parlay(self, value, now=None):
        from sports_sniper import parlay, predictions
        from .reader import connect
        from .parlay_slip import forecast
        started = time.monotonic()
        now = now or datetime.fromisoformat(value['generated_at'])
        unavailable, parts, teams = [], [], {}
        try:
            teams = parlay.teams_from(self.history())
        except Exception:
            unavailable.append('player teams')
        for sport, reader in [('nba', predictions.nba_props), ('nfl', predictions.nfl_props)]:
            if sport not in {leg['sport'] for leg in value['legs']}: continue
            try:
                part = reader(self.settings.results_dsn, now, connect=connect)
                if not part.empty: parts.append(part)
            except Exception:
                unavailable.append(sport.upper())
        props = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
        legs = []
        for original in value['legs']:
            leg = dict(original, team=teams.get((original['sport'], original['player_key'])))
            leg.update(forecast(props, leg, now))
            legs.append(leg)
        return clean(dict(value, legs=legs, enrichment_pending=False, revision='evidence',
            correlations_available=bool(teams) and bool(parlay.load(parlay.default_path(self.settings.database_url))),
            model_sources_unavailable=unavailable,
            timings=dict(value.get('timings', {}), evidence_ms=round((time.monotonic()-started)*1000, 1))))

    def history(self):
        """The same season game logs as the radar, with one roster lookup per player."""
        from .reader import connect
        from sports_sniper.providers.saved_quotes import default_dsn
        from sports_sniper.normalize import player_key
        queries = {
            'nba': ('nbaprops.player_games', '''SELECT game_date, player_name, team, minutes, fga
                FROM nbaprops.player_games WHERE season=(SELECT max(season) FROM nbaprops.player_games) AND minutes>0''',
                ['day','player','team','minutes','fga']),
            'nfl': ('raw.nfl_player_gamelogs', '''WITH names AS MATERIALIZED (
                SELECT DISTINCT ON (player_id) player_id, player_name FROM raw.nfl_rosters
                ORDER BY player_id, season DESC, week DESC NULLS LAST)
                SELECT g.game_date_et, COALESCE(r.player_name,g.player_name), g.team_abbr, g.targets, g.carries,
                    COALESCE(g.offense_snap_share,g.snap_share)
                FROM raw.nfl_player_gamelogs g LEFT JOIN names r ON r.player_id=g.player_id
                WHERE g.season=(SELECT max(season) FROM raw.nfl_player_gamelogs) AND g.source LIKE 'nflverse%%' ''',
                ['day','player','team','targets','carries','snap_share'])}
        connection = connect(self.settings.results_dsn or default_dsn())
        out = {}
        try:
            connection.set_session(readonly=True)
            with connection.cursor() as cur:
                for sport,(table,sql,columns) in queries.items():
                    cur.execute('SELECT to_regclass(%s)',(table,))
                    if cur.fetchone()[0] is None: continue
                    cur.execute(sql)
                    frame = pd.DataFrame(cur.fetchall(),columns=columns)
                    for column in columns[3:]: frame[column]=pd.to_numeric(frame[column],errors='coerce')
                    frame['player_key']=frame.player.fillna('').map(player_key)
                    out[sport]=frame[frame.player_key != ''].sort_values('day').reset_index(drop=True)
        finally: connection.close()
        return out
