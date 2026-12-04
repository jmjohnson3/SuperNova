"""Explicit, budgeted app collection. Never fits models, places bets or sends alerts."""
import asyncio
from datetime import datetime, timedelta, timezone
import json
import logging
import math
import threading

from sqlalchemy import select
from sqlalchemy.orm import Session

from sports_sniper import db
from sports_sniper.delivery_lock import delivery_lock
from sports_sniper.markets import SPORT_KEYS
from sports_sniper.normalize import parse_time
from sports_sniper.providers.odds_api import OddsApiClient, OddsApiError, QuotaGuard, AuthError
from . import store
from .parlay_catalog import day_bounds

SPORTS = {**SPORT_KEYS, 'ncaaf':'americanfootball_ncaaf'}
COOLDOWN = 120
log = logging.getLogger(__name__)


def utcnow(): return datetime.now(timezone.utc)


class RefreshClient(OddsApiClient):
    """Reserve the worst-case cost, including ambiguous failures; no paid retries."""
    reserved = 0

    def _guard(self, cost):
        if cost > 0:
            if self.quota.remaining is None or self.quota.remaining < 0:
                raise QuotaGuard('The provider did not confirm a credit balance. No paid request was sent.')
            if self.max_credits is not None and self.reserved+cost > self.max_credits:
                raise QuotaGuard('The manual refresh credit limit was reached.')
            super()._guard(cost)
            self.reserved += cost
            self.quota.remaining -= cost  # conservative until the next provider quota header

    async def game_odds(self, sport, books):
        return await self._get(f'/sports/{SPORTS[sport]}/odds',
            dict(bookmakers=','.join(books), markets='spreads,totals', oddsFormat='american',
                 dateFormat='iso', includeLinks='true'), 2*max(1,math.ceil(len(books)/10)))


class Refreshes:
    def __init__(self, engine, settings, invalidate=lambda:None):
        self.engine, self.settings, self.invalidate = engine, settings, invalidate
        self.stop = threading.Event()
        self.thread = None

    def latest(self):
        with Session(self.engine) as session:
            row = session.scalar(select(store.OddsRefresh).order_by(store.OddsRefresh.id.desc()).limit(1))
            if row is None: return None
            return dict(id=row.id, status=row.status, started_at=db.as_utc(row.started_at).isoformat(),
                finished_at=db.as_utc(row.finished_at).isoformat() if row.finished_at else None,
                **json.loads(row.details))

    def status(self):
        job = self.latest()
        if job and job['status']=='running' and (utcnow()-parse_time(job['started_at'])).total_seconds()>10:
            if self.thread is None or not self.thread.is_alive():
                with delivery_lock(self.engine,'mobile-odds-run') as available:
                    if available:
                        self.update(job['id'],'interrupted',dict(message='The server restarted before collection finished. Saved observations remain available.'))
                        job=self.latest()
        remaining = max(0,math.ceil((parse_time(job['started_at'])+timedelta(seconds=COOLDOWN)-utcnow()).total_seconds())) if job else 0
        return dict(job=job, cooldown_seconds=remaining, max_credits=max(0,self.settings.max_credits_per_scan),
                    credit_floor=self.settings.credit_floor, sports=list(SPORTS), books=self.settings.bookmakers,
                    scope='Today’s upcoming spreads, totals and configured player props. NCAA game lines only.')

    def start(self, device, sports):
        # Serializes across devices AND app processes; cooldown survives restarts.
        with delivery_lock(self.engine, 'mobile-odds-start') as locked:
            if not locked: return self.status()
            previous = self.latest()
            if previous and previous['status']=='running':
                with delivery_lock(self.engine, 'mobile-odds-run') as available:
                    if not available or (utcnow()-parse_time(previous['started_at'])).total_seconds()<10:
                        return self.status()
                self.update(previous['id'], 'interrupted', dict(message='The server restarted before collection finished. Saved observations remain available.'))
            if self.status()['cooldown_seconds'] or self.stop.is_set(): return self.status()
            with Session(self.engine) as session, session.begin():
                job=store.OddsRefresh(device_id=device, started_at=utcnow(), status='running',
                    details=json.dumps(dict(sports=sports, message='Checking provider balance and today’s games…')))
                session.add(job);session.flush();identity=job.id
            self.thread=threading.Thread(target=self.run,args=(identity,sports),name='mobile-odds-refresh',daemon=True)
            self.thread.start()
        return self.status()

    def update(self, identity, status, details):
        with Session(self.engine) as session, session.begin():
            row=session.get(store.OddsRefresh,identity)
            row.status=status
            row.details=json.dumps({**json.loads(row.details),**details})
            if status!='running': row.finished_at=utcnow()

    def save(self, identity, sport, kind, event, observed):
        with Session(self.engine) as session, session.begin():
            session.add(store.OddsSnapshot(refresh_id=identity,sport=sport,event_id=event['id'],kind=kind,
                observed_at=observed,commence_time=parse_time(event['commence_time']),payload=json.dumps(event)))
        # Do not touch Scan/PriceRow/EventSeen: frozen experiments read those tables.
        self.invalidate()

    async def collect(self, identity, sports):
        settings=self.settings
        if not settings.bookmakers:
            self.update(identity,'blocked',dict(message='No sportsbooks are configured for collection.'));return
        client=RefreshClient(settings.api_key() or '',base_url=settings.odds_api_base_url,
            timeout=settings.request_timeout_seconds,max_retries=0,cache_seconds=0,
            credit_floor=settings.credit_floor,max_credits=max(0,settings.max_credits_per_scan))
        completed, planned, errors, warnings, props_saved = 0, 0, [], [], 0
        empty, quotes, halted = 0, 0, False
        now=utcnow();_,_,end=day_bounds(now)
        try:
            active={s.get('key') for s in await client.sports() if s.get('active',True)}
            events={}
            for sport in sports:
                if SPORTS[sport] not in active: continue
                try:
                    events[sport]={e['id']:e for e in await client.events(SPORTS[sport])
                        if parse_time(e.get('commence_time')) and now<parse_time(e['commence_time'])<end}
                except OddsApiError:
                    errors.append(f'{sport.upper()}: game list unavailable.')
            lines=[('lines',s,None) for s,ev in events.items() if ev]
            props=sorted([(parse_time(e['commence_time']),s,e['id']) for s,ev in events.items()
                          if s!='ncaaf' and settings.markets_for(s) for e in ev.values()])
            plan=lines+[('props',s,event) for _,s,event in props];planned=len(plan)
            for kind,sport,event_id in plan:
                if self.stop.is_set(): warnings.append('Collection stopped with the server.');halted=True;break
                self.update(identity,'running',dict(completed_requests=completed,planned_requests=planned,
                    message=f'Requesting {sport.upper()} {"game lines" if kind=="lines" else "player props"}…'))
                try:
                    payload=(await client.game_odds(sport,settings.bookmakers) if kind=='lines' else
                        await client.event_odds(SPORTS[sport],event_id,settings.markets_for(sport),settings.bookmakers))
                except QuotaGuard as error:
                    warnings.append(str(error));halted=True;break
                except OddsApiError:
                    errors.append(f'{sport.upper()} {kind}: provider request failed; any charge may be unknown.')
                    continue
                completed+=1;observed=utcnow()
                self.update(identity,'running',dict(credits_used=client.quota.spent,
                    credits_remaining=client.quota.remaining,credit_reservation=client.reserved))
                rows=payload if kind=='lines' and isinstance(payload,list) else [payload] if kind=='props' and isinstance(payload,dict) else []
                found=0;returned=set()
                for event in rows:
                    if not isinstance(event,dict) or event.get('id') not in events[sport]: continue
                    if event_id and event.get('id')!=event_id: continue
                    start=parse_time(event.get('commence_time'))
                    if not start or not observed<start<end: continue
                    returned.add(event['id'])
                    self.save(identity,sport,kind,event,observed);found+=1
                    count=sum(len(m.get('outcomes') or []) for b in event.get('bookmakers') or [] for m in b.get('markets') or [])
                    quotes+=count
                    if kind=='props': props_saved+=1
                    if not count: empty+=1
                if not found: empty+=1
                # A successful bulk response can omit an event that was previously
                # present. Save that absence, never renew its old displayed odds.
                missing=(set(events[sport])-returned if kind=='lines' and isinstance(payload,list)
                         else {event_id} if kind=='props' and payload is None else set())
                for missing_id in missing:
                    previous=events[sport][missing_id]
                    if parse_time(previous['commence_time'])>observed:
                        self.save(identity,sport,kind,dict(previous,bookmakers=[],
                            _collection_note='Event absent from provider response; availability is unknown.'),observed)
            if client.unsupported: warnings.append('Unavailable markets: '+', '.join(sorted(client.unsupported)))
            status='partial' if errors or halted or client.unsupported else 'complete'
            if not completed and (errors or halted): status='blocked' if halted and not errors else 'failed'
            self.update(identity,status,dict(message=('Refresh finished.' if status=='complete' else 'Refresh stopped or finished with gaps.'),
                completed_requests=completed,planned_requests=planned,returned_quote_sides=quotes,
                prop_games_saved=props_saved,empty_responses=empty,credits_used=client.quota.spent,
                credits_remaining=client.quota.remaining,credit_reservation=client.reserved,
                warnings=warnings,errors=errors))
        finally:
            await client.close()

    def run(self, identity, sports):
        try:
            with delivery_lock(self.engine,'mobile-odds-run') as locked:
                if not locked:
                    self.update(identity,'blocked',dict(message='Another refresh is already running.'));return
                with Session(self.engine) as session:
                    if session.get(store.OddsRefresh,identity).status!='running':return
                asyncio.run(asyncio.wait_for(self.collect(identity,sports),timeout=240))
        except AuthError:
            self.update(identity,'failed',dict(message='Odds API access is unavailable. Check the server API key and subscription.'))
        except Exception as error:
            # Never expose request URLs, keys or raw provider exceptions to the browser.
            log.warning('Manual odds refresh failed: %s',type(error).__name__)
            self.update(identity,'failed',dict(message='Odds refresh could not finish. Any observations already saved remain available; credit usage may be incomplete.'))
        finally:
            self.invalidate()

    def close(self):
        self.stop.set()
        if self.thread:self.thread.join(timeout=20)
