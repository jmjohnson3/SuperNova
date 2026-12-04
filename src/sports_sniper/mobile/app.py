"""Private installable app. Run with python -m sports_sniper.mobile.app."""
import argparse
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
import hashlib
import hmac
import json
import math
from pathlib import Path
import secrets
import threading
import time
from urllib.parse import urlparse
from zoneinfo import ZoneInfo

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from sqlalchemy import select, func
from sqlalchemy.orm import Session
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.middleware.gzip import GZipMiddleware

from sports_sniper import db
from sports_sniper.config import get_settings
from . import notifications, offers, security, store

STATIC = Path(__file__).parent/'static'
COOKIE = 'supernova_device'


class Login(BaseModel):
    code: str = Field(max_length=100)


class Preferences(BaseModel):
    sports: list[str] = Field(max_length=4)
    books: list[str] = Field(max_length=20)
    quiet_enabled: bool
    quiet_start: str = Field(pattern=r'^([01][0-9]|2[0-3]):[0-5][0-9]$')
    quiet_end: str = Field(pattern=r'^([01][0-9]|2[0-3]):[0-5][0-9]$')
    timezone: str = Field(max_length=80)


class PriceCheck(BaseModel):
    request_id: str = Field(pattern=r'^[a-zA-Z0-9-]{16,64}$')
    bet_id: int
    outcome: str = Field(pattern='^(available|changed|gone|suspended)$')
    checked_at: datetime
    displayed_line: float | None = None
    displayed_price: int | None = None


class PaperEntry(BaseModel):
    opportunity_id: int = Field(gt=0)
    stake: float = Field(gt=0, le=10000, allow_inf_nan=False)


class ParlayRequest(BaseModel):
    generation: str = Field(max_length=80)
    legs: list[int] = Field(min_length=2, max_length=12)
    price: int | None = None


class ParlaySlipRequest(BaseModel):
    generation: str = Field(max_length=80)
    legs: list[int] = Field(min_length=1, max_length=12)


class ShortlistCheck(BaseModel):
    decision_id: int = Field(gt=0)
    side: str = Field(pattern='^(over|under)$')
    outcome: str = Field(pattern='^(available|disappeared|suspended|changed_line)$')
    line: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    price: int | None = None
    personally_checked_now: bool


class OddsRefreshRequest(BaseModel):
    sports: list[str] = Field(min_length=1, max_length=4)


def create_app(settings=None, engine=None, config=None, *, worker=False):
    settings = settings or get_settings()
    engine = engine or db.make_engine(settings.database_url)
    config = config or security.load_config()
    db.init_db(engine)
    store.init(engine)
    from .panels import Panels, CATALOG, clean
    panels = Panels(engine, settings)
    from .odds_refresh import Refreshes, SPORTS
    refreshes = Refreshes(engine, settings, panels.invalidate_prices)
    health = {'enabled': worker, 'last_pass_at': None}
    login_attempts = defaultdict(deque)

    @asynccontextmanager
    async def lifespan(app):
        stop = threading.Event()
        thread = None
        if worker:
            thread = threading.Thread(target=notifications.run, args=(stop, engine, settings, config, health), daemon=True)
            thread.start()
            panels.start_warming()
        yield
        stop.set()
        refreshes.close()
        if thread:
            thread.join(timeout=20)
        panels.close()

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    app.state.odds_refreshes = refreshes
    app.add_middleware(GZipMiddleware, minimum_size=1000, compresslevel=5)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=['127.0.0.1', 'localhost', urlparse(config.origin).hostname, 'testserver'])
    origins = {config.origin, 'http://127.0.0.1:8518', 'http://localhost:8518'}

    def device_id(request):
        device = security.verify_cookie(config, request.cookies.get(COOKIE))
        with Session(engine) as session:
            if device is None or session.get(store.Device, device) is None:
                raise HTTPException(401, 'Connect this device first')
        return device

    @app.middleware('http')
    async def headers(request, call_next):
        if request.method in ('POST', 'PUT', 'DELETE'):
            if request.headers.get('origin') not in origins:
                return JSONResponse({'detail': 'Request must come from this app'}, status_code=403)
            if int(request.headers.get('content-length', '0')) > 20000:
                return JSONResponse({'detail': 'Request too large'}, status_code=413)
        response = await call_next(request)
        response.headers.update({'X-Content-Type-Options': 'nosniff', 'Referrer-Policy': 'no-referrer',
            'Cache-Control': 'no-store' if request.url.path.startswith('/api') else 'no-cache',
            'Content-Security-Policy': "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; connect-src 'self'; worker-src 'self'; manifest-src 'self'; frame-ancestors 'none'; base-uri 'self'; form-action 'self'"})
        return response

    @app.get('/health')
    def ready():
        return {'status': 'ok', 'notifications_enabled': worker, 'last_delivery_pass_at': health['last_pass_at']}

    @app.post('/api/login')
    def login(body: Login, request: Request):
        address = request.client.host if request.client else 'unknown'
        attempts = login_attempts[address]
        now = time.monotonic()
        while attempts and now-attempts[0] > 300:
            attempts.popleft()
        if len(attempts) >= 10:
            raise HTTPException(429, 'Wait five minutes before trying again')
        attempts.append(now)
        if not hmac.compare_digest(body.code.strip(), config.pairing_code):
            raise HTTPException(401, 'That pairing code did not match')
        identity = secrets.token_hex(24)
        with Session(engine) as session, session.begin():
            session.add(store.Device(id=identity, created_at=datetime.now(timezone.utc)))
        response = JSONResponse({'connected': True})
        response.set_cookie(COOKIE, security.cookie(config, identity), max_age=180*86400, httponly=True,
                            secure=request.headers.get('origin', '').startswith('https:'), samesite='strict')
        return response

    @app.get('/api/me')
    def me(request: Request):
        identity = device_id(request)
        if worker:
            panels.get('predictions')  # read-only prefetch while the user sees the prices screen
            panels.get('paper')
        with Session(engine) as session:
            device = session.get(store.Device, identity)
            deliveries = session.scalars(select(store.Delivery).where(store.Delivery.device_id == identity).order_by(store.Delivery.id.desc()).limit(30)).all()
            test = session.scalar(select(store.TestPush).where(store.TestPush.device_id == identity).order_by(store.TestPush.id.desc()).limit(1))
            return dict(preferences=store.prefs(device), notifications=bool(device.subscription), vapid_public_key=config.public_key,
                latest_test=(dict(id=test.id, state=test.state, error=test.error, created_at=offers.stamp(test.created_at),
                    accepted_at=offers.stamp(test.accepted_at), received_at=offers.stamp(test.received_at), opened_at=offers.stamp(test.opened_at)) if test else None),
                notification_worker=health, books=settings.bet_books, origin=config.origin, tabs=list(CATALOG.values()),
                dashboard_url=('https://'+urlparse(config.origin).hostname+'/' if config.origin.startswith('https:') else 'http://127.0.0.1:8517/'),
                deliveries=[dict(bet_id=d.bet_id, state=d.state, attempts=d.attempts, error=d.error,
                    accepted_at=offers.stamp(d.accepted_at), received_at=offers.stamp(d.received_at), opened_at=offers.stamp(d.opened_at)) for d in deliveries])

    @app.get('/api/offers')
    def listing(request: Request):
        device_id(request)
        now = datetime.now(timezone.utc)
        with Session(engine) as session:
            latest = session.scalar(select(db.Scan).order_by(db.Scan.id.desc()).limit(1))
        return dict(server_time=now.isoformat(), last_scan_at=offers.stamp(latest.started_at) if latest else None,
                    offers=offers.list_offers(engine, settings, now))

    @app.get('/api/offers/{bet_id}')
    def detail(bet_id: int, request: Request):
        device_id(request)
        with Session(engine) as session:
            offer = offers.get_offer(session, settings, bet_id, datetime.now(timezone.utc))
        if not offer:
            raise HTTPException(404, 'Saved paper opportunity not found')
        return offer

    @app.get('/api/tabs')
    def tabs(request: Request):
        device_id(request)
        return list(CATALOG.values())

    @app.get('/api/odds-refresh')
    def odds_refresh_status(request: Request):
        device_id(request)
        return refreshes.status()

    @app.post('/api/odds-refresh')
    def odds_refresh_start(body: OddsRefreshRequest, request: Request):
        identity = device_id(request)
        if any(s not in SPORTS for s in body.sports):
            raise HTTPException(422, 'Choose NBA, NFL, NCAA football or MLB')
        return JSONResponse(refreshes.start(identity, list(dict.fromkeys(body.sports))), status_code=202)

    @app.get('/api/panels/{key}')
    def panel(key: str, request: Request, refresh: bool = False):
        device_id(request)
        if key not in CATALOG: raise HTTPException(404, 'View not found')
        value = panels.get(key, refresh)
        return JSONResponse(value, status_code=202 if value['status']=='loading' else 200)

    @app.post('/api/paper-entries')
    def paper_entry(body: PaperEntry, request: Request):
        device_id(request)
        now = datetime.now(timezone.utc)
        with Session(engine) as session, session.begin():
            row = session.get(db.OpportunityRow, body.opportunity_id)
            if row is None or row.data_source == 'sample' or row.status != 'priced':
                raise HTTPException(404, 'Priced opportunity not found')
            seen = session.get(db.EventSeen, row.event_id)
            expiry = min(db.as_utc(row.commence_time), db.as_utc(row.last_update)+timedelta(seconds=settings.max_quote_age_seconds),
                db.as_utc(row.observed_at)+timedelta(minutes=settings.fresh_minutes))
            if (now >= expiry or now < db.as_utc(row.observed_at) or now < db.as_utc(row.last_update) or
                    seen and db.as_utc(seen.last_observed_at) > db.as_utc(row.observed_at)):
                raise HTTPException(409, 'This quote is no longer current. Refresh the board.')
            bet, created = db.place_paper_bet(session, row, stake=body.stake, now=now)
            return {'saved':True, 'created':created, 'id':bet.id, 'paper_only':True}

    def parlay_selection(body):
        data = panels.parlay_snapshot(body.generation)
        if data.get('status') != 'ready' or data.get('generated_at') != body.generation:
            raise HTTPException(409, 'The leg list changed. Refresh Parlay Lab and choose again.')
        chosen = [r for r in data.get('legs',[]) if r['id'] in body.legs]
        if len(chosen) != len(body.legs) or len({r['book'] for r in chosen}) != 1:
            raise HTTPException(422, 'Choose distinct legs at one sportsbook')
        if len({(r['event_id'],r['player_key'],r['market'].removesuffix('_alternate')) for r in chosen}) != len(chosen):
            raise HTTPException(422, 'Choose only one side and line for each player statistic in a game')
        now = datetime.now(timezone.utc)
        if any(r.get('current') is False or datetime.fromisoformat(r['expires_at']) <= now for r in chosen):
            raise HTTPException(409, 'A saved leg expired. Refresh the prices before calculating.')
        with Session(engine) as session:
            for leg in chosen:
                seen = session.get(db.EventSeen, leg['event_id'])
                if seen and (not leg.get('observed_at') or db.as_utc(seen.last_observed_at) > datetime.fromisoformat(leg['observed_at'])):
                    raise HTTPException(409, 'Newer prices arrived. Refresh Parlay Lab to review your slip.')
                manual = session.scalar(select(func.max(store.OddsSnapshot.observed_at)).where(
                    store.OddsSnapshot.sport==leg['sport'],store.OddsSnapshot.event_id==leg['event_id'],
                    store.OddsSnapshot.kind=='props',store.OddsSnapshot.observed_at<=now))
                if manual and (not leg.get('observed_at') or db.as_utc(manual)>datetime.fromisoformat(leg['observed_at'])):
                    raise HTTPException(409, 'Newer prices arrived. Refresh Parlay Lab to review your slip.')
        return chosen

    @app.post('/api/parlay/slip')
    def sportsbook_slip(body: ParlaySlipRequest, request: Request):
        device_id(request)
        from .parlay_slip import handoff
        return clean(handoff(parlay_selection(body), settings.link_state))

    @app.post('/api/parlay/evaluate')
    def evaluate_parlay(body: ParlayRequest, request: Request):
        device_id(request)
        from sports_sniper import parlay, parlay_legs
        chosen = parlay_selection(body)
        if any(r.get('calculation_supported') is False for r in chosen):
            raise HTTPException(409, 'Combined probability estimates are unavailable for one or more selected markets. You can still review fresh picks at the sportsbook.')
        if body.price is not None and not 100 <= abs(body.price) <= 1000000:
            raise HTTPException(422, 'Enter valid American odds')
        correlations = parlay.load(parlay.default_path(settings.database_url))
        if not correlations: raise HTTPException(409, 'Saved correlation estimates are unavailable')
        same_game = len({r['event_id'] for r in chosen}) < len(chosen)
        price = body.price if body.price is not None else None if same_game else parlay_legs.american(parlay_legs.multiplied_decimal(chosen))
        result = dict(joint=None, ev=None, independent=None)
        if all(r.get('probability') is not None and 0 < r['probability'] < 1 for r in chosen):
            result = parlay.evaluate(chosen, correlations, chosen[0]['sport'], price)
        model_result = None
        if all(r.get('model_probability') is not None and 0 < r['model_probability'] < 1 for r in chosen):
            model_result = parlay.evaluate([dict(r, probability=r['model_probability']) for r in chosen], correlations, chosen[0]['sport'], price)
        if result['joint'] is None and model_result is None:
            raise HTTPException(409, 'A probability is missing for one or more picks. Opening the sportsbook is still available for fresh prices.')
        return clean(dict(**result, model_estimate=model_result, price=price,
            needs_sportsbook_price=same_game and body.price is None, research_only=True))

    @app.post('/api/shortlist-checks')
    def shortlist_check(body: ShortlistCheck, request: Request):
        device_id(request)
        if not body.personally_checked_now:
            raise HTTPException(422, 'Confirm that you personally checked your account just now')
        if body.outcome == 'available' and (body.price is None or not 100 <= abs(body.price) <= 100000):
            raise HTTPException(422, 'Enter the actual displayed American odds')
        from shortlist_runtime import call
        try:
            call('account-check', decision_id=body.decision_id, side=body.side, outcome=body.outcome, price=body.price, line=body.line)
        except (ValueError, OSError):
            raise HTTPException(409, 'The frozen trial could not accept this check. Refresh the shortlist and verify its checking window.') from None
        return {'saved':True, 'paper_only':True}

    @app.put('/api/preferences')
    def preferences(body: Preferences, request: Request):
        identity = device_id(request)
        try:
            ZoneInfo(body.timezone)
        except Exception:
            raise HTTPException(422, 'Choose a valid timezone') from None
        if set(body.sports)-{'nba', 'nfl', 'ncaaf', 'mlb'} or set(body.books)-set(settings.bet_books):
            raise HTTPException(422, 'Unknown sport or sportsbook')
        with Session(engine) as session, session.begin():
            session.get(store.Device, identity).preferences = body.model_dump_json()
        return {'saved': True}

    @app.post('/api/subscription')
    def subscribe(body: dict, request: Request):
        identity = device_id(request)
        try:
            subscription = security.valid_subscription(body)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from None
        endpoint_key = hashlib.sha256(subscription['endpoint'].encode()).hexdigest()
        with Session(engine) as session, session.begin():
            old = session.scalar(select(store.Device).where(store.Device.subscription_key == endpoint_key, store.Device.id != identity))
            if old:
                old.subscription = old.subscription_key = old.enabled_at = None
                session.flush()
            device = session.get(store.Device, identity)
            if device.subscription_key != endpoint_key or device.enabled_at is None:
                device.enabled_at = datetime.now(timezone.utc)
            device.subscription, device.subscription_key = json.dumps(subscription), endpoint_key
        return {'enabled': True}

    @app.delete('/api/subscription')
    def unsubscribe(request: Request):
        identity = device_id(request)
        with Session(engine) as session, session.begin():
            device = session.get(store.Device, identity)
            device.subscription = device.subscription_key = device.enabled_at = None
        return {'enabled': False}

    @app.post('/api/test-notification')
    def test_notification(request: Request):
        identity = device_id(request)
        with Session(engine) as session:
            device = session.get(store.Device, identity)
            if not device.subscription:
                raise HTTPException(409, 'Enable notifications first')
            subscription = json.loads(device.subscription)
            subscription_key = device.subscription_key
            now = datetime.now(timezone.utc)
            latest = session.scalar(select(store.TestPush).where(store.TestPush.device_id == identity).order_by(store.TestPush.id.desc()).limit(1))
            if latest and now-db.as_utc(latest.created_at) < timedelta(seconds=10):
                raise HTTPException(429, 'Wait ten seconds before sending another test')
            test = store.TestPush(device_id=identity, created_at=now, receipt_token=secrets.token_urlsafe(24))
            session.add(test)
            session.commit()
            test_id, receipt_token = test.id, test.receipt_token
        try:
            notifications.transmit(config, subscription, dict(title='SuperNova · notification test',
                body='Your device is connected. This is a test, not a bet.', tag=f'supernova-test-{test_id}', url='/',
                test_id=test_id, receipt_token=receipt_token,
                expires_at=(datetime.now(timezone.utc)+timedelta(minutes=2)).isoformat()), 120)
        except Exception as exc:
            code = notifications.failure_code(exc)
            expired = code in ('HTTP 404', 'HTTP 410')
            with Session(engine) as session, session.begin():
                test = session.get(store.TestPush, test_id)
                test.state, test.error = 'failed', code
                device = session.get(store.Device, identity)
                if expired and device.subscription_key == subscription_key:
                    device.subscription = device.subscription_key = device.enabled_at = None
            detail = ('This subscription expired. Enable notifications again.' if expired else
                      f'Test could not be sent ({code}). The failure has been saved for diagnosis.')
            raise HTTPException(502, detail) from None
        with Session(engine) as session, session.begin():
            test = session.get(store.TestPush, test_id)
            test.state, test.accepted_at = 'accepted', datetime.now(timezone.utc)
        return {'accepted': True, 'test_id': test_id, 'note': 'Accepted by the push service. Waiting for your phone to acknowledge it.'}

    @app.post('/api/receipt')
    def receipt(body: dict):
        if body.get('event') not in ('received', 'opened') or bool(body.get('test_id')) == bool(body.get('delivery_id')):
            raise HTTPException(422, 'Specify one notification and a receipt event')
        identifier = body.get('test_id') or body.get('delivery_id')
        if not isinstance(identifier, int) or isinstance(identifier, bool) or identifier <= 0:
            raise HTTPException(422, 'Invalid notification identifier')
        with Session(engine) as session, session.begin():
            row = session.get(store.TestPush if body.get('test_id') else store.Delivery, identifier)
            if row is None or not hmac.compare_digest(str(body.get('receipt_token', '')), row.receipt_token):
                raise HTTPException(404, 'Delivery not found')
            now = datetime.now(timezone.utc)
            if body.get('event') == 'received' and row.received_at is None:
                row.received_at = now
            elif body.get('event') == 'opened' and row.opened_at is None:
                row.opened_at = now
        return {'recorded': True}

    @app.post('/api/checks')
    def check(body: PriceCheck, request: Request):
        identity = device_id(request)
        now = datetime.now(timezone.utc)
        if body.checked_at.tzinfo is None or body.checked_at > now+timedelta(seconds=5) or body.checked_at < now-timedelta(hours=24):
            raise HTTPException(422, 'Use the actual checking time within the last 24 hours, including timezone')
        if body.displayed_line is not None and not math.isfinite(body.displayed_line):
            raise HTTPException(422, 'Enter a finite line')
        available = body.outcome in ('available', 'changed')
        if available and (body.displayed_price is None or abs(body.displayed_price) < 100 or abs(body.displayed_price) > 100000):
            raise HTTPException(422, 'Enter the displayed American odds, such as -110 or +120')
        with Session(engine) as session, session.begin():
            previous = session.scalar(select(store.Check).where(store.Check.request_id == body.request_id))
            if previous:
                if previous.device_id != identity or previous.bet_id != body.bet_id:
                    raise HTTPException(409, 'Check identifier already used')
                return {'saved': True, 'id': previous.id}
            bet = session.get(db.PaperBet, body.bet_id)
            if bet is None or bet.data_source == 'sample' or bet.strategy != db.STRATEGY_AUTO:
                raise HTTPException(404, 'Paper opportunity not found')
            opportunity = session.get(db.OpportunityRow, bet.opportunity_id)
            if opportunity is None:
                raise HTTPException(409, 'Original quote is missing; check cannot be attached')
            if body.checked_at < db.as_utc(bet.price_observed_at):
                raise HTTPException(422, 'Check time precedes the original observation')
            if available and bet.line is not None and body.displayed_line is None:
                raise HTTPException(422, 'Enter the exact displayed line')
            same_line = body.displayed_line == bet.line
            if body.outcome == 'available' and (not same_line or body.displayed_price != bet.price):
                raise HTTPException(422, 'Choose Changed price when the line or odds differ')
            legacy = db.record_check(session, opportunity, 'got' if available and same_line else 'gone',
                price_seen=body.displayed_price if available and same_line else None, now=body.checked_at)
            row = store.Check(request_id=body.request_id, device_id=identity, bet_id=bet.id, checked_at=body.checked_at,
                recorded_at=now, outcome=body.outcome, displayed_line=body.displayed_line if available else None,
                displayed_price=body.displayed_price if available else None, ledger_check_id=legacy.id)
            session.add(row)
            session.flush()
            return {'saved': True, 'id': row.id}

    @app.get('/sw.js')
    def service_worker():
        return FileResponse(STATIC/'sw.js', media_type='application/javascript', headers={'Service-Worker-Allowed': '/'})

    app.mount('/', StaticFiles(directory=STATIC, html=True), name='app')
    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8518)
    parser.add_argument('--notify', action='store_true', help='Enable independent Discord and phone delivery')
    args = parser.parse_args()
    import uvicorn
    uvicorn.run(create_app(worker=args.notify), host='127.0.0.1', port=args.port, proxy_headers=False, access_log=False)


if __name__ == '__main__':
    main()
