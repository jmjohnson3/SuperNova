"""Private app and delivery behavior against isolated fixtures; no external messages."""
import base64
from datetime import datetime, timedelta, timezone
import json
from types import SimpleNamespace

from fastapi.testclient import TestClient
import pytest
from sqlalchemy import select
from sqlalchemy.orm import Session
from typer.testing import CliRunner

from sports_sniper import alerts, cli, db, scanner
from sports_sniper.config import Settings
from sports_sniper.delivery_lock import delivery_lock
from sports_sniper.mobile import offers, security, store, notifications
from sports_sniper.mobile.app import create_app
from sports_sniper.providers import sample, models


@pytest.fixture
def setup(tmp_path,monkeypatch):
    monkeypatch.setattr(models,'ADAPTERS',())
    settings = Settings(_env_file=None,database_url=f'sqlite:///{(tmp_path/"app.db").as_posix()}')
    engine = db.make_engine(settings.database_url)
    db.init_db(engine)
    now = datetime.now(timezone.utc)
    scanner.run_scan(settings,engine,'saved',now=now,snapshots=sample.load(now))
    store.init(engine)
    config = security.load_config(tmp_path/'secrets')
    with Session(engine) as session:
        bet = session.scalars(select(db.PaperBet).where(db.PaperBet.sport=='nba', db.PaperBet.price_observed_at>=now)).first()
        bet_id = bet.id
    yield SimpleNamespace(settings=settings,engine=engine,config=config,now=now,bet_id=bet_id)
    engine.dispose()


@pytest.fixture
def client(setup):
    with TestClient(create_app(setup.settings,setup.engine,setup.config),base_url='http://127.0.0.1:8518') as client:
        client.headers['origin']='http://127.0.0.1:8518'
        assert client.post('/api/login',json={'code':setup.config.pairing_code}).status_code==200
        yield client


def subscription():
    encode=lambda b:base64.urlsafe_b64encode(b).decode().rstrip('=')
    return {'endpoint':'https://web.push.apple.com/test-device','keys':{'p256dh':encode(b'\x04'+b'x'*64),'auth':encode(b'y'*16)}}


def enable(setup,client):
    assert client.post('/api/subscription',json=subscription()).status_code==200
    with Session(setup.engine) as session,session.begin():
        device=session.scalars(select(store.Device)).first()
        device.enabled_at=setup.now-timedelta(minutes=1)
        device.preferences=json.dumps({**store.DEFAULT_PREFS,'quiet_enabled':False})
        return device.id


def test_auth_origin_and_private_static_shell(setup):
    with TestClient(create_app(setup.settings,setup.engine,setup.config),base_url='http://127.0.0.1:8518') as client:
        assert client.get('/api/offers').status_code==401
        assert client.get('/').status_code==200
        assert client.post('/api/login',json={'code':setup.config.pairing_code}).status_code==403
        assert client.post('/api/login',headers={'origin':'https://evil.example'},json={'code':setup.config.pairing_code}).status_code==403
        assert client.get('/api/offers',headers={'host':'evil.example'}).status_code==400
        assert client.get('/sw.js').headers['service-worker-allowed']=='/'
        assert 'api/' in client.get('/sw.js').text


def test_offers_preserve_prices_and_expire(setup,client):
    result=client.get('/api/offers')
    assert result.status_code==200 and result.headers['cache-control']=='no-store'
    row=next(o for o in result.json()['offers'] if o['id']==setup.bet_id)
    assert row['research_only'] and row['current']
    later=offers.list_offers(setup.engine,setup.settings,setup.now+timedelta(minutes=6))
    expired=next(o for o in later if o['id']==setup.bet_id)
    assert not expired['current'] and expired['observed_at']==row['observed_at'] and expired['price']==row['price']


def test_superseded_quotes_are_not_pushed(setup,client):
    enable(setup,client)
    with Session(setup.engine) as session,session.begin():
        for e in session.scalars(select(db.EventSeen)):
            e.last_observed_at=setup.now+timedelta(seconds=5)
    posted=[]
    notifications.push_tick(setup.engine,setup.settings,setup.config,now=setup.now+timedelta(seconds=10),send=lambda *a:posted.append(a))
    assert posted==[]


def test_exact_changed_worse_and_missing_checks_are_saved_once(setup,client):
    offer=client.get(f'/api/offers/{setup.bet_id}').json()
    body=dict(request_id='price-check-request-0001',bet_id=setup.bet_id,outcome='changed',checked_at=datetime.now(timezone.utc).isoformat(),displayed_line=offer['line'],displayed_price=-160)
    one=client.post('/api/checks',json=body)
    assert one.status_code==200,one.text
    assert client.post('/api/checks',json=body).json()==one.json()
    changed={**body,'request_id':'price-check-request-0002','displayed_line':offer['line']+1}
    assert client.post('/api/checks',json=changed).status_code==200
    gone={**body,'request_id':'price-check-request-0003','outcome':'suspended','displayed_price':None,'displayed_line':None}
    assert client.post('/api/checks',json=gone).status_code==200
    with Session(setup.engine) as session:
        records=list(session.scalars(select(db.PriceCheck).order_by(db.PriceCheck.id)))
        assert len(records)==3 and records[0].price_seen==-160
        assert [r.outcome for r in records]==['got','gone','gone']
        assert session.scalars(select(store.Check).where(store.Check.outcome=='suspended')).first() is not None
    assert client.post('/api/checks',json={**body,'checked_at':(setup.now-timedelta(hours=1)).isoformat(),'request_id':'price-check-request-0004'}).status_code==422


def test_subscription_endpoint_is_not_arbitrary_network_access(setup,client):
    for endpoint in ('http://127.0.0.1/private','https://169.254.169.254/token','https://web.push.apple.com.evil.example/a','https://web.push.apple.com:8443/a'):
        assert client.post('/api/subscription',json={**subscription(),'endpoint':endpoint}).status_code==422
    assert client.post('/api/subscription',json=subscription()).status_code==200
    assert client.delete('/api/subscription').status_code==200
    assert not client.get('/api/me').json()['notifications']


def test_push_retry_dedup_expiry_and_receipts(setup,client):
    device=enable(setup,client)
    def down(*a): raise ConnectionError('secret endpoint must not be stored')
    failed=notifications.push_tick(setup.engine,setup.settings,setup.config,now=setup.now,send=down)
    assert failed['failed']>0
    sent=[]
    send=lambda config,sub,payload,ttl:sent.append((payload,ttl))
    assert notifications.push_tick(setup.engine,setup.settings,setup.config,now=setup.now+timedelta(seconds=1),send=send)['accepted']==0
    notifications.push_tick(setup.engine,setup.settings,setup.config,now=setup.now+timedelta(seconds=30),send=send)
    assert sent and all(0<ttl<=300 for _,ttl in sent)
    count=len(sent)
    notifications.push_tick(setup.engine,setup.settings,setup.config,now=setup.now+timedelta(seconds=60),send=send)
    assert len(sent)==count
    payload=sent[0][0]
    assert client.post('/api/receipt',json={**payload,'event':'received'}).status_code==200
    with Session(setup.engine) as session:
        row=session.get(store.Delivery,payload['delivery_id'])
        assert row.accepted_at and row.received_at and row.opened_at is None and row.attempts==2


def test_quiet_hours_and_new_subscriptions_do_not_replay_alerts(setup,client):
    assert client.post('/api/subscription',json=subscription()).status_code==200
    sent=[]
    notifications.push_tick(setup.engine,setup.settings,setup.config,now=setup.now+timedelta(seconds=2),send=lambda *a:sent.append(a))
    assert not sent
    identity=enable(setup,client)
    with Session(setup.engine) as session,session.begin():
        device=session.get(store.Device,identity)
        local=setup.now.astimezone(notifications.ZoneInfo('America/Denver'))
        device.preferences=json.dumps({**store.DEFAULT_PREFS,'quiet_start':local.strftime('%H:%M'),'quiet_end':(local+timedelta(hours=1)).strftime('%H:%M')})
    result=notifications.push_tick(setup.engine,setup.settings,setup.config,now=setup.now,send=lambda *a:sent.append(a))
    assert result['suppressed']>0 and not sent


def test_expired_subscription_is_disabled_without_marking_delivery_success(setup,client):
    identity=enable(setup,client)
    class Removed(Exception):
        response=SimpleNamespace(status_code=410)
    def removed(*a):
        raise Removed('private endpoint')
    result=notifications.push_tick(setup.engine,setup.settings,setup.config,now=setup.now,send=removed)
    assert result['failed']==1 and result['accepted']==0
    with Session(setup.engine) as session:
        assert session.get(store.Device,identity).subscription is None
        row=session.scalars(select(store.Delivery)).one()
        assert row.accepted_at is None and row.error=='HTTP 410'


def test_real_push_signing_and_encryption_accepts_app_origin_with_port(setup, monkeypatch):
    """Exercise the real SDK up to the network boundary; catches VAPID rejection."""
    import requests
    from py_vapid import Vapid
    setup.config.origin = 'https://phone.example.com:8443'
    sub = subscription()
    sub['keys']['p256dh'] = setup.config.public_key
    captured = []
    def post(endpoint, **kwargs):
        captured.append((endpoint, kwargs))
        return SimpleNamespace(status_code=201, text='', headers={})
    monkeypatch.setattr(requests, 'post', post)
    assert notifications.transmit(setup.config, sub, {'title': 'test'}, 120).status_code == 201
    endpoint, request = captured[0]
    auth = request['headers']['Authorization']
    token = auth.split('t=', 1)[1].split(',', 1)[0].split('.')[1]
    claims = json.loads(base64.urlsafe_b64decode(token+'='*(-len(token)%4)))
    assert claims['sub'] == 'https://phone.example.com'
    assert claims['aud'] == 'https://web.push.apple.com'
    assert Vapid.verify(auth)
    assert request['headers']['ttl'] == '120' and request['data']
    assert endpoint == sub['endpoint'] and setup.config.origin.endswith(':8443')


def test_test_notification_records_separate_authenticated_receipts(setup, client, monkeypatch):
    enable(setup, client)
    payloads = []
    monkeypatch.setattr(notifications, 'transmit', lambda config, sub, payload, ttl: payloads.append(payload))
    response = client.post('/api/test-notification')
    assert response.status_code == 200
    payload = payloads[0]
    assert payload['test_id'] == response.json()['test_id'] and 'delivery_id' not in payload
    assert client.post('/api/test-notification').status_code == 429
    info = client.get('/api/me').json()['latest_test']
    assert info['state'] == 'accepted' and info['accepted_at'] and info['received_at'] is None
    assert 'receipt_token' not in info
    assert client.post('/api/receipt', json={**payload, 'event': 'received', 'receipt_token': 'invalid'}).status_code == 404
    assert client.post('/api/receipt', json={**payload, 'event': 'received', 'delivery_id': 1}).status_code == 422
    assert client.post('/api/receipt', json={**payload, 'event': 'received'}).status_code == 200
    received = client.get('/api/me').json()['latest_test']['received_at']
    assert received
    assert client.post('/api/receipt', json={**payload, 'event': 'received'}).status_code == 200
    assert client.get('/api/me').json()['latest_test']['received_at'] == received
    assert client.post('/api/receipt', json={**payload, 'event': 'opened'}).status_code == 200
    assert client.get('/api/me').json()['latest_test']['opened_at']
    with Session(setup.engine) as session, session.begin():
        assert session.scalar(select(store.Delivery)) is None
        session.get(store.TestPush, payload['test_id']).created_at -= timedelta(seconds=11)
    assert client.post('/api/test-notification').status_code == 200
    assert payloads[0]['tag'] != payloads[1]['tag']
    # A newly paired device cannot read this device's test status.
    assert client.post('/api/login', json={'code': setup.config.pairing_code}).status_code == 200
    assert client.get('/api/me').json()['latest_test'] is None


@pytest.mark.parametrize('status', [None, 403, 410])
def test_failed_test_records_safe_diagnostics_and_handles_expiry(setup, client, monkeypatch, status):
    enable(setup, client)
    class Failed(Exception):
        response = SimpleNamespace(status_code=status)
    def fail(*args):
        raise Failed('PRIVATE-ENDPOINT-AND-KEYS')
    monkeypatch.setattr(notifications, 'transmit', fail)
    response = client.post('/api/test-notification')
    assert response.status_code == 502 and 'PRIVATE' not in response.text
    info = client.get('/api/me').json()
    assert info['notifications'] == (status != 410)
    test = info['latest_test']
    assert test['state'] == 'failed' and not test['accepted_at'] and not test['received_at']
    assert test['error'] == (f'HTTP {status}' if status else 'Failed')


def test_delivery_lock_prevents_overlapping_discord_sends(setup):
    settings=setup.settings.model_copy(update={'alert_webhook_url':'https://discord.test/secret'})
    with delivery_lock(setup.engine):
        assert alerts.send(setup.engine,settings,now=setup.now,post=lambda *a:pytest.fail('overlapping delivery'))=={'status':'busy','sent':0}


def test_alert_delivery_precedes_slow_workers_and_survives_settlement_failure(setup,monkeypatch):
    import shortlist_runtime
    import verified_profit_review
    events=[]
    monkeypatch.setattr(cli,'get_settings',lambda:setup.settings)
    monkeypatch.setattr(cli,'run_watch',lambda *a,**k:events.append('scan'))
    monkeypatch.setattr(alerts,'send',lambda *a,**k:events.append('alert') or {'status':'sent','sent':1})
    monkeypatch.setattr(shortlist_runtime,'call',lambda *a,**k:events.append('research'))
    monkeypatch.setattr(verified_profit_review,'run',lambda:events.append('economics') or {'status':'ok'})
    def failure(*a,**k):
        events.append('settle')
        raise RuntimeError('offline')
    monkeypatch.setattr(cli,'settle_bets',failure)
    result=CliRunner().invoke(cli.app,['watch','--no-evaluate'])
    assert result.exit_code==1 and events==['scan','alert','research','economics','settle']
