"""Performance contracts: fast reads must preserve freshness, pairing and failures."""
from concurrent.futures import Future
from datetime import datetime, timedelta, timezone
import threading
import time
from unittest.mock import Mock

import psycopg2
import pytest

from sports_sniper.mobile.panels import Panels
from sports_sniper.mobile import reader
from sports_sniper.test_mobile import setup, client


@pytest.mark.parametrize('key,reusable', [('predictions', True), ('paper', True),
    ('board', False), ('parlay', False), ('shortlist', False)])
def test_refresh_reuses_only_informational_views(key, reusable, monkeypatch):
    panels = Panels(None, None)
    release, entered = threading.Event(), threading.Event()
    snapshot = dict(id=key, generated_at=(datetime.now(timezone.utc)-timedelta(minutes=3)).isoformat(), sections=[])
    old = Future(); old.set_result(snapshot)
    panels.entries[key] = (old, time.monotonic()-180)
    calls = []
    def build(key):
        calls.append(key); entered.set(); release.wait(5)
        return dict(snapshot, generated_at=datetime.now(timezone.utc).isoformat())
    monkeypatch.setattr(panels, 'build', build)
    try:
        result = panels.get(key)
        assert entered.wait(1)
        if reusable:
            assert result['status'] == 'ready' and result['refreshing'] and result['stale']
            assert result['generated_at'] == snapshot['generated_at']
        else:
            assert result['status'] == 'loading' and 'sections' not in result
        assert panels.get(key, refresh=True) == result
        assert calls == [key]
        release.set(); panels.entries[key][0].result(timeout=2)
        current = panels.get(key)
        assert current['status'] == 'ready' and not current['stale']
        assert current['generated_at'] != snapshot['generated_at']
    finally:
        release.set(); panels.close()


def test_failed_refresh_preserves_snapshot_but_not_beyond_ten_minutes():
    panels = Panels(None, None)
    failed = Future(); failed.set_exception(RuntimeError('private connection details'))
    panels.entries['predictions'] = (failed, time.monotonic())
    old = dict(id='predictions', generated_at=(datetime.now(timezone.utc)-timedelta(minutes=3)).isoformat(), sections=[])
    panels.last_good['predictions'] = old
    try:
        result = panels.get('predictions')
        assert result['status'] == 'ready' and result['stale'] and not result['refreshing']
        assert result['generated_at'] == old['generated_at'] and result['refresh_error']
        assert 'private connection details' not in str(result)
        old['generated_at'] = (datetime.now(timezone.utc)-timedelta(minutes=11)).isoformat()
        assert panels.get('predictions')['status'] == 'error'
    finally: panels.close()


def test_forecasts_do_not_queue_behind_slow_research(monkeypatch):
    panels = Panels(None, None)
    release = threading.Event()
    def build(key):
        if key != 'predictions': release.wait(5)
        return dict(id=key, generated_at=datetime.now(timezone.utc).isoformat())
    monkeypatch.setattr(panels, 'build', build)
    try:
        panels.get('radar'); panels.get('models'); panels.get('predictions')
        assert panels.entries['predictions'][0].result(timeout=1)['id'] == 'predictions'
        assert not panels.entries['radar'][0].done()
    finally:
        release.set(); panels.close()


def test_prices_and_forecasts_have_separate_workers_from_reports(monkeypatch):
    panels = Panels(None, None)
    release = threading.Event()
    def build(key):
        if key in ('models', 'arbs'): release.wait(5)
        return dict(id=key, generated_at=datetime.now(timezone.utc).isoformat())
    monkeypatch.setattr(panels, 'build', build)
    try:
        for key in ('models', 'arbs', 'board', 'parlay'): panels.get(key)
        for key in ('board', 'parlay'):
            result = panels.entries[key][0].result(timeout=1)
            assert result['timings']['queue_ms'] < 1000
        assert not panels.entries['models'][0].done()
    finally:
        release.set(); panels.close()


def test_progressive_evidence_preserves_price_identity_and_expiry(monkeypatch):
    panels = Panels(None, None)
    entered, release = threading.Event(), threading.Event()
    leg = dict(id=1, price=-110, observed_at='original', expires_at='original expiry')
    value = dict(id='parlay', generated_at='original generation', legs=[leg], enrichment_pending=True)
    def enrich(value):
        entered.set(); release.wait(5)
        return dict(value, enrichment_pending=False, legs=[dict(leg, model_probability=.6)])
    monkeypatch.setattr(panels, 'enrich_parlay', enrich)
    try:
        before = panels.enriched_snapshot(value)
        assert entered.wait(1) and before['legs'] == [leg] and before['enrichment_pending']
        assert panels.enriched_snapshot(value) == before
        release.set(); panels.enrichments[value['generated_at']].result(timeout=1)
        after = panels.enriched_snapshot(value)
        assert not after['enrichment_pending'] and after['generated_at'] == before['generated_at']
        assert all(after['legs'][0][k] == v for k,v in leg.items())
    finally:
        release.set(); panels.close()


def test_new_saved_scan_invalidates_parlay_before_ttl(setup, monkeypatch):
    from sqlalchemy import select
    from sqlalchemy.orm import Session
    from sports_sniper import db
    panels = Panels(setup.engine, setup.settings)
    monkeypatch.setattr(panels, 'build', lambda key: dict(id=key, generated_at=datetime.now(timezone.utc).isoformat()))
    try:
        panels.get('parlay'); first = panels.entries['parlay'][0]; first.result(timeout=1)
        assert panels.get('parlay')['generated_at'] == first.result()['generated_at']
        with Session(setup.engine) as session:
            previous = session.scalar(select(db.Scan).order_by(db.Scan.id.desc()).limit(1))
            session.add(db.Scan(**{c.name:getattr(previous,c.name) for c in db.Scan.__table__.columns if c.name!='id'}))
            session.commit()
        panels.get('parlay')
        assert panels.entries['parlay'][0] is not first
    finally: panels.close()


def test_slow_completed_price_build_is_served_instead_of_rebuilt():
    panels = Panels(None, None)
    submitted = time.monotonic()-90
    future = Future(); future.set_result(dict(id='parlay', generated_at=datetime.now(timezone.utc).isoformat()))
    panels.entries['parlay'] = (future, submitted)
    panels.completed_at['parlay'] = (submitted, time.monotonic())
    try:
        assert panels.get('parlay')['status'] == 'ready'
        assert panels.entries['parlay'][0] is future
    finally: panels.close()


def test_recent_price_read_uses_time_index_and_keeps_all_sides(setup):
    from sqlalchemy import event
    from sports_sniper.dashboard.queries import read_prices
    with setup.engine.begin() as conn:
        conn.exec_driver_sql('CREATE INDEX IF NOT EXISTS sniper_dashboard_price_time ON sniper_prices(observed_at)')
    statements = []
    def capture(conn, cursor, statement, parameters, context, many):
        statements.append((statement, parameters))
    event.listen(setup.engine, 'before_cursor_execute', capture)
    try:
        rows = read_prices(setup.engine, setup.now-timedelta(minutes=10), setup.now)
    finally: event.remove(setup.engine, 'before_cursor_execute', capture)
    sql, params = next((s,p) for s,p in statements if 'recent_prices' in s)
    with setup.engine.connect() as conn:
        plan = conn.exec_driver_sql('EXPLAIN QUERY PLAN '+sql, params).fetchall()
    assert any('USING INDEX sniper_dashboard_price_time' in str(row) for row in plan)
    assert not rows.empty and {'over','under'}.issubset(set(rows.side))
    assert rows.id.is_monotonic_increasing
    assert read_prices(setup.engine, setup.now+timedelta(days=1), setup.now).empty


@pytest.mark.parametrize('host,hostaddr', [('localhost', '127.0.0.1'), ('db.example', None),
    ('127.0.0.1', None)])
def test_fast_reader_preserves_connection_identity(host, hostaddr, monkeypatch):
    mocked = Mock()
    monkeypatch.setattr(psycopg2, 'connect', mocked)
    reader.connect(f'host={host} dbname=test user=test')
    options = mocked.call_args.kwargs
    assert options['host'] == host and options.get('hostaddr') == hostaddr
    assert options['dbname'] == 'test' and options['connect_timeout'] == 5
    assert 'statement_timeout=15000' in options['options']
    mocked.return_value.set_session.assert_called_once_with(readonly=True)


def test_explicit_host_address_and_ipv6_fallback(monkeypatch):
    connection = Mock()
    mocked = Mock(return_value=connection)
    monkeypatch.setattr(psycopg2, 'connect', mocked)
    reader.connect('host=localhost hostaddr=::1 dbname=test')
    assert mocked.call_args.kwargs['hostaddr'] == '::1'
    mocked.reset_mock()
    mocked.side_effect = [psycopg2.OperationalError('IPv4 unavailable'), connection]
    reader.connect('host=localhost dbname=test')
    assert mocked.call_args_list[0].kwargs['hostaddr'] == '127.0.0.1'
    assert 'hostaddr' not in mocked.call_args_list[1].kwargs


def test_compression_preserves_authenticated_live_prices(client):
    compressed = client.get('/api/offers', headers={'Accept-Encoding': 'gzip'})
    plain = client.get('/api/offers', headers={'Accept-Encoding': 'identity'})
    assert compressed.headers['content-encoding'] == 'gzip'
    assert int(compressed.headers['content-length']) < len(compressed.content)
    assert compressed.headers['cache-control'] == 'no-store'
    assert compressed.json()['offers'] == plain.json()['offers']
    assert len(client.get('/api/me').json()['tabs']) == 14
