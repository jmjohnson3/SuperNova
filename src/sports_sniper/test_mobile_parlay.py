"""Exact-offer model display and read-only sportsbook handoff."""
from datetime import datetime, timedelta, timezone
from concurrent.futures import Future
import time

import pandas as pd
import pytest
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from sports_sniper import db, parlay
from sports_sniper.mobile.panels import Panels
from sports_sniper.mobile.parlay_slip import book_url, forecast, handoff
from sports_sniper.test_mobile import setup, client


def leg(i=1, now=None, **changes):
    now = now or datetime.now(timezone.utc)
    return dict(dict(id=i, sport='nba', book='fanduel', event_id=f'game{i}',
        player=f'Player {i}', player_key=f'player{i}', market='player_points',
        side='over', line=20.5, price=-110, decimal=1+100/110, probability=.52,
        team=f'T{i}', commence_time=(now+timedelta(hours=1)).isoformat(),
        observed_at=now.isoformat(), expires_at=(now+timedelta(minutes=4)).isoformat(),
        link=f'https://sportsbook.fanduel.com/addToBetslip?marketId=42.{i}&selectionId={i}',
        model_probability=.58, model_prediction=22.3), **changes)


def prop(pick, now, **changes):
    return dict(dict(sport=pick['sport'], player_key=pick['player_key'],
        market=pick['market'], start=pick['commence_time'], made_at=now,
        projection=22, disp_a=1., disp_b=0., team=pick['team'], model='test-v1'), **changes)


def test_forecast_requires_same_game_and_pregame_information():
    now = datetime.now(timezone.utc)
    pick = leg(now=now)
    rows = pd.DataFrame([
        prop(pick, now-timedelta(minutes=5)),
        prop(pick, now+timedelta(minutes=1), projection=90),
        prop(pick, now, start=now+timedelta(days=1), projection=80),
        prop(pick, now, team='OTHER', projection=70),
    ])
    result = forecast(rows, pick, now)
    assert result['model_prediction'] == 22
    assert .5 < result['model_probability'] < 1
    assert result['model_version'] == 'test-v1'
    assert forecast(rows.iloc[1:], pick, now)['model_probability'] is None


def test_model_chance_prices_the_selected_line_and_excludes_pushes():
    now = datetime.now(timezone.utc)
    pick = leg(now=now, line=20.)
    rows = pd.DataFrame([prop(pick, now)])
    over = forecast(rows, pick, now)['model_probability']
    under = forecast(rows, {**pick, 'side':'under'}, now)['model_probability']
    assert 0 < over+under < 1
    higher = forecast(rows, {**pick, 'line':25.5}, now)['model_probability']
    assert higher < over
    rows.loc[0, 'disp_a'] = float('nan')
    assert forecast(rows, pick, now)['model_probability'] is None
    assert forecast(rows, pick, now)['model_prediction'] == 22


def test_nfl_uses_independent_forecast_and_only_exact_line_probability():
    now = datetime.now(timezone.utc)
    pick = leg(now=now, sport='nfl', market='player_receiving_yards')
    rows = pd.DataFrame([prop(pick, now, projection=30, raw=35,
        line=20.5, model_over=.7)])
    result = forecast(rows, pick, now)
    assert result['model_prediction'] == 35 and result['model_probability'] == .7
    assert forecast(rows, {**pick, 'line':30.5}, now)['model_probability'] is None
    rows.loc[0, 'line'] = 20
    assert forecast(rows, {**pick, 'line':20, 'side':'under'}, now)['model_probability'] is None


def test_fanduel_handoff_preserves_every_selection_or_falls_back():
    from nfl_pipeline.fanduel_links import selections
    picks = [leg(1), leg(2)]
    result = handoff(picks, 'co')
    assert result['mode'] == 'prefill' and not result['wager_placed']
    assert len(selections(result['url'])) == 2
    result = handoff([picks[0], {**picks[1], 'link':None}], 'co')
    assert result['mode'] == 'individual' and result['url'] is None
    assert len(result['legs']) == 2 and result['legs'][1]['link'] is None
    result = handoff([picks[0], {**picks[1], 'link':picks[0]['link']}], 'co')
    assert result['url'] is None


def test_draftkings_handoff_keeps_both_outcomes():
    picks = [leg(i, book='draftkings',
        link=f'https://sportsbook.draftkings.com/?outcomes=0QA{i}%23{i}_13L42648Q1Q20') for i in (1,2)]
    result = handoff(picks, 'co')
    assert result['mode'] == 'prefill'
    assert '0QA1%231_13L42648Q1Q20+0QA2%232_13L42648Q1Q20' in result['url']
    picks[1]['link'] = 'https://sportsbook.draftkings.com/?outcomes=first+second'
    assert handoff(picks, 'co')['mode'] == 'individual'


def test_cache_ttl_does_not_change_displayed_generation(setup):
    panels = Panels(setup.engine, setup.settings)
    saved = {'generated_at':'shown', 'legs':[leg(now=setup.now)]}
    future = Future()
    future.set_result(saved)
    panels.entries['parlay'] = (future, time.monotonic()-35)
    try:
        assert panels.parlay_snapshot('shown')['legs'] == saved['legs']
        assert panels.entries['parlay'][0] is future
    finally:
        panels.close()


def test_empty_lab_explains_old_quotes_without_making_them_selectable(setup, monkeypatch):
    panels = Panels(setup.engine,setup.settings)
    monkeypatch.setattr(panels,'newest',lambda:pd.DataFrame())
    try:
        data = panels.parlay(setup.now+timedelta(minutes=11))
        assert not data['legs'] and data['availability']['reason']=='no_current_prices'
        assert data['availability']['last_observed_at'] is not None
        assert data['availability']['max_quote_age_seconds']==300
        assert 'does not request' in data['availability']['refresh_hint']
    finally: panels.close()


def test_empty_lab_distinguishes_missing_reference_from_missing_current_prices(setup):
    panels = Panels(setup.engine,setup.settings)
    fresh = pd.DataFrame([dict(sport='nba',market='player_points',book='fanduel')])
    try:
        data = panels.parlay_availability(setup.now,fresh)
        assert data['reason']=='missing_paired_reference'
        assert 'reference' in data['message']
        with Session(setup.engine) as s:
            for scan in s.scalars(select(db.Scan)): scan.source='sample'
            s.commit()
        assert panels.parlay_availability(setup.now,pd.DataFrame())['last_observed_at'] is None
    finally: panels.close()


def test_missing_forecasts_do_not_remove_fresh_browsable_quotes(setup, monkeypatch):
    from sports_sniper import predictions
    def unavailable(*args, **kwargs): raise TimeoutError('private source details')
    monkeypatch.setattr(predictions, 'nba_props', unavailable)
    monkeypatch.setattr(predictions, 'nfl_props', lambda *args, **kwargs:pd.DataFrame())
    monkeypatch.setattr(parlay, 'load', lambda *args:{'nba':{}})
    monkeypatch.setattr(Panels, 'history', lambda self:{})
    panels = Panels(setup.engine, setup.settings)
    try:
        result = panels.parlay(setup.now)
        assert result['legs'] and result['model_sources_unavailable'] == ['NBA']
        assert all(r['model_probability'] is None for r in result['legs'])
    finally:
        panels.close()


@pytest.mark.parametrize('url', ['javascript:alert(1)', 'https://fanduel.com.evil.test/a',
    'https://user@fanduel.com/a', 'https://fanduel.com:8443/a', 'https://draftkings.com/a'])
def test_sportsbook_links_reject_wrong_hosts_and_unsafe_urls(url):
    assert book_url(url, 'fanduel', 'co') is None


def test_slip_and_calculation_are_read_only_and_keep_model_estimate_separate(setup, client, monkeypatch):
    picks = [leg(1, setup.now), leg(2, setup.now)]
    monkeypatch.setattr(Panels, 'parlay_snapshot', lambda self, generation:dict(
        status='ready', generated_at='current', legs=picks))
    monkeypatch.setattr(parlay, 'load', lambda *a:{'nba':{}})
    with Session(setup.engine) as session:
        before = session.scalar(select(func.count()).select_from(db.PaperBet))
    body = {'generation':'current', 'legs':[1,2]}
    response = client.post('/api/parlay/slip', json=body)
    assert response.status_code == 200, response.text
    assert response.json()['mode'] == 'prefill'
    evaluation = client.post('/api/parlay/evaluate', json=body)
    assert evaluation.status_code == 200, evaluation.text
    result = evaluation.json()
    assert result['model_estimate'] is not None
    assert result['model_estimate']['joint'] > result['joint']
    picks[0]['model_probability'] = None
    assert client.post('/api/parlay/evaluate', json=body).json()['model_estimate'] is None
    assert client.post('/api/parlay/slip', json={**body,'generation':'old'}).status_code == 409
    assert client.post('/api/parlay/slip', json={**body,'legs':[1,1]}).status_code == 422
    picks[1]['book'] = 'draftkings'
    assert client.post('/api/parlay/slip', json=body).status_code == 422
    picks[1]['book'] = 'fanduel'
    with Session(setup.engine) as session, session.begin():
        session.add(db.EventSeen(event_id='game1', sport='nba',
            last_observed_at=setup.now+timedelta(seconds=1)))
    assert client.post('/api/parlay/slip', json=body).status_code == 409
    with Session(setup.engine) as session, session.begin():
        session.delete(session.get(db.EventSeen, 'game1'))
    picks[1]['expires_at'] = (setup.now-timedelta(minutes=1)).isoformat()
    assert client.post('/api/parlay/slip', json=body).status_code == 409
    with Session(setup.engine) as session:
        assert session.scalar(select(func.count()).select_from(db.PaperBet)) == before
