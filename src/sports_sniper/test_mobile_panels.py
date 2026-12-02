"""Isolated mobile dashboard contract and regression tests. No external sends."""
from datetime import timedelta
import json
import threading
import time

from fastapi.testclient import TestClient
from sqlalchemy import select, func
from sqlalchemy.orm import Session

from sports_sniper import db
from sports_sniper.mobile.app import create_app
from sports_sniper.mobile.panels import Panels, CATALOG, clean
from sports_sniper.test_mobile import setup, client  # shared temporary-DB fixtures


def test_views_require_pairing_and_are_not_loaded_by_home(setup, monkeypatch):
    calls = []
    monkeypatch.setattr(Panels, 'build', lambda self,key: calls.append(key))
    with TestClient(create_app(setup.settings,setup.engine,setup.config),base_url='http://127.0.0.1:8518') as browser:
        assert browser.get('/api/tabs').status_code == 401
        assert browser.get('/api/panels/paper').status_code == 401
        assert browser.get('/health').status_code == 200
        assert browser.get('/').status_code == 200
        assert not calls


def test_slow_view_is_single_flight_and_does_not_block_health(setup, client, monkeypatch):
    entered, release = threading.Event(), threading.Event()
    calls = []
    def slow(self,key):
        calls.append(key);entered.set();release.wait(5)
        return {'id':key,'sections':[]}
    monkeypatch.setattr(Panels,'build',slow)
    try:
        start=time.monotonic()
        assert client.get('/api/panels/models').status_code == 202
        assert entered.wait(1)
        assert client.get('/api/panels/models?refresh=true').status_code == 202
        assert client.get('/health').status_code == 200
        assert time.monotonic()-start < 2
        assert calls == ['models']
        assert len(client.get('/api/tabs').json()) == 14
        assert client.get('/api/panels/unknown').status_code == 404
    finally:
        release.set()


def test_ledger_and_performance_preserve_strategy_and_replay_identity(setup):
    panels=Panels(setup.engine,setup.settings)
    try:
        with Session(setup.engine) as s:
            before=s.scalar(select(func.count()).select_from(db.PaperBet))
            samples=list(s.scalars(select(db.PaperBet).limit(3)))
            samples[0].data_source='sample'
            samples[1].replayed=True
            samples[2].strategy=db.STRATEGY_MANUAL
            s.commit()
        ledger=panels.build('paper')
        rows=ledger['sections'][0]['rows']
        assert len(rows)==before-1
        assert any(r['Replayed']=='Yes' for r in rows)
        assert any(r['Strategy']==db.STRATEGY_MANUAL for r in rows)
        result=panels.build('performance')
        assert result['sections'][0]['rows'][0]['Bets']==before-3
        json.dumps(result,allow_nan=False)
        with Session(setup.engine) as s:
            assert s.scalar(select(func.count()).select_from(db.PaperBet))==before
    finally: panels.close()


def test_paper_save_is_manual_idempotent_and_rejects_stale_price(setup,client):
    with Session(setup.engine) as s:
        bet=s.get(db.PaperBet,setup.bet_id)
        opportunity_id=bet.opportunity_id
    body={'opportunity_id':opportunity_id,'stake':2}
    one=client.post('/api/paper-entries',json=body)
    assert one.status_code==200 and one.json()['created']
    second=client.post('/api/paper-entries',json=body)
    assert second.json()['id']==one.json()['id'] and not second.json()['created']
    with Session(setup.engine) as s:
        row=s.get(db.PaperBet,one.json()['id'])
        assert row.strategy==db.STRATEGY_MANUAL and row.stake==2
        s.get(db.OpportunityRow,opportunity_id).last_update=setup.now-timedelta(hours=1)
        s.commit()
    assert client.post('/api/paper-entries',json=body).status_code==409


def test_parlay_uses_saved_legs_and_requires_actual_same_game_price(setup,client,monkeypatch):
    from sports_sniper import parlay
    legs=[dict(id=i,book='fanduel',event_id='game',player_key=f'p{i}',market='player_points',sport='nba',side='over',
        probability=.5,decimal=2,team=f'team{i}',expires_at=(setup.now+timedelta(minutes=4)).isoformat()) for i in range(2)]
    monkeypatch.setattr(Panels,'get',lambda *a,**kw:dict(status='ready',generated_at='version',legs=legs))
    monkeypatch.setattr(parlay,'load',lambda path:{'nba':{}})
    body=dict(generation='version',legs=[0,1])
    result=client.post('/api/parlay/evaluate',json=body)
    assert result.status_code==200,result.text
    assert result.json()['needs_sportsbook_price'] and result.json()['ev'] is None
    assert client.post('/api/parlay/evaluate',json={**body,'generation':'old'}).status_code==409
    assert client.post('/api/parlay/evaluate',json={**body,'legs':[0,0]}).status_code==422
    legs[1]['book']='draftkings'
    assert client.post('/api/parlay/evaluate',json=body).status_code==422
    legs[1]['book']='fanduel';legs[0]['expires_at']=(setup.now-timedelta(seconds=1)).isoformat()
    assert client.post('/api/parlay/evaluate',json=body).status_code==409


def test_shortlist_check_requires_personal_confirmation(client,monkeypatch):
    import shortlist_runtime
    calls=[]
    monkeypatch.setattr(shortlist_runtime,'call',lambda *a,**kw:calls.append((a,kw)))
    body=dict(decision_id=1,side='over',outcome='available',price=-115,line=23.5,personally_checked_now=False)
    assert client.post('/api/shortlist-checks',json=body).status_code==422
    assert not calls
    assert client.post('/api/shortlist-checks',json={**body,'personally_checked_now':True}).status_code==200
    assert calls[0][0]==('account-check',) and calls[0][1]['price']==-115


def test_json_never_presents_nonfinite_values_as_known_zero():
    assert clean({'missing':float('nan'),'infinite':float('inf'),'zero':0})=={'missing':None,'infinite':None,'zero':0}


def test_home_slip_identity_matches_the_saved_offer(setup,client):
    row=client.get(f'/api/offers/{setup.bet_id}').json()
    with Session(setup.engine) as session:
        bet=session.get(db.PaperBet,setup.bet_id)
        assert row['parlay_identity']==dict(book=bet.book,sport=bet.sport,event_id=bet.event_id,
            player_key=bet.player_key,market=bet.market,line=bet.line,side=bet.side,price=bet.price)


def test_prop_cards_keep_both_saved_prices_and_unknowns(setup,monkeypatch):
    import pandas as pd
    from sports_sniper import predictions
    for name in ('ncaaf_games','nba_games','nfl_games','nfl_props'):
        monkeypatch.setattr(predictions,name,lambda *a,**kw:pd.DataFrame())
    row=dict.fromkeys(predictions.PROP_COLUMNS)
    row.update(sport='nba',start=setup.now+timedelta(hours=1),game='Fixture game',player='Fixture player',
        team='DEN',stat='Points',projection=26.8,line=24.5,model_over=.59,market_over=.52,
        over_price=-110,under_price=None,made_at=setup.now,model='fixture-v1',book='fanduel')
    monkeypatch.setattr(predictions,'nba_props',lambda *a,**kw:pd.DataFrame([row]))
    panels=Panels(setup.engine,setup.settings)
    try:
        result=panels.build('predictions')['sections'][1]['rows'][0]
        assert result['Over odds']=='-110' and result['Under odds']=='Unknown'
        assert result['Model version']=='fixture-v1' and result['Projection']=='26.8'
    finally:panels.close()


def test_cross_book_view_prepares_stat_names_before_comparing(setup):
    panels=Panels(setup.engine,setup.settings)
    try:
        # Saved price rows contain market, while the comparison requires stat.
        assert not panels.newest().empty
        result=panels.arbs(setup.now)
        assert result['sections'][0]['title']=='Cross-book prices'
        assert isinstance(result['sections'][0]['rows'],list)
    finally:panels.close()


def test_current_views_do_not_renew_stale_or_superseded_quotes(setup):
    panels=Panels(setup.engine,setup.settings)
    try:
        current=panels.newest()
        assert not current.empty
        event=current.event_id.iloc[0]
        with Session(setup.engine) as s:
            seen=s.get(db.EventSeen,event)
            seen.last_observed_at=setup.now+timedelta(seconds=2)
            s.commit()
        assert event not in set(panels.newest().event_id)
        with Session(setup.engine) as s:
            for price in s.scalars(select(db.PriceRow)):
                price.last_update=setup.now-timedelta(hours=1)
            s.commit()
        assert panels.newest().empty
    finally: panels.close()


def test_one_forecast_source_failure_keeps_other_sports_visible(setup,monkeypatch):
    import pandas as pd
    from sports_sniper import predictions
    panels=Panels(setup.engine,setup.settings)
    def unavailable(*a,**kw): raise TimeoutError('private connection details')
    monkeypatch.setattr(predictions,'nba_games',unavailable)
    for name in ('ncaaf_games','nba_props','nfl_props'):
        monkeypatch.setattr(predictions,name,lambda *a,**kw:pd.DataFrame())
    monkeypatch.setattr(predictions,'nfl_games',lambda *a,**kw:pd.DataFrame([dict(sport='nfl',start=setup.now,
        away='AWAY',home='HOME',pred_margin=2,pred_total=40,spread=-1.5,total=41,book='fanduel',made_at=setup.now,note='',model='fixture')]))
    try:
        result=panels.build('predictions')
        assert len(result['sections'][0]['rows'])==1
        assert result['sections'][0]['rows'][0]['Sport']=='NFL'
        assert 'NBA games (TimeoutError)' in result['notice']
        assert 'private connection' not in json.dumps(result)
    finally: panels.close()
